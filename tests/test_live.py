"""Unit tests for SubLoom live VAD, draft buffer, translator, and FastAPI/WebSocket server."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import quote

from fastapi.testclient import TestClient
import numpy as np
import pytest

from Engine.live_draft import HypothesisBuffer
from Engine.live_server import ServerRuntimeInfo, compute_safe_gpu_layers, create_app
from Engine.live_translator import LiveTranslator, VALID_TARGET_LANGS, normalize_routing
from Engine.live_vad import StreamingSpeechSegmenter
from Engine.offline_jobs import OfflineJob, OfflineJobManager, sanitize_upload_filename


class _MockLiveLLM:
    def __init__(self, reply_fn: Any) -> None:
        self.reply_fn = reply_fn
        self.calls: list[dict[str, Any]] = []

    def ask_json(
        self,
        system_prompt: str,
        user_payload: Any,
        schema: dict[str, Any],
        *,
        tokens: int = 256,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        self.calls.append({"system": system_prompt, "user": user_payload})
        return self.reply_fn(user_payload)


def test_vad_segmenter_emits_speech_segment() -> None:
    probs = iter([0.05, 0.85, 0.90, 0.92, 0.88, 0.85, 0.82, 0.80, 0.78, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    seg = StreamingSpeechSegmenter(
        threshold=0.35,
        min_silence_ms=200,
        min_speech_ms=150,
        speech_prob_fn=lambda _chunk: next(probs, 0.0),
    )
    emitted = []
    for _ in range(19):
        emitted.extend(seg.push(np.full(512, 0.15, dtype=np.float32)))
    assert len(emitted) == 1
    assert emitted[0].duration_sec >= 0.2


def test_hypothesis_buffer_ja_zh_vs_ko_word_snap() -> None:
    buf_ja = HypothesisBuffer()
    assert buf_ja.update("今日は本当に寒い", lang="ja") == ("", "今日は本当に寒い")
    committed, draft = buf_ja.update("今日は本当に寒いですね", lang="ja")
    assert committed == "今日は本当に寒"
    assert draft == "いですね"

    buf_ko = HypothesisBuffer()
    assert buf_ko.update("오늘 날씨가 정말 좋네", lang="ko") == ("", "오늘 날씨가 정말 좋네")
    c_ko, d_ko = buf_ko.update("오늘 날씨가 정말 좋네요 친구야", lang="ko")
    assert c_ko == "오늘 날씨가 정말"
    assert d_ko == "좋네요 친구야"


def test_live_translator_ja_ko_zh_and_mislabeled_track_override() -> None:
    llm = _MockLiveLLM(
        lambda payload: {
            "text": {
                "おはようございます": "Good morning",
                "안녕하세요": "Xin chào",
                "你好世界": "Hello world",
            }.get(payload["current"], "Translated")
        }
    )
    tr = LiveTranslator(llm, source_lang="auto", target_lang="en")

    # Japanese -> English
    r_ja = tr.translate("おはようございます", lang="ja")
    assert r_ja["lang"] == "ja"
    assert r_ja["target_lang"] == "en"
    assert r_ja["text"] == "Good morning"

    # Mislabeled track claims "ja", but text is unmistakably Korean Hangul -> must override to "ko"
    tr.configure(target_lang="vi")
    r_ko = tr.translate("안녕하세요", lang="ja")
    assert r_ko["lang"] == "ko"
    assert r_ko["target_lang"] == "vi"
    assert r_ko["text"] == "Xin chào"

    # Han-only text with zh hint stays "zh"
    tr.configure(target_lang="en")
    r_zh = tr.translate("你好世界", lang="zh")
    assert r_zh["lang"] == "zh"
    assert r_zh["text"] == "Hello world"

    # English -> English passthrough takes 0 ms and skips LLM call
    calls_before = len(llm.calls)
    r_en_en = tr.translate("Hello there!", lang="en", source_lang_override="en", target_lang_override="en")
    assert r_en_en["text"] == "Hello there!"
    assert r_en_en["llm_ms"] == 0
    assert len(llm.calls) == calls_before

    # English -> Vietnamese invokes LLM with style/pronouns hint
    r_en_vi = tr.translate("Good evening", lang="en", source_lang_override="en", target_lang_override="vi", pronouns_override="lịch sự")
    assert r_en_vi["lang"] == "en"
    assert r_en_vi["target_lang"] == "vi"
    assert r_en_vi["text"] == "Translated"
    assert llm.calls[-1]["user"]["pronoun_rule"] == "lịch sự"


def test_compute_safe_gpu_layers_cpu_partial_and_full(tmp_path: Path) -> None:
    fake_model = tmp_path / "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    # Simulate a 4.0 GiB GGUF file without allocating 4 GB on disk via sparse seek/truncate
    with fake_model.open("wb") as fh:
        fh.seek(4 * 1024**3 - 1)
        fh.write(b"\0")

    assert compute_safe_gpu_layers(fake_model, 0.0, gpu_available=False) == 0
    assert compute_safe_gpu_layers(fake_model, 8.0, gpu_available=True) == 99
    partial = compute_safe_gpu_layers(fake_model, 3.0, gpu_available=True)
    assert 6 <= partial < 32


def test_live_translator_rejects_untranslated_cjk_residue() -> None:
    llm = _MockLiveLLM(lambda _p: {"text": "これはまだ日本語です"})
    tr = LiveTranslator(llm, source_lang="ja", target_lang="en")
    res = tr.translate("これはテストです", lang="ja")
    assert res["text"] == ""
    assert len(llm.calls) == 2  # initial attempt + 1 residue retry before dropping


class _MockAsr:
    def transcribe(self, audio_f32: np.ndarray, source_lang: str) -> tuple[str, str, int]:
        return "ありがとうございます", "ja", 42


def test_live_server_health_rest_and_ws_protocol() -> None:
    unloaded = {"called": False}

    @asynccontextmanager
    async def _lifespan(app: Any):
        try:
            yield
        finally:
            with app.state.gpu_thread_lock:
                unloaded["called"] = True

    llm = _MockLiveLLM(
        lambda p: {"text": "Thank you very much" if p["current"] == "ありがとうございます" else "Xin chào"}
    )
    app = create_app(
        asr_engine=_MockAsr(),
        llm_client=llm,
        server_info=ServerRuntimeInfo(
            hardware_profile="gtx-low",
            asr_name="whisper-small",
            llm_name="qwen2.5-3b-instruct-q4_k_m.gguf",
            llm_profile="qwen2.5-3b",
            gpu_layers=99,
            llama_backend="vulkan",
        ),
        lifespan=_lifespan,
    )

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        hjson = h.json()
        assert hjson["status"] == "ok"
        assert hjson["service"] == "subloom"
        assert hjson["hardware_profile"] == "gtx-low"
        assert hjson["llama_backend"] == "vulkan"
        assert hjson["asr"] == "whisper-small"

        r = client.post(
            "/api/translate-text",
            json={"text": "ありがとうございます", "source_lang": "ja", "target_lang": "en"},
        )
        assert r.status_code == 200
        assert r.json()["text"] == "Thank you very much"

        # Disallowed origin is rejected with 403; oversized text rejected with 400
        r_bad_origin = client.post(
            "/api/translate-text",
            headers={"Origin": "https://untrusted.example"},
            json={"text": "ありがとうございます", "source_lang": "ja", "target_lang": "en"},
        )
        assert r_bad_origin.status_code == 403

        r_long = client.post(
            "/api/translate-text",
            json={"text": "あ" * 2005, "source_lang": "ja", "target_lang": "en"},
        )
        assert r_long.status_code == 400

        with pytest.raises(Exception):
            with client.websocket_connect("/ws/live", headers={"Origin": "https://untrusted.example"}):
                pass

        with client.websocket_connect("/ws/live") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["hardware_profile"] == "gtx-low"

            ws.send_json({"type": "config", "source_lang": "auto", "target_lang": "vi", "drafts": True})
            cfg_ack = ws.receive_json()
            assert cfg_ack["type"] == "status"
            assert cfg_ack["state"] == "configured"
            assert cfg_ack["target_lang"] == "vi"

            ws.send_json({"type": "cc", "text": "안녕하세요", "lang": "ko"})
            sub = ws.receive_json()
            assert sub["type"] == "subtitle"
            assert sub["lang"] == "ko"
            assert sub["target_lang"] == "vi"
            assert sub["text"] == "Xin chào"
            assert sub["asr_ms"] == 0

            ws.send_json({"type": "reset"})
            rst = ws.receive_json()
            assert rst["state"] == "reset_ok"

    assert unloaded["called"] is True


def test_live_translator_global_targets_script_guards_and_passthrough() -> None:
    expected_targets = ("en", "vi", "es", "fr", "de", "pt", "id", "th", "ja", "ko", "zh")
    assert VALID_TARGET_LANGS == expected_targets
    assert normalize_routing(mode="ja-es") == ("ja", "es")
    assert normalize_routing(source_lang="en", target_lang="th") == ("en", "th")
    assert normalize_routing(source_lang="ja", target_lang="unknown") == ("ja", "en")

    translations = {
        ("ja", "es"): "¡Buenos días!",
        ("ja", "fr"): "Bonjour !",
        ("ja", "de"): "Guten Morgen!",
        ("ja", "pt"): "Bom dia!",
        ("ja", "id"): "Selamat pagi!",
        ("ja", "th"): "สวัสดีตอนเช้า",
        ("en", "ja"): "おはようございます",
        ("ja", "ko"): "좋은 아침이에요",
        ("ja", "zh"): "早上好",
    }

    def _reply(payload: dict[str, Any]) -> dict[str, str]:
        return {"text": translations.get((payload.get("source_lang", ""), payload.get("target_lang", "")), "OK")}

    llm = _MockLiveLLM(_reply)
    tr = LiveTranslator(llm, source_lang="ja", target_lang="es")

    for (src, tgt), expected_text in translations.items():
        sample = "Good morning" if src == "en" else "おはようございます"
        res = tr.translate(sample, lang=src, source_lang_override=src, target_lang_override=tgt)
        assert res["lang"] == src
        assert res["target_lang"] == tgt
        assert res["text"] == expected_text

    # Same-language passthrough works for JA/KO/ZH/EN with 0 LLM calls
    calls_before = len(llm.calls)
    for lang_code, sample in (("ja", "こんにちは"), ("ko", "안녕하세요"), ("zh", "你好世界")):
        res = tr.translate(sample, lang=lang_code, source_lang_override=lang_code, target_lang_override=lang_code)
        assert res["text"] == sample
        assert res["llm_ms"] == 0
    assert len(llm.calls) == calls_before

    # JA -> ZH: leftover Japanese Kana triggers 1 retry, then accepts clean Simplified Chinese
    attempts = iter([{"text": "おはようございます"}, {"text": "早上好"}])
    llm_retry = _MockLiveLLM(lambda _p: next(attempts))
    tr_zh = LiveTranslator(llm_retry, source_lang="ja", target_lang="zh")
    r_zh = tr_zh.translate("おはようございます", lang="ja")
    assert r_zh["text"] == "早上好"
    assert len(llm_retry.calls) == 2

    # JA -> KO: persistent Kana residue is dropped after retry
    llm_bad_ko = _MockLiveLLM(lambda _p: {"text": "まだ日本語です"})
    tr_ko = LiveTranslator(llm_bad_ko, source_lang="ja", target_lang="ko")
    r_ko = tr_ko.translate("テストです", lang="ja")
    assert r_ko["text"] == ""
    assert len(llm_bad_ko.calls) == 2


def test_live_server_supports_all_global_target_langs() -> None:
    expected_targets = ["en", "vi", "es", "fr", "de", "pt", "id", "th", "ja", "ko", "zh"]
    replies = {
        "es": "Muchas gracias",
        "ja": "おはようございます",
        "th": "ขอบคุณมากครับ",
        "zh": "非常感谢",
    }
    llm = _MockLiveLLM(lambda p: {"text": replies.get(p.get("target_lang", ""), "Translated")})
    app = create_app(asr_engine=_MockAsr(), llm_client=llm)

    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["supported_target_langs"] == expected_targets

        for tgt, expected_text in (("es", "Muchas gracias"), ("TH", "ขอบคุณมากครับ"), ("zh", "非常感谢")):
            r = client.post(
                "/api/translate-text",
                json={"text": "ありがとうございます", "source_lang": "ja", "target_lang": tgt},
            )
            assert r.status_code == 200
            body = r.json()
            assert body["target_lang"] == tgt.lower()
            assert body["text"] == expected_text

        r_en_ja = client.post(
            "/api/translate-text",
            json={"text": "Good morning", "source_lang": "en", "target_lang": "ja"},
        )
        assert r_en_ja.status_code == 200
        assert r_en_ja.json()["text"] == "おはようございます"

        r_bad = client.post(
            "/api/translate-text",
            json={"text": "ありがとうございます", "source_lang": "ja", "target_lang": "xx"},
        )
        assert r_bad.status_code == 400

        with client.websocket_connect("/ws/live") as ws:
            ready = ws.receive_json()
            assert ready["supported_target_langs"] == expected_targets

            ws.send_json({"type": "config", "source_lang": "ja", "target_lang": "es"})
            ack = ws.receive_json()
            assert ack["state"] == "configured"
            assert ack["target_lang"] == "es"

            ws.send_json({"type": "cc", "text": "ありがとうございます", "lang": "ja"})
            sub = ws.receive_json()
            assert sub["type"] == "subtitle"
            assert sub["target_lang"] == "es"
            assert sub["text"] == "Muchas gracias"

            ws.send_json({"type": "config", "target_lang": "xx"})
            err = ws.receive_json()
            assert err["type"] == "error"
            assert "Unsupported target_lang" in err["message"]


def test_web_ui_assets_status_and_offline_jobs(tmp_path: Path) -> None:
    assert sanitize_upload_filename("../../folder\\日本語_ep01.srt") == "日本語_ep01.srt"
    with pytest.raises(ValueError):
        sanitize_upload_filename("malware.exe")

    out_root = tmp_path / "out"
    upload_root = tmp_path / "uploads"

    def _mock_runner(job: OfflineJob, on_log: Any, cancel_event: threading.Event) -> dict[str, Any]:
        on_log("[Stage 3/translate] Translating subtitles...")
        run_dir = out_root / job.run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        src_srt = run_dir / f"{job.input_path.stem}.ja.srt"
        tgt_srt = run_dir / f"{job.input_path.stem}.{job.target_lang}.srt"
        bi_srt = run_dir / f"{job.input_path.stem}.{job.target_lang}.bilingual.srt"
        audit_json = run_dir / "audit_report.json"

        src_srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nこんにちは\n", encoding="utf-8")
        tgt_srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nHello\n", encoding="utf-8")
        outputs: dict[str, str | None] = {
            "src_srt": str(src_srt),
            "tgt_srt": str(tgt_srt),
            "bilingual_srt": None,
            "mkv": None,
            "audit_json": str(audit_json),
        }
        if job.bilingual:
            bi_srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nHello\nこんにちは\n", encoding="utf-8")
            outputs["bilingual_srt"] = str(bi_srt)
        audit_json.write_text('{"tgt_cues": 1, "alignment_1to1": true}\n', encoding="utf-8")
        on_log(f"DONE [{job.run_name}] in 0.1s | cues=1 (aligned=True)")
        return {"cues_count": 1, "alignment_ok": True, "outputs": outputs}

    manager = OfflineJobManager(upload_dir=upload_root, output_dir=out_root, runner=_mock_runner)
    llm = _MockLiveLLM(lambda _p: {"text": "Hello"})
    app = create_app(
        asr_engine=_MockAsr(),
        llm_client=llm,
        server_info=ServerRuntimeInfo(
            hardware_profile="rtx-mid",
            asr_name="qwen3-0.6b",
            llm_name="HY-MT1.5-7B-Q4_K_M.gguf",
            llm_profile="hy-mt-7b",
            gpu_layers=99,
            llama_backend="cuda",
            gpu_name="NVIDIA GeForce RTX 4070",
        ),
        job_manager=manager,
    )

    try:
        with TestClient(app) as client:
            idx = client.get("/")
            assert idx.status_code == 200
            assert "SubLoom" in idx.text
            assert client.get("/ui/app.css").status_code == 200
            assert client.get("/ui/app.js").status_code == 200
            assert client.get("/ui/logo.png").status_code == 200
            assert client.get("/ui/nonexistent.txt").status_code == 404

            # Active WS session telemetry shows up in /api/status
            with client.websocket_connect("/ws/live") as ws:
                assert ws.receive_json()["type"] == "ready"
                ws.send_json({"type": "config", "source_lang": "ja", "target_lang": "vi"})
                assert ws.receive_json()["state"] == "configured"
                ws.send_json({"type": "cc", "text": "こんにちは", "lang": "ja"})
                assert ws.receive_json()["type"] == "subtitle"

                st = client.get("/api/status").json()
                assert st["gpu_name"] == "NVIDIA GeForce RTX 4070"
                assert st["active_sessions"] == 1
                assert len(st["sessions"]) == 1
                assert st["sessions"][0]["source_lang"] == "ja"
                assert st["sessions"][0]["target_lang"] == "vi"
                assert st["sessions"][0]["cues"] == 1

            # Validation guards on /api/offline/jobs
            assert (
                client.post(
                    "/api/offline/jobs",
                    headers={"Origin": "https://evil.example", "X-Filename": "sample.srt"},
                    content=b"1\n00:00:00,000 --> 00:00:01,000\nhi\n",
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/offline/jobs",
                    headers={"X-Filename": "bad.exe"},
                    content=b"MZ",
                ).status_code
                == 400
            )
            assert (
                client.post(
                    "/api/offline/jobs",
                    headers={"X-Filename": "empty.srt"},
                    content=b"",
                ).status_code
                == 400
            )
            assert (
                client.post(
                    "/api/offline/jobs?mux=true",
                    headers={"X-Filename": "sample.srt"},
                    content=b"1\n00:00:00,000 --> 00:00:01,000\nhi\n",
                ).status_code
                == 400
            )

            # Successful UTF-8 filename upload with bilingual output & artifact downloads
            res = client.post(
                "/api/offline/jobs?source_lang=ja&target_lang=en&bilingual=true",
                headers={"X-Filename": quote("東京_ep01.srt")},
                content="1\n00:00:00,000 --> 00:00:02,000\nこんにちは\n".encode("utf-8"),
            )
            assert res.status_code == 202
            job_id = res.json()["id"]

            deadline = time.monotonic() + 5.0
            final_job: dict[str, Any] = {}
            while time.monotonic() < deadline:
                final_job = client.get(f"/api/offline/jobs/{job_id}").json()
                if final_job["status"] in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.05)

            assert final_job["status"] == "completed"
            assert final_job["cues_count"] == 1
            assert final_job["alignment_ok"] is True
            assert "tgt" in final_job["downloads"]
            assert "bilingual" in final_job["downloads"]
            assert "audit" in final_job["downloads"]

            dl_tgt = client.get(final_job["downloads"]["tgt"])
            assert dl_tgt.status_code == 200
            assert "Hello" in dl_tgt.text

            dl_bi = client.get(final_job["downloads"]["bilingual"])
            assert dl_bi.status_code == 200
            assert "こんにちは" in dl_bi.text
    finally:
        manager.shutdown()


def test_offline_job_cancellation(tmp_path: Path) -> None:
    started = threading.Event()

    def _blocking_runner(job: OfflineJob, on_log: Any, cancel_event: threading.Event) -> dict[str, Any]:
        started.set()
        cancel_event.wait(timeout=5.0)
        return {"cancelled": True}

    manager = OfflineJobManager(
        upload_dir=tmp_path / "uploads",
        output_dir=tmp_path / "out",
        runner=_blocking_runner,
    )
    app = create_app(asr_engine=_MockAsr(), llm_client=_MockLiveLLM(lambda _p: {"text": "ok"}), job_manager=manager)
    try:
        with TestClient(app) as client:
            res = client.post(
                "/api/offline/jobs?source_lang=ja&target_lang=en",
                headers={"X-Filename": "clip.srt"},
                content=b"1\n00:00:00,000 --> 00:00:01,000\ntest\n",
            )
            assert res.status_code == 202
            job_id = res.json()["id"]
            assert started.wait(timeout=3.0)

            cancel_res = client.post(f"/api/offline/jobs/{job_id}/cancel")
            assert cancel_res.status_code == 200

            deadline = time.monotonic() + 3.0
            state = ""
            while time.monotonic() < deadline:
                state = client.get(f"/api/offline/jobs/{job_id}").json()["status"]
                if state == "cancelled":
                    break
                time.sleep(0.05)
            assert state == "cancelled"
    finally:
        manager.shutdown()


def _make_voice_frame(f0_hz: float, frame_idx: int, bright: bool = False) -> np.ndarray:
    t = (np.arange(512, dtype=np.float32) + frame_idx * 512) / 16000.0
    if bright:
        sig = 0.14 * np.sin(2 * np.pi * f0_hz * t) + 0.12 * np.sin(2 * np.pi * (f0_hz * 4.0) * t) + 0.10 * np.sin(2 * np.pi * (f0_hz * 7.0) * t)
    else:
        sig = 0.20 * np.sin(2 * np.pi * f0_hz * t) + 0.14 * np.sin(2 * np.pi * (f0_hz * 2.0) * t) + 0.05 * np.sin(2 * np.pi * (f0_hz * 3.0) * t)
    return sig.astype(np.float32)


def test_vad_speaker_change_splits_turns_and_tracks_speakers() -> None:
    seg = StreamingSpeechSegmenter(
        threshold=0.35,
        min_speech_ms=250,
        min_silence_ms=320,
        max_speech_ms=3800,
        enable_speaker_split=True,
        speech_prob_fn=lambda chunk: 0.85 if float(np.sqrt(np.mean(chunk * chunk))) > 0.02 else 0.05,
    )
    emitted = []
    # Speaker 1 (low male voice, 110 Hz) for ~1.15s (36 frames)
    for i in range(36):
        emitted.extend(seg.push(_make_voice_frame(110.0, i, bright=False)))
    # Immediately switch to Speaker 2 (bright female voice, 260 Hz) with ZERO silence gap!
    for i in range(36, 60):
        emitted.extend(seg.push(_make_voice_frame(260.0, i, bright=True)))
    # Trailing silence to finalize Speaker 2
    for _ in range(14):
        emitted.extend(seg.push(np.zeros(512, dtype=np.float32)))

    assert len(emitted) >= 2
    assert emitted[0].split_reason == "speaker_change"
    assert emitted[0].speaker_id == "S1"
    assert emitted[1].speaker_id == "S2"
    assert emitted[1].speaker_changed is True


def test_vad_hysteresis_rejects_single_click_and_tightens_long_pause() -> None:
    # Single-frame click must NOT trigger speech onset (requires 2 consecutive frames >= threshold)
    click_probs = iter([0.05, 0.90, 0.05, 0.05, 0.05])
    seg_click = StreamingSpeechSegmenter(
        threshold=0.35,
        speech_prob_fn=lambda _c: next(click_probs, 0.0),
    )
    for _ in range(5):
        assert seg_click.push(np.full(512, 0.1, dtype=np.float32)) == []
    assert seg_click.flush() == []

    # Long speech (~2.9s = 90 frames) should finalize on a crisp 160ms (5 frames) silence instead of 320ms
    probs = iter([0.85] * 90 + [0.05] * 6)
    seg_long = StreamingSpeechSegmenter(
        threshold=0.35,
        min_silence_ms=320,
        max_speech_ms=3800,
        enable_speaker_split=False,
        speech_prob_fn=lambda _c: next(probs, 0.0),
    )
    emitted = []
    for _ in range(96):
        emitted.extend(seg_long.push(np.full(512, 0.12, dtype=np.float32)))
    assert len(emitted) == 1
    assert emitted[0].split_reason == "silence"


def test_live_translator_clears_history_on_target_switch_and_blocks_vi_in_en() -> None:
    # First translate JA -> VI, then switch to JA -> EN: history must clear and Vietnamese leak must retry!
    calls = {"n": 0}

    def _reply(payload: dict[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        if payload.get("target_lang") == "vi":
            return {"text": "Chào buổi sáng nhé"}
        # Simulate model accidentally leaking Vietnamese on first EN attempt, then succeeding on retry
        if calls["n"] == 2:
            return {"text": "Hôm nay trời đẹp lắm"}
        return {"text": "The weather is lovely today"}

    llm = _MockLiveLLM(_reply)
    tr = LiveTranslator(llm, source_lang="ja", target_lang="vi")
    r_vi = tr.translate("おはようございます", lang="ja", speaker="S1")
    assert r_vi["text"] == "Chào buổi sáng nhé"
    assert len(tr.history) == 1
    assert tr.history[0]["speaker"] == "S1"

    tr.configure(target_lang="en")
    assert len(tr.history) == 0  # Prior Vietnamese history cleared immediately!

    r_en = tr.translate("今日はいい天気ですね", lang="ja", speaker="S2")
    assert r_en["target_lang"] == "en"
    assert r_en["text"] == "The weather is lovely today"
    assert llm.calls[1]["user"]["previous_context"] == []
    assert llm.calls[1]["user"]["speaker"] == "S2"
