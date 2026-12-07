"""Unit tests for SubLoom live VAD, draft buffer, translator, and FastAPI/WebSocket server."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from Engine.live_draft import HypothesisBuffer
from Engine.live_server import ServerRuntimeInfo, compute_safe_gpu_layers, create_app
from Engine.live_translator import LiveTranslator, VALID_TARGET_LANGS, normalize_routing
from Engine.live_vad import StreamingSpeechSegmenter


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
