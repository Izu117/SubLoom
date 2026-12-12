"""Unit tests for SubLoom live VAD, draft buffer, translator, and FastAPI/WebSocket server."""

from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
from http.client import IncompleteRead
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, urlsplit
from urllib.request import ProxyHandler

from fastapi.testclient import TestClient
import numpy as np
import pytest

from Engine.live_draft import HypothesisBuffer
from Engine import live_server, llm
from Engine.hardware import GpuInfo
from Engine.live_server import ServerRuntimeInfo, build_runtime_app, compute_safe_gpu_layers, create_app
from Engine.live_translator import LIVE_TRANSLATION_SCHEMA, LiveTranslator, VALID_TARGET_LANGS, normalize_routing
from Engine.live_vad import SpeechSegment, StreamingSpeechSegmenter
from Engine.llm import GoogleFreeTranslator, IncompleteResponse, OpenAICompatibleChat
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


class _MockGoogle:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    def translate(self, text: str, *, src_lang: str, tgt_lang: str) -> str:
        self.calls.append((text, src_lang, tgt_lang))
        return "  Thank\u200b you.  "


def _json_response(data: Any) -> BytesIO:
    return BytesIO(json.dumps(data).encode("utf-8"))


class _TruncatedResponse(BytesIO):
    def read(self, *args):
        raise IncompleteRead(b'{"partial":', 10)


@pytest.mark.parametrize("lang", VALID_TARGET_LANGS)
def test_google_free_translator_segments_and_language_codes(monkeypatch, lang) -> None:
    def open_response(url, *, timeout):
        parts = urlsplit(url)
        assert parts.netloc == "translate.googleapis.com"
        assert parts.path == "/translate_a/single"
        assert parse_qs(parts.query) == {
            "client": ["gtx"], "sl": ["zh-CN"], "tl": ["zh-CN" if lang == "zh" else lang],
            "dt": ["t"], "q": ["你好 & 再見"],
        }
        assert timeout == 6
        return _json_response([[[' Hello! ', '你好'], [None], ['Goodbye.', '再見']], None, 'zh-CN'])

    monkeypatch.setattr(llm, "urlopen", open_response)
    assert GoogleFreeTranslator().translate("你好 & 再見", src_lang="zh", tgt_lang=lang) == "Hello! Goodbye."


@pytest.mark.parametrize(("error", "fallback"), [
    (429, [["Hello!", "ja"]]),
    (503, {"sentences": [{"trans": "Hello!"}]}),
    (None, ["Hello!"]),
    ("incomplete", ["Hello!"]),
])
def test_google_free_translator_fallback(monkeypatch, error, fallback) -> None:
    calls = []

    def open_response(url, *, timeout):
        calls.append(urlsplit(url).netloc)
        assert timeout == 6
        if len(calls) == 1:
            if error is None:
                raise URLError("offline")
            if error == "incomplete":
                return _TruncatedResponse()
            raise HTTPError(url, error, "try again", {}, BytesIO())
        assert urlsplit(url).path == "/translate_a/t"
        assert parse_qs(urlsplit(url).query) == {
            "client": ["dict-chrome-ex"], "sl": ["auto"], "tl": ["en"], "q": ["こんにちは"],
        }
        return _json_response(fallback)

    monkeypatch.setattr(llm, "urlopen", open_response)
    monkeypatch.setattr(llm.time, "sleep", calls.append)
    assert GoogleFreeTranslator().translate("こんにちは", src_lang="auto", tgt_lang="en") == "Hello!"
    assert calls == ["translate.googleapis.com", 0.35, "clients5.google.com"]


@pytest.mark.parametrize(("error", "count"), [(403, 1), (429, 2), (500, 2)])
def test_google_free_translator_failure_is_concise(monkeypatch, error, count) -> None:
    attempts = []

    def fail(url, *, timeout):
        attempts.append(url)
        raise HTTPError(url, error, "provider detail", {}, BytesIO())

    monkeypatch.setattr(llm, "urlopen", fail)
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match=rf"^Google Translate .+ \(HTTP {error}\)\.$"):
        GoogleFreeTranslator().translate("Hello", src_lang="en", tgt_lang="de")
    assert len(attempts) == count


def test_google_free_translator_rejects_empty_response(monkeypatch) -> None:
    monkeypatch.setattr(llm, "urlopen", lambda url, timeout: _json_response([[[], [None], ["  "]]]))
    with pytest.raises(RuntimeError, match="no translation"):
        GoogleFreeTranslator().translate("Hello", src_lang="en", tgt_lang="de")


@pytest.mark.parametrize("url", ["file:///temp", "ftp://example.test", "localhost:1234", "https:///v1",
                                 "http://user:key@localhost", "https://example.test/?secret=value"])
def test_openai_compatible_rejects_invalid_base_urls(url) -> None:
    with pytest.raises(ValueError, match="LLM URL"):
        OpenAICompatibleChat(url)


@pytest.mark.parametrize(("url", "endpoint", "online"), [
    ("http://127.0.0.1:11434", "http://127.0.0.1:11434/v1/chat/completions", False),
    ("http://localhost:1234/v1/", "http://localhost:1234/v1/chat/completions", False),
    ("http://[::1]:1234/v1", "http://[::1]:1234/v1/chat/completions", False),
    ("https://api.example.test/subloom", "https://api.example.test/subloom/v1/chat/completions", True),
    ("http://v1", "http://v1/v1/chat/completions", True),
])
def test_openai_compatible_endpoint_and_proxy_routing(monkeypatch, url, endpoint, online) -> None:
    handlers = []

    def build(*args):
        handlers.extend(args)
        return object()

    monkeypatch.setattr(llm, "build_opener", build)
    chat = OpenAICompatibleChat(url)
    assert chat.endpoint == endpoint
    assert chat.online is online
    if online:
        assert handlers == []
    else:
        assert len(handlers) == 1 and isinstance(handlers[0], ProxyHandler)
        assert handlers[0].proxies == {}


@pytest.mark.parametrize("rejection", [400, 422])
@pytest.mark.parametrize("content", [
    '```json\n{"text":"Hello"}\n```',
    'Here is the result: {"text":"Hello"}\nEnd of response.',
])
def test_openai_compatible_strict_schema_fallback_and_bearer(monkeypatch, rejection, content) -> None:
    chat = OpenAICompatibleChat("http://localhost:1234/v1/", api_key="test-key", model="test-model")
    payloads = []

    def open_response(request, *, timeout):
        assert request.full_url == "http://localhost:1234/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer test-key"
        assert timeout == 30
        payloads.append(json.loads(request.data))
        if len(payloads) == 1:
            raise HTTPError(request.full_url, rejection, "unsupported schema", {}, BytesIO())
        return _json_response({"choices": [{"message": {"content": content}}]})

    monkeypatch.setattr(chat.opener, "open", open_response)
    assert chat.ask_json("Translate", {"current": "こんにちは"}, LIVE_TRANSLATION_SCHEMA, tokens=90) == {"text": "Hello"}
    assert payloads[0]["response_format"]["json_schema"] == {
        "name": "result", "strict": True, "schema": LIVE_TRANSLATION_SCHEMA,
    }
    assert payloads[0]["model"] == "test-model"
    assert payloads[0]["max_tokens"] == 90
    assert payloads[1] == {name: value for name, value in payloads[0].items() if name != "response_format"}


@pytest.mark.parametrize("status", [401, 500])
def test_openai_compatible_http_failure_does_not_retry_or_leak_key(monkeypatch, status) -> None:
    api_key = "test-api-key"
    chat = OpenAICompatibleChat("https://api.example.test", api_key=api_key)
    payloads = []

    def reject(request, *, timeout):
        payloads.append(json.loads(request.data))
        raise HTTPError(request.full_url, status, api_key, {}, BytesIO(api_key.encode()))

    monkeypatch.setattr(chat.opener, "open", reject)
    with pytest.raises(RuntimeError, match=rf"^OpenAI-compatible API failed \(HTTP {status}\)\.$") as error:
        chat.ask_json("Translate", "Bonjour", LIVE_TRANSLATION_SCHEMA)
    assert len(payloads) == 1 and "response_format" in payloads[0]
    assert api_key not in "".join(traceback.format_exception(error.value))


def test_openai_compatible_truncated_http_response(monkeypatch) -> None:
    chat = OpenAICompatibleChat("https://api.example.test")
    monkeypatch.setattr(chat.opener, "open", lambda request, timeout: _TruncatedResponse())
    with pytest.raises(RuntimeError, match=r"^OpenAI-compatible API unavailable\.$"):
        chat.ask_json("Translate", "Bonjour", LIVE_TRANSLATION_SCHEMA)


@pytest.mark.parametrize(("finish_reason", "content", "error"), [
    ("stop", '{"text":"Hello"}', None),
    ("stop", '```json\n{"text":"Hello"}\n```', None),
    ("stop", '```\n{"text":"Hello"}\n```', None),
    ("stop", '```json {"text":"Hello"}```', None),
    ("stop", '```{"text":"Hello"}```', None),
    ("length", '{"text":"Hello"}', "max_tokens"),
    ("stop", "[]", "Expected a JSON object"),
    ("stop", "malformed", "invalid JSON content"),
    ("stop", 'Preamble {malformed}', "invalid JSON content"),
])
def test_openai_compatible_default_model_and_response_validation(monkeypatch, finish_reason, content, error) -> None:
    chat = OpenAICompatibleChat("https://api.example.test")

    def open_response(request, *, timeout):
        payload = json.loads(request.data)
        assert payload["model"] == "default"
        assert "response_format" in payload
        assert not request.has_header("Authorization")
        return _json_response({"choices": [{"finish_reason": finish_reason, "message": {"content": content}}]})

    monkeypatch.setattr(chat.opener, "open", open_response)
    if error:
        with pytest.raises(IncompleteResponse, match=error):
            chat.ask_json("Translate", "Bonjour", LIVE_TRANSLATION_SCHEMA)
    else:
        assert chat.ask_json("Translate", "Bonjour", LIVE_TRANSLATION_SCHEMA) == {"text": "Hello"}


def test_live_translator_switches_backends_and_keeps_speaker_history(monkeypatch) -> None:
    llm_client = _MockLiveLLM(lambda _: {"text": "Local reply."})
    google = _MockGoogle()
    monkeypatch.setattr("Engine.live_translator.GoogleFreeTranslator", lambda: google)
    translator = LiveTranslator(llm_client)
    assert translator.translate("ありがとう")["text"] == "Local reply."

    translator.configure(translator_backend="google")
    assert not translator.history
    assert translator.translate("ありがとう", expected_backend="local")["text"] == ""
    assert google.calls == []
    assert translator.translate("  ありがとう  ", speaker="s1")["text"] == "Thank you."
    assert google.calls == [("ありがとう", "ja", "en")]
    assert list(translator.history) == [{"src": "ありがとう", "out": "Thank you.", "speaker": "s1"}]
    assert translator.translate("Hello there!")["llm_ms"] == 0
    assert len(google.calls) == 1

    translator.configure(translator_backend="local")
    assert translator.translate("ありがとう")["text"] == "Local reply."
    assert llm_client.calls[-1]["user"]["previous_context"] == []
    with pytest.raises(ValueError, match="Unsupported translator backend"):
        translator.configure(translator_backend="invalid")
    assert translator.translator_backend == "local"

    for backend in ("local", "openai"):
        with pytest.raises(RuntimeError, match="Local/OpenAI LLM client is not loaded"):
            LiveTranslator(translator_backend=backend).translate("ありがとう")


def test_google_only_server_health_text_and_ws(monkeypatch) -> None:
    monkeypatch.setattr(live_server, "query_vram_mb", lambda: {})
    google = _MockGoogle()
    app = create_app(_MockAsr(), default_translator="google", google_client=google)
    assert app.state.llm_client is None
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["translator_backend"] == "google"
        assert health["available_translators"] == ["google"]
        assert health["online_translation"] is True
        cue = {"text": "ありがとう", "source_lang": "ja", "target_lang": "en"}
        for backend in ("auto", "google"):
            result = client.post("/api/translate-text", json={**cue, "translator_backend": backend})
            assert result.status_code == 200
            assert result.json()["text"] == "Thank you."
        assert client.post("/api/translate-text", json={**cue, "translator_backend": "typo"}).status_code == 400
        unavailable = client.post("/api/translate-text", json={**cue, "translator_backend": "local"})
        assert unavailable.status_code == 503
        assert "unavailable" in unavailable.json()["detail"]

        with client.websocket_connect("/ws/live") as ws:
            assert ws.receive_json()["translator_backend"] == "google"
            ws.send_json({"type": "config", "translator_backend": "local", "target_lang": "vi"})
            error = ws.receive_json()
            assert error["type"] == "error" and error["code"] == "translator_unavailable"
            ws.send_json({"type": "config", "translator_backend": "auto"})
            configured = ws.receive_json()
            assert configured["translator_backend"] == "google"
            assert configured["target_lang"] == "en"
            ws.send_json({"type": "cc", "text": cue["text"], "lang": "ja"})
            subtitle = ws.receive_json()
            assert subtitle["type"] == "subtitle" and subtitle["text"] == "Thank you."
    assert google.calls == [("ありがとう", "ja", "en")] * 3


def test_ws_live_rejects_unavailable_local_and_blocks_online_leak(monkeypatch) -> None:
    google = _MockGoogle()
    monkeypatch.setattr(GoogleFreeTranslator, "translate", lambda _, *args, **kwargs: google.translate(*args, **kwargs))
    app = create_app(_MockAsr(), default_translator="google")
    segmenter_calls = []

    class Segmenter:
        def __init__(self, *, threshold):
            self.threshold = threshold

        def reset(self):
            segmenter_calls.append("reset")

        def push(self, pcm):
            segmenter_calls.append("push")
            return [SpeechSegment(pcm, duration_sec=0.5)]

        def flush(self):
            segmenter_calls.append("flush")
            return []

    monkeypatch.setattr(live_server, "StreamingSpeechSegmenter", Segmenter)
    translation_waiting = threading.Event()
    run_on_gpu = live_server._run_on_gpu

    async def observe_translation_wait(lock, *args, **kwargs):
        if lock is app.state.llm_lock:
            translation_waiting.set()
        return await run_on_gpu(lock, *args, **kwargs)

    monkeypatch.setattr(live_server, "_run_on_gpu", observe_translation_wait)

    with TestClient(app) as client, client.websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["available_translators"] == ["google"]
        client.portal.call(app.state.llm_lock.acquire)
        try:
            ws.send_json({"type": "cc", "text": "こんにちは", "lang": "ja"})
            assert translation_waiting.wait(timeout=2)
            ws.send_json({"type": "cc", "text": "さようなら", "lang": "ja"})
            ws.send_json({"type": "config", "translator_backend": "local"})
            assert ws.receive_json() == {
                "type": "error",
                "code": "translator_unavailable",
                "message": "Translator 'local' is not available on this server (available: google).",
            }

            ws.send_json({"type": "config", "drafts": False})
            assert ws.receive_json()["state"] == "configured"
            ws.send_json({"type": "cc", "text": "おはようございます", "lang": "ja"})
            ws.send_bytes(b"\x00\x00")
            ws.send_json({"type": "flush"})
            ws.send_json({"type": "ping"})
            assert ws.receive_json() == {"type": "status", "state": "pong"}
            assert segmenter_calls == ["reset"]
            assert google.calls == []
        finally:
            client.portal.call(app.state.llm_lock.release)

        ws.send_json({"type": "config", "translator_backend": "google"})
        configured = ws.receive_json()
        assert configured["state"] == "configured" and configured["translator_backend"] == "google"
        ws.send_json({"type": "cc", "text": "ありがとう", "lang": "ja"})
        subtitle = ws.receive_json()
        assert subtitle["type"] == "subtitle" and subtitle["text"] == "Thank you."

    assert google.calls == [("ありがとう", "ja", "en")]


def test_live_server_ws_backend_hot_switch(monkeypatch) -> None:
    monkeypatch.setattr(live_server, "query_vram_mb", lambda: {})
    client = _MockLiveLLM(lambda _: {"text": "Local reply."})
    google = _MockGoogle()
    with TestClient(create_app(_MockAsr(), client, google_client=google)) as http:
        with http.websocket_connect("/ws/live") as ws:
            assert ws.receive_json()["available_translators"] == ["local", "google"]
            for requested, effective, output in [
                ("google", "google", "Thank you."), ("auto", "local", "Local reply."),
            ]:
                ws.send_json({"type": "config", "translator_backend": requested})
                assert ws.receive_json()["translator_backend"] == effective
                ws.send_json({"type": "cc", "text": "ありがとう", "lang": "ja"})
                assert ws.receive_json()["text"] == output
    assert len(client.calls) == len(google.calls) == 1


def _use_deterministic_vad(monkeypatch) -> None:
    monkeypatch.setattr(
        live_server, "StreamingSpeechSegmenter",
        lambda **settings: StreamingSpeechSegmenter(
            **settings, min_speech_ms=150, enable_speaker_split=False,
            speech_prob_fn=lambda _: 0.9,
        ),
    )


def test_backend_switch_discards_partial_utterance(monkeypatch) -> None:
    _use_deterministic_vad(monkeypatch)
    heard = []

    class Asr(_MockAsr):
        def transcribe(self, pcm, source_lang):
            heard.append(pcm.copy())
            return "ありがとう", "ja", 1

    google = _MockGoogle()
    local = _MockLiveLLM(lambda _: {"text": "Local."})
    with TestClient(create_app(Asr(), local, google_client=google)) as http, http.websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["translator_backend"] == "local"
        ws.send_json({"type": "config", "drafts": False})
        assert ws.receive_json()["state"] == "configured"
        ws.send_bytes(np.full(512 * 12 + 37, 12000, dtype="<i2").tobytes())
        ws.send_json({"type": "config", "translator_backend": "google"})
        assert ws.receive_json()["translator_backend"] == "google"
        ws.send_bytes(np.full(512 * 12 + 19, -8000, dtype="<i2").tobytes())
        ws.send_json({"type": "flush"})
        assert ws.receive_json()["state"] == "processing"
        assert ws.receive_json()["text"] == "Thank you."
        assert ws.receive_json()["state"] == "listening"
        assert ws.receive_json()["state"] == "flushed"
        ws.send_bytes(np.full(512 * 12, 12000, dtype="<i2").tobytes())
        ws.send_json({"type": "config", "translator_backend": "local", "source_lang": "invalid"})
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "config", "translator_backend": "google"})
        assert ws.receive_json()["translator_backend"] == "google"
        ws.send_json({"type": "flush"})
        assert ws.receive_json()["state"] == "flushed"

    assert len(heard) == 1 and heard[0].size == 512 * 12 + 19
    assert np.all(heard[0] < 0)
    assert google.calls == [("ありがとう", "ja", "en")]
    assert local.calls == []


def test_source_switch_resets_context_and_queue(monkeypatch) -> None:
    _use_deterministic_vad(monkeypatch)
    client = _MockLiveLLM(lambda _: {"text": "Hello."})
    app = create_app(_MockAsr(), client)
    translation_waiting = threading.Event()
    run_on_gpu = live_server._run_on_gpu

    async def observe_translation_wait(lock, *args, **kwargs):
        if lock is app.state.llm_lock:
            translation_waiting.set()
        return await run_on_gpu(lock, *args, **kwargs)

    monkeypatch.setattr(live_server, "_run_on_gpu", observe_translation_wait)
    with TestClient(app) as http, http.websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "config", "source_lang": "ja", "drafts": False})
        assert ws.receive_json()["source_lang"] == "ja"
        ws.send_json({"type": "cc", "text": "こんにちは"})
        assert ws.receive_json()["text"] == "Hello."
        translation_waiting.clear()

        http.portal.call(app.state.llm_lock.acquire)
        try:
            ws.send_json({"type": "cc", "text": "ありがとう"})
            assert translation_waiting.wait(timeout=2)
            ws.send_json({"type": "cc", "text": "さようなら"})
            ws.send_bytes(np.full(512 * 12 + 17, 12000, dtype="<i2").tobytes())
            ws.send_json({"type": "config", "source_lang": "ko"})
            assert ws.receive_json()["source_lang"] == "ko"
        finally:
            http.portal.call(app.state.llm_lock.release)
        ws.send_json({"type": "flush"})
        assert ws.receive_json() == {"type": "status", "state": "flushed"}
        ws.send_json({"type": "cc", "text": "안녕하세요"})
        assert ws.receive_json()["lang"] == "ko"

    assert [call["user"]["current"] for call in client.calls] == ["こんにちは", "안녕하세요"]
    assert client.calls[-1]["user"]["previous_context"] == []


def test_flush_waits_for_final_subtitle_before_acknowledging(monkeypatch) -> None:
    _use_deterministic_vad(monkeypatch)
    client = _MockLiveLLM(lambda _: {"text": "Final line."})
    with TestClient(create_app(_MockAsr(), client)) as http, http.websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "config", "drafts": False})
        assert ws.receive_json()["state"] == "configured"
        ws.send_bytes(np.full(512 * 12, 12000, dtype="<i2").tobytes())
        ws.send_json({"type": "flush"})
        assert ws.receive_json()["state"] == "processing"
        assert ws.receive_json()["text"] == "Final line."
        assert ws.receive_json()["state"] == "listening"
        assert ws.receive_json()["state"] == "flushed"


def test_flush_timeout_does_not_acknowledge_undelivered_cue(monkeypatch) -> None:
    monkeypatch.setattr(live_server, "_FLUSH_TIMEOUT_SEC", 0.05)
    client = _MockLiveLLM(lambda _: {"text": "Delayed line."})
    app = create_app(_MockAsr(), client)
    with TestClient(app) as http, http.websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["type"] == "ready"
        http.portal.call(app.state.llm_lock.acquire)
        try:
            ws.send_json({"type": "cc", "text": "こんにちは"})
            ws.send_json({"type": "flush"})
            error = ws.receive_json()
            assert error["type"] == "error" and error["code"] == "flush_timeout"
            assert client.calls == []
        finally:
            http.portal.call(app.state.llm_lock.release)
        assert ws.receive_json()["text"] == "Delayed line."


@pytest.mark.parametrize("first_asr_text", ["ありがとうございます", ""])
def test_live_server_ws_recovers_after_failed_or_empty_segment(monkeypatch, first_asr_text) -> None:
    class Segmenter:
        def __init__(self, *, threshold):
            self.threshold = threshold

        def push(self, pcm):
            return [SpeechSegment(pcm, duration_sec=0.5)]

    transcripts = iter([first_asr_text, "こんにちは"])
    google_hosts = []

    def open_response(url, *, timeout):
        google_hosts.append(urlsplit(url).netloc)
        if first_asr_text and len(google_hosts) <= 2:
            return _TruncatedResponse()
        return _json_response([[["Hello", "こんにちは"]]])

    asr = _MockAsr()
    monkeypatch.setattr(asr, "transcribe", lambda pcm, source_lang: (next(transcripts), "ja", 42))
    monkeypatch.setattr(live_server, "StreamingSpeechSegmenter", Segmenter)
    monkeypatch.setattr(live_server, "query_vram_mb", lambda: {})
    monkeypatch.setattr(llm, "urlopen", open_response)
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)

    with TestClient(create_app(asr, default_translator="google")) as http:
        with http.websocket_connect("/ws/live") as ws:
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "config", "drafts": False})
            assert ws.receive_json()["state"] == "configured"
            ws.send_bytes(b"\x00\x00")
            assert ws.receive_json() == {"type": "status", "state": "processing"}
            if first_asr_text:
                assert ws.receive_json() == {"type": "error", "message": "Google Translate unavailable."}
                assert http.get("/api/status").json()["sessions"][0]["state"] == "listening"
                assert google_hosts == ["translate.googleapis.com", "clients5.google.com"]
            else:
                assert ws.receive_json() == {"type": "status", "state": "listening"}
                assert http.get("/api/status").json()["sessions"][0]["state"] == "listening"
            ws.send_bytes(b"\x00\x00")
            if first_asr_text:
                assert ws.receive_json() == {"type": "status", "state": "listening"}
            assert ws.receive_json() == {"type": "status", "state": "processing"}
            subtitle = ws.receive_json()
            assert subtitle["type"] == "subtitle" and subtitle["text"] == "Hello"
            assert ws.receive_json() == {"type": "status", "state": "listening"}
            session = http.get("/api/status").json()["sessions"][0]
            assert session["state"] == "listening" and session["cues"] == 1


@pytest.mark.parametrize("translator", ["local", "google"])
def test_build_runtime_app_rejects_conflicting_llm_url_and_translator(translator) -> None:
    with pytest.raises(ValueError, match=f"--llm-url cannot be combined with --translator {translator}"):
        build_runtime_app(translator=translator, llm_url="http://127.0.0.1:11434")


def test_runtime_backend_selection_and_asset_fallback(monkeypatch, tmp_path) -> None:
    llama = tmp_path / "llama-server.exe"
    gguf = tmp_path / "model.gguf"
    mock_chat = _MockLiveLLM(lambda _: {"text": "Local reply."})
    spawned = []

    class Asr(_MockAsr):
        def __init__(self, backend, *, device, torch_dtype, whisper_compute_type):
            assert (backend, device, whisper_compute_type) == ("whisper-small", "cpu", "int8")

        def load(self): pass
        def warmup(self): pass
        def unload(self): pass

    @contextmanager
    def launch(_log, *, model_path, **_kwargs):
        spawned.append(model_path)
        yield mock_chat

    monkeypatch.setattr(live_server, "detect_gpu_info", lambda: GpuInfo("CPU", 0, 0, 0, False))
    monkeypatch.setattr(live_server, "query_vram_mb", lambda: {})
    monkeypatch.setattr(live_server, "LiveAsrEngine", Asr)
    monkeypatch.setattr(live_server, "configure_env", lambda: None)
    monkeypatch.setattr(live_server, "register_cuda_dlls", lambda: None)
    monkeypatch.setattr(live_server, "resolve_llm_path", lambda _: gguf)
    monkeypatch.setattr(live_server, "llama_server", launch)
    monkeypatch.setattr(live_server, "LLAMA_SERVER", llama)
    monkeypatch.setenv("SUBLOOM_LLM_API_KEY", "test-key")
    google = _MockGoogle()
    monkeypatch.setattr(live_server, "GoogleFreeTranslator", lambda: google)
    cue = {"text": "ありがとう", "source_lang": "ja", "target_lang": "en"}

    with pytest.raises(FileNotFoundError, match="llama-server.exe"):
        build_runtime_app(profile_name="gtx-low", translator="local")
    with pytest.raises(ValueError, match="requires --llm-url"):
        build_runtime_app(profile_name="gtx-low", translator="openai")
    # Missing local assets used to route the default request to Google.
    with TestClient(build_runtime_app(profile_name="gtx-low")) as http:
        for route in ("/health", "/api/health", "/api/status"):
            health = http.get(route).json()
            assert health["effective_translator"] == "local_unavailable"
            assert health["online_translation"] is False
            assert health["status"] == "degraded" and health["asr_status"] == "ready"
            assert health["translation_error"]["code"] == "local_translator_unavailable"
        for payload in (cue, {**cue, "translator_backend": "auto"}, {**cue, "translator_backend": "local"}):
            unavailable = http.post("/api/translate-text", json=payload)
            assert unavailable.status_code == 503
            assert unavailable.json()["detail"]["code"] == "local_translator_unavailable"
        with http.websocket_connect("/ws/live") as ws:
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "config"})
            assert ws.receive_json()["code"] == "local_translator_unavailable"
    assert google.calls == []
    with TestClient(build_runtime_app(profile_name="gtx-low", allow_online_translation=True)) as http:
        assert http.get("/api/status").json()["effective_translator"] == "google"

    llama.touch()
    with pytest.raises(FileNotFoundError, match="model.gguf"):
        build_runtime_app(profile_name="gtx-low", translator="local")
    gguf.touch()
    with TestClient(build_runtime_app(profile_name="lite")) as http:
        health = http.get("/health").json()
        assert health["translator_backend"] == health["effective_translator"] == "google"
        assert health["online_translation"] is True
        assert http.post("/api/translate-text", json=cue).json()["text"] == "Thank you."
    with TestClient(build_runtime_app(profile_name="gtx-low", translator="google")) as http:
        assert http.app.state.llm_client is None
        assert http.post("/api/translate-text", json=cue).json()["text"] == "Thank you."
    with TestClient(build_runtime_app(
        profile_name="gtx-low", translator="external", llm_url="https://api.example.test/v1", llm_model="demo",
    )) as http:
        health = http.get("/health").json()
        assert health["status"] == "ok"
        assert health["available_translators"] == ["openai", "google"]
        assert health["translator_backend"] == "openai" and health["online_translation"] is True
        assert health["effective_translator"] == "openai"
        assert health["gpu_layers"] == 0 and health["llm"] == "demo"
        assert http.app.state.llm_client.api_key == "test-key"
        stale = http.post("/api/translate-text", json={**cue, "translator_backend": "external", "online_translation": False})
        assert stale.status_code == 409
        assert stale.json()["detail"]["code"] == "translation_route_changed"
        with http.websocket_connect("/ws/live") as ws:
            assert "openai" in ws.receive_json()["available_translators"]
            ws.send_json({"type": "config", "translator_backend": "external"})
            configured = ws.receive_json()
            assert configured["state"] == "configured" and configured["translator_backend"] == "openai"
    assert spawned == []
    with TestClient(build_runtime_app(profile_name="gtx-low")) as http:
        assert http.get("/health").json()["translator_backend"] == "local"
    assert spawned == [gguf]

    @contextmanager
    def fail_launch(*args, **kwargs):
        raise RuntimeError("model failed to start")
        yield

    monkeypatch.setattr(live_server, "llama_server", fail_launch)
    with TestClient(build_runtime_app(profile_name="gtx-low")) as http:
        health = http.get("/api/health").json()
        assert health["status"] == "degraded"
        assert health["effective_translator"] == "local_unavailable"
        assert health["translation_error"]["code"] == "local_translator_unavailable"


def test_ws_live_missing_local_allows_only_explicit_google(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(live_server, "detect_gpu_info", lambda: GpuInfo("CPU", 0, 0, 0, False))
    monkeypatch.setattr(live_server, "query_vram_mb", lambda: {})
    monkeypatch.setattr(live_server, "configure_env", lambda: None)
    monkeypatch.setattr(live_server, "register_cuda_dlls", lambda: None)
    monkeypatch.setattr(live_server, "LLAMA_SERVER", tmp_path / "llama-server.exe")
    monkeypatch.setattr(live_server, "resolve_llm_path", lambda _: tmp_path / "missing.gguf")
    monkeypatch.setattr(live_server.LiveAsrEngine, "load", lambda self: None)
    monkeypatch.setattr(live_server.LiveAsrEngine, "warmup", lambda self: None)
    google = _MockGoogle()
    monkeypatch.setattr(live_server, "GoogleFreeTranslator", lambda: google)
    cc = {"type": "cc", "text": "ありがとう", "lang": "ja"}

    with TestClient(build_runtime_app(profile_name="gtx-low")) as http:
        health = http.get("/api/health").json()
        assert health["status"] == "degraded" and health["asr_ready"] is True
        assert health["available_translators"] == ["google"]
        for backend in ("auto", "local"):
            with http.websocket_connect("/ws/live") as ws:
                assert ws.receive_json()["type"] == "ready"
                ws.send_json(cc)
                ws.send_json({"type": "config", "translator_backend": backend})
                assert ws.receive_json()["code"] == "local_translator_unavailable"
                ws.send_json(cc)
                ws.send_json({"type": "ping"})
                assert ws.receive_json() == {"type": "status", "state": "pong"}
        assert google.calls == []

        with http.websocket_connect("/ws/live") as ws:
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "config", "translator_backend": "google"})
            configured = ws.receive_json()
            assert configured["state"] == "configured" and configured["translator_backend"] == "google"
            ws.send_json(cc)
            assert ws.receive_json()["text"] == "Thank you."
    assert len(google.calls) == 1


def test_live_health_reports_installed_llama_backend(monkeypatch, tmp_path) -> None:
    server = tmp_path / "llama-server.exe"
    server.touch()
    (tmp_path / "ggml-vulkan.dll").touch()
    monkeypatch.setattr(live_server, "LLAMA_SERVER", server)
    monkeypatch.setattr(live_server, "detect_gpu_info", lambda: GpuInfo("RTX 4060", 8192, 8, 9, True))
    monkeypatch.setattr(live_server, "load_local_config", lambda: {"llama_backend": "cuda"})
    monkeypatch.setattr(live_server, "query_vram_mb", lambda: {})
    http = TestClient(build_runtime_app(profile_name="rtx-mid", translator="google"))
    assert http.get("/api/health").json()["llama_backend"] == "vulkan"


def test_health_reports_degraded_after_local_llama_exit(monkeypatch) -> None:
    stopped = threading.Event()

    class LocalClient(_MockLiveLLM):
        def request(self, route, *, timeout):
            assert route == "/health" and timeout == 1
            if stopped.is_set():
                raise ConnectionRefusedError("llama-server exited")
            return {"status": "ok"}

    monkeypatch.setattr(live_server, "query_vram_mb", lambda: {})
    local = LocalClient(lambda _: {"text": "Hello."})
    google = _MockGoogle()
    with TestClient(create_app(_MockAsr(), local, google_client=google)) as http:
        assert http.get("/api/health").json()["status"] == "ok"
        stopped.set()
        health = http.get("/api/status").json()
        assert health["status"] == "degraded"
        assert health["asr_status"] == "ready"
        assert health["effective_translator"] == "local_unavailable"
        assert health["online_translation"] is False
        assert health["available_translators"] == ["google"]
        reply = http.post("/api/translate-text", json={"text": "こんにちは", "source_lang": "ja"})
        assert reply.status_code == 503
        assert reply.json()["detail"]["code"] == "local_translator_unavailable"
    assert local.calls == google.calls == []


def test_health_reports_asr_warmup_failure(monkeypatch) -> None:
    monkeypatch.setattr(live_server, "detect_gpu_info", lambda: GpuInfo("CPU", 0, 0, 0, False))
    monkeypatch.setattr(live_server, "configure_env", lambda: None)
    monkeypatch.setattr(live_server, "register_cuda_dlls", lambda: None)
    monkeypatch.setattr(live_server, "query_vram_mb", lambda: {})
    monkeypatch.setattr(live_server.LiveAsrEngine, "load", lambda self: None)

    def fail_warmup(*args):
        raise RuntimeError("device failed during warmup")

    monkeypatch.setattr(live_server.LiveAsrEngine, "transcribe", fail_warmup)
    with TestClient(build_runtime_app(profile_name="lite")) as http:
        health = http.get("/api/health").json()
        assert health["status"] == "degraded"
        assert health["asr_status"] == "failed"
        assert health["effective_translator"] == "google"
        with http.websocket_connect("/ws/live") as ws:
            assert ws.receive_json()["type"] == "error"


def test_gpu_telemetry_is_nonblocking_and_cached_across_endpoints(monkeypatch) -> None:
    started = threading.Event()
    release = threading.Event()
    queries = []

    def query():
        queries.append(threading.get_ident())
        started.set()
        release.wait(timeout=3)
        return {"vram_used_mb": 100, "vram_total_mb": 1000, "vram_free_mb": 900}

    monkeypatch.setattr(live_server, "query_vram_mb", query)
    with TestClient(create_app(_MockAsr(), default_translator="google")) as http:
        try:
            assert http.get("/api/health").json()["vram_used_mb"] is None
            assert started.wait(timeout=2)
            assert http.get("/api/status").json()["vram_used_mb"] is None
            assert len(queries) == 1
        finally:
            release.set()
        deadline = time.monotonic() + 2
        while http.get("/api/status").json()["vram_used_mb"] is None:
            assert time.monotonic() < deadline
        assert http.get("/api/health").json()["vram_used_mb"] == 100
        assert len(queries) == 1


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


@pytest.mark.parametrize(("profile", "has_binary", "expected_status"), [
    ("lite", True, 503),
    ("rtx-mid", False, 503),
    ("rtx-mid", True, 202),
])
def test_offline_jobs_allowed_when_llama_server_present_in_google_mode(
    monkeypatch, tmp_path, profile, has_binary, expected_status,
) -> None:
    llama = tmp_path / "llama-server.exe"
    if has_binary:
        llama.touch()
    monkeypatch.setattr(live_server, "LLAMA_SERVER", llama)
    info = ServerRuntimeInfo(profile, "mock-asr", "mock-llm", "hy-mt-7b", 0)
    manager = OfflineJobManager(
        upload_dir=tmp_path / "uploads",
        output_dir=tmp_path / "out",
        runner=lambda *_: {},
    )
    app = create_app(_MockAsr(), server_info=info, default_translator="google", job_manager=manager)
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/offline/jobs",
                headers={"X-Filename": "clip.srt"},
                content=b"1\n00:00:00,000 --> 00:00:01,000\nsubtitle\n",
            )

        assert response.status_code == expected_status
        if expected_status == 503:
            assert "requires a full installation" in response.json()["detail"]
            assert not manager.upload_dir.exists()
        else:
            assert response.json()["filename"] == "clip.srt"
            assert response.json()["profile"] == profile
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


def _submit_offline_test_job(manager: OfflineJobManager, job_id: str) -> OfflineJob:
    return manager.submit_job(
        job_id=job_id, filename="clip.srt", input_path=Path("clip.srt"),
        source_lang="ja", target_lang="en", profile="gtx-low",
    )


@pytest.mark.parametrize("before_registration", [True, False], ids=["during-spawn", "after-spawn"])
def test_offline_cancellation_kills_silent_subprocess_tree(monkeypatch, tmp_path, before_registration) -> None:
    ready_path = tmp_path / "child-ready"
    child_script = (
        "import pathlib, sys, time; pathlib.Path(sys.argv[1]).touch(); time.sleep(15)"
    )
    parent_script = (
        "import subprocess, sys, time; "
        "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]], stdout=sys.stdout, stderr=sys.stderr); "
        "time.sleep(15)"
    )
    real_popen = subprocess.Popen
    spawned = threading.Event()
    resume_spawn = threading.Event()
    pipe_eof = threading.Event()
    manager = OfflineJobManager(output_dir=tmp_path)

    def launch(cmd, **kwargs):
        if cmd[:3] != [sys.executable, "-X", "utf8"]:
            return real_popen(cmd, **kwargs)
        gate = "import sys; sys.stdin.buffer.read(1) or sys.exit(1); " if kwargs.get("stdin") == subprocess.PIPE else ""
        proc = real_popen([sys.executable, "-c", gate + parent_script, child_script, str(ready_path)], **kwargs)
        assert proc.stdout is not None
        inherited_pipe = os.dup(proc.stdout.fileno())

        def watch_pipe():
            # EOF requires both quiet processes to release their copy of stdout.
            with os.fdopen(inherited_pipe, "rb") as stream:
                if stream.read(1) == b"":
                    pipe_eof.set()

        threading.Thread(target=watch_pipe, daemon=True).start()
        spawned.set()
        if before_registration:
            resume_spawn.wait(timeout=8)
        return proc

    monkeypatch.setattr(subprocess, "Popen", launch)
    try:
        job = _submit_offline_test_job(manager, "silent")
        assert spawned.wait(timeout=5)
        if not before_registration or os.name != "nt":
            deadline = time.monotonic() + 5
            while not ready_path.is_file() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert ready_path.is_file(), "The subprocess must have a live child before cancellation"
        if not before_registration:
            deadline = time.monotonic() + 2
            while manager._active_proc is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert manager._active_proc is not None
        assert manager.cancel_job(job.id) is job
        resume_spawn.set()
        assert pipe_eof.wait(timeout=5), "A descendant still holds the subprocess stdout pipe"
        deadline = time.monotonic() + 2
        while job.status == "running" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert job.status == "cancelled"
    finally:
        resume_spawn.set()
        manager.shutdown()


def test_offline_history_trims_only_terminal_jobs(tmp_path: Path) -> None:
    blocked = threading.Event()

    def runner(job, _on_log, cancel_event):
        if job.id == "running":
            blocked.set()
            cancel_event.wait(timeout=5)
        return {}

    manager = OfflineJobManager(output_dir=tmp_path, runner=runner)
    try:
        old = _submit_offline_test_job(manager, "older-completed")
        recent = _submit_offline_test_job(manager, "newer-completed")
        active = _submit_offline_test_job(manager, "running")
        assert blocked.wait(timeout=3)
        assert old.status == recent.status == "completed"
        queued = [_submit_offline_test_job(manager, f"queued-{i}") for i in range(28)]
        assert len(manager.list_jobs()) == 30
        assert manager.get_job(old.id) is None
        assert manager.get_job(recent.id) is recent

        queued.extend(_submit_offline_test_job(manager, f"extra-{i}") for i in range(3))
        assert manager.active_count() == len(queued) + 1 == 32
        assert {job["id"] for job in manager.list_jobs()} == {active.id, *(job.id for job in queued)}
        assert manager.get_job(recent.id) is None
        for job in queued[:2]:
            assert manager.cancel_job(job.id).status == "cancelled"
        assert len(manager.list_jobs()) == 30
        assert manager.get_job(active.id) is active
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
