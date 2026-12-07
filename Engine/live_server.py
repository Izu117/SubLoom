"""Local loopback FastAPI + WebSocket server for real-time JA/KO/ZH/EN -> 11 global languages subtitles (GTX & RTX)."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
from typing import Any, Callable, Protocol

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from pydantic import BaseModel

from Engine.asr import ASR_BACKENDS
from Engine.asr_guards import (
    clean_qwen_artifacts,
    compute_qwen_token_budget,
    is_repetitive,
    primary_language,
    script_mismatch,
)
from Engine.config import (
    ASR_MODEL_SPECS,
    CACHE_DIR,
    configure_env,
    get_active_profile,
    register_cuda_dlls,
    resolve_llm_path,
)
from Engine.hardware import detect_gpu_info, resolve_runtime_flags
from Engine.live_draft import HypothesisBuffer
from Engine.live_translator import LiveTranslator, VALID_SOURCE_LANGS, VALID_TARGET_LANGS
from Engine.live_vad import SAMPLE_RATE, SpeechSegment, StreamingSpeechSegmenter
from Engine.llm import llama_server
from Engine.translate import JsonChatClient

_QWEN_HINT_MAP = {"ja": "Japanese", "ko": "Korean", "zh": "Chinese", "en": "English"}


class AsrEngineProtocol(Protocol):
    def transcribe(self, audio_f32: np.ndarray, source_lang: str) -> tuple[str, str, int]: ...


@dataclass
class ServerRuntimeInfo:
    hardware_profile: str
    asr_name: str
    llm_name: str
    llm_profile: str
    gpu_layers: int
    llama_backend: str = "cuda"


class TranslateTextRequest(BaseModel):
    text: str
    source_lang: str = "auto"
    target_lang: str = "en"
    pronouns: str = ""
    lang: str | None = None


def query_vram_mb() -> dict[str, int | None]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            used_s, total_s, free_s = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")[:3]]
            return {"vram_used_mb": int(float(used_s)), "vram_total_mb": int(float(total_s)), "vram_free_mb": int(float(free_s))}
    except Exception:
        pass
    return {"vram_used_mb": None, "vram_total_mb": None, "vram_free_mb": None}


def get_free_vram_gib() -> float:
    free_mb = query_vram_mb().get("vram_free_mb")
    return float(free_mb) / 1024.0 if free_mb is not None else 0.0


def compute_safe_gpu_layers(
    model_path: Path,
    free_vram_gib: float,
    *,
    gpu_available: bool = True,
) -> int:
    if not gpu_available:
        return 0
    model_gib = model_path.stat().st_size / (1024**3)
    if free_vram_gib <= 0.0:
        return 99
    headroom_gib = 1.0
    if free_vram_gib >= model_gib + headroom_gib:
        return 99
    est_layers = 48 if "14b" in model_path.name.lower() else (36 if "3b" in model_path.name.lower() else 32)
    available = max(0.5, free_vram_gib - headroom_gib)
    return max(6, min(est_layers - 1, int(est_layers * (available / max(model_gib, 0.1)))))


def _normalize_detected_lang(raw_lang: str | None, source_lang: str) -> str:
    if source_lang in _QWEN_HINT_MAP:
        return source_lang
    return primary_language(raw_lang)


class LiveAsrEngine:
    """Resident GPU ASR supporting both faster-whisper (GTX int8) and Qwen3-ASR (RTX fp16/bf16)."""

    def __init__(
        self,
        backend: str,
        *,
        device: str = "cuda",
        torch_dtype: str = "bfloat16",
        whisper_compute_type: str = "int8",
    ) -> None:
        if backend not in ASR_BACKENDS:
            raise ValueError(f"Unsupported live ASR backend: {backend!r}")
        self.backend = backend
        self.device = device
        self.torch_dtype = torch_dtype
        self.whisper_compute_type = whisper_compute_type
        self._model: Any = None
        self._torch: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        configure_env()
        register_cuda_dlls()
        import torch

        self._torch = torch
        use_cuda = self.device == "cuda" and torch.cuda.is_available()
        model_dir = Path(ASR_MODEL_SPECS[self.backend]["dir"])

        if self.backend.startswith("qwen3"):
            from qwen_asr import Qwen3ASRModel

            if not (model_dir / "config.json").is_file():
                raise FileNotFoundError(f"ASR model missing at {model_dir}. Run setup.ps1 first.")
            if not use_cuda:
                dtype = torch.float32
            elif self.torch_dtype == "bfloat16":
                dtype = torch.bfloat16
            elif self.torch_dtype == "float16":
                dtype = torch.float16
            else:
                dtype = torch.float32
            self._model = Qwen3ASRModel.from_pretrained(
                str(model_dir),
                dtype=dtype,
                device_map="cuda:0" if use_cuda else "cpu",
                max_inference_batch_size=1,
                max_new_tokens=128,
                local_files_only=True,
            )
            return

        from faster_whisper import WhisperModel

        if not (model_dir / "model.bin").is_file():
            raise FileNotFoundError(f"ASR model missing at {model_dir}. Run setup.ps1 first.")
        self._model = WhisperModel(
            str(model_dir),
            device="cuda" if use_cuda else "cpu",
            compute_type=self.whisper_compute_type if use_cuda else "int8",
            local_files_only=True,
        )

    def unload(self) -> None:
        self._model = None
        gc.collect()
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def warmup(self) -> None:
        try:
            self.transcribe(np.zeros(SAMPLE_RATE // 2, dtype=np.float32), "ja")
        except Exception:
            pass

    def transcribe(self, audio_f32: np.ndarray, source_lang: str) -> tuple[str, str, int]:
        if self._model is None:
            self.load()
        t0 = time.perf_counter()
        if self.backend.startswith("qwen3"):
            lang_hint = _QWEN_HINT_MAP.get(source_lang)
            self._model.max_new_tokens = compute_qwen_token_budget(
                len(audio_f32) / SAMPLE_RATE, min_tokens=32, max_tokens=160
            )
            results = self._model.transcribe(audio=(audio_f32, SAMPLE_RATE), language=lang_hint)
            if not results:
                return "", _normalize_detected_lang("", source_lang), int(round((time.perf_counter() - t0) * 1000))
            item = results[0]
            text = clean_qwen_artifacts(item.text or "")
            lang = _normalize_detected_lang(getattr(item, "language", None), source_lang)
            if text and (is_repetitive(text) or (lang in _QWEN_HINT_MAP and script_mismatch(text, lang))):
                text = ""
            return text, lang, int(round((time.perf_counter() - t0) * 1000))

        fw_lang = source_lang if source_lang in _QWEN_HINT_MAP else None
        segments_iter, info = self._model.transcribe(
            audio_f32,
            language=fw_lang,
            task="transcribe",
            beam_size=1,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            vad_filter=False,
        )
        text = clean_qwen_artifacts("".join(seg.text for seg in segments_iter).strip())
        lang = _normalize_detected_lang(getattr(info, "language", None), source_lang)
        if text and (is_repetitive(text) or (lang in _QWEN_HINT_MAP and script_mismatch(text, lang))):
            text = ""
        return text, lang, int(round((time.perf_counter() - t0) * 1000))


def _drain_queue(queue: asyncio.Queue[tuple[Any, ...]]) -> None:
    while not queue.empty():
        try:
            queue.get_nowait()
            queue.task_done()
        except asyncio.QueueEmpty:
            break


_ALLOWED_ORIGIN_RE = re.compile(
    r"^(chrome-extension://[a-z0-9-]+|extension://[a-z0-9-]+|https?://(127\.0\.0\.1|localhost)(:\d+)?)$",
    re.IGNORECASE,
)


def _is_allowed_origin(origin: str | None) -> bool:
    if origin is None or origin == "":
        return True
    return bool(_ALLOWED_ORIGIN_RE.match(origin.strip()))


async def _run_on_gpu(
    async_lock: asyncio.Lock,
    thread_lock: threading.Lock,
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    def _locked() -> Any:
        with thread_lock:
            return fn(*args, **kwargs)

    async with async_lock:
        fut = asyncio.get_running_loop().run_in_executor(None, _locked)
        try:
            return await asyncio.shield(fut)
        except asyncio.CancelledError:
            with suppress(BaseException):
                await fut
            raise


def create_app(
    asr_engine: AsrEngineProtocol | None = None,
    llm_client: JsonChatClient | None = None,
    server_info: ServerRuntimeInfo | None = None,
    *,
    lifespan: Any = None,
) -> FastAPI:
    app = FastAPI(title="SubLoom Live Server", version="1.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^(chrome-extension://[a-z0-9-]+|extension://[a-z0-9-]+|https?://(127\.0\.0\.1|localhost)(:\d+)?)$",
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    app.state.asr_engine = asr_engine
    app.state.llm_client = llm_client
    app.state.server_info = server_info or ServerRuntimeInfo(
        hardware_profile="rtx-high",
        asr_name="mock-asr",
        llm_name="mock-llm",
        llm_profile="hy-mt-7b",
        gpu_layers=99,
    )
    app.state.gpu_lock = asyncio.Lock()
    app.state.gpu_thread_lock = threading.Lock()
    app.state.active_sessions = 0

    @app.get("/health")
    async def health() -> dict[str, Any]:
        info: ServerRuntimeInfo = app.state.server_info
        return {
            "status": "ok" if (app.state.asr_engine and app.state.llm_client) else "starting",
            "service": "subloom",
            "hardware_profile": info.hardware_profile,
            "llama_backend": info.llama_backend,
            "asr": info.asr_name,
            "llm": info.llm_name,
            "llm_profile": info.llm_profile,
            "gpu_layers": info.gpu_layers,
            "active_sessions": app.state.active_sessions,
            "supported_source_langs": list(VALID_SOURCE_LANGS),
            "supported_target_langs": list(VALID_TARGET_LANGS),
            **query_vram_mb(),
        }

    @app.post("/api/translate-text")
    async def translate_text(req: TranslateTextRequest, request: Request) -> dict[str, Any]:
        if not _is_allowed_origin(request.headers.get("origin")):
            raise HTTPException(status_code=403, detail="Origin not allowed")
        client: JsonChatClient | None = app.state.llm_client
        if client is None:
            raise HTTPException(status_code=503, detail="LLM server not ready")
        norm_src = req.source_lang.strip().lower()
        norm_tgt = req.target_lang.strip().lower()
        if norm_src not in VALID_SOURCE_LANGS:
            raise HTTPException(status_code=400, detail=f"Unsupported source_lang: {req.source_lang}")
        if norm_tgt not in VALID_TARGET_LANGS:
            raise HTTPException(status_code=400, detail=f"Unsupported target_lang: {req.target_lang}")
        if len(req.text) > 2000:
            raise HTTPException(status_code=400, detail="Input text exceeds 2000 character limit for live endpoint")
        translator = LiveTranslator(
            client, source_lang=norm_src, target_lang=norm_tgt, pronouns=req.pronouns
        )
        try:
            return await _run_on_gpu(
                app.state.gpu_lock,
                app.state.gpu_thread_lock,
                translator.translate,
                req.text,
                lang=req.lang,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Translation failed: {exc}") from exc

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        if not _is_allowed_origin(websocket.headers.get("origin")):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        engine: AsrEngineProtocol | None = app.state.asr_engine
        client: JsonChatClient | None = app.state.llm_client
        if engine is None or client is None:
            await websocket.send_json({"type": "error", "message": "Server models are not loaded."})
            await websocket.close(code=1013)
            return

        app.state.active_sessions += 1
        worker_task: asyncio.Task[None] | None = None
        try:
            segmenter = StreamingSpeechSegmenter(threshold=0.35)
            translator = LiveTranslator(client, source_lang="auto", target_lang="en", pronouns="")
            work_queue: asyncio.Queue[tuple[Any, ...]] = asyncio.Queue(maxsize=4)
            work_ready = asyncio.Event()
            pending_draft: tuple[np.ndarray, int, str] | None = None
            draft_buf = HypothesisBuffer()
            drafts_enabled = True
            session_gen = 0
            next_cue_id = 1
            backlog_notice = False

            info: ServerRuntimeInfo = app.state.server_info
            await websocket.send_json(
                {
                    "type": "ready",
                    "hardware_profile": info.hardware_profile,
                    "asr": info.asr_name,
                    "llm": info.llm_name,
                    "llm_profile": info.llm_profile,
                    "source_lang": translator.source_lang,
                    "target_lang": translator.target_lang,
                    "supported_source_langs": list(VALID_SOURCE_LANGS),
                    "supported_target_langs": list(VALID_TARGET_LANGS),
                    "drafts": drafts_enabled,
                }
            )

            async def _send_safe(payload: dict[str, Any]) -> None:
                with suppress(Exception):
                    await websocket.send_json(payload)

            def _enqueue(kind: str, payload: Any) -> None:
                nonlocal backlog_notice, pending_draft
                if kind in ("segment", "cc"):
                    pending_draft = None
                if kind == "cc":
                    draft_buf.reset()
                if work_queue.full():
                    with suppress(asyncio.QueueEmpty):
                        work_queue.get_nowait()
                        work_queue.task_done()
                        backlog_notice = True
                with suppress(asyncio.QueueFull):
                    work_queue.put_nowait(
                        (kind, payload, session_gen, translator.source_lang, translator.target_lang, translator.pronouns)
                    )
                work_ready.set()

            async def _worker() -> None:
                nonlocal next_cue_id, backlog_notice, pending_draft
                while True:
                    await work_ready.wait()
                    work_ready.clear()
                    while not work_queue.empty() or pending_draft is not None:
                        if not work_queue.empty():
                            kind, payload, item_gen, snap_src, snap_tgt, snap_pron = work_queue.get_nowait()
                            try:
                                if item_gen != session_gen:
                                    continue
                                if backlog_notice:
                                    backlog_notice = False
                                    await _send_safe({"type": "status", "state": "dropped_backlog"})

                                if kind == "segment":
                                    seg: SpeechSegment = payload
                                    draft_buf.reset()
                                    await _send_safe({"type": "status", "state": "processing"})
                                    raw_text, det_lang, asr_ms = await _run_on_gpu(
                                        app.state.gpu_lock,
                                        app.state.gpu_thread_lock,
                                        engine.transcribe,
                                        seg.audio,
                                        snap_src,
                                    )
                                    if item_gen != session_gen:
                                        continue
                                    cleaned = translator.clean_source(raw_text, det_lang)
                                    if not cleaned:
                                        await _send_safe({"type": "status", "state": "listening"})
                                        continue
                                    tr = await _run_on_gpu(
                                        app.state.gpu_lock,
                                        app.state.gpu_thread_lock,
                                        translator.translate,
                                        cleaned,
                                        lang=det_lang,
                                        source_lang_override=snap_src,
                                        target_lang_override=snap_tgt,
                                        pronouns_override=snap_pron,
                                    )
                                    if item_gen != session_gen or not tr.get("text"):
                                        await _send_safe({"type": "status", "state": "listening"})
                                        continue
                                    cue_id = next_cue_id
                                    next_cue_id += 1
                                    await _send_safe(
                                        {
                                            "type": "subtitle",
                                            "id": cue_id,
                                            "src": tr["src"],
                                            "text": tr["text"],
                                            "lang": tr["lang"],
                                            "target_lang": tr["target_lang"],
                                            "asr_ms": asr_ms,
                                            "llm_ms": tr["llm_ms"],
                                            "total_ms": asr_ms + int(tr.get("llm_ms", 0)),
                                            "audio_sec": seg.duration_sec,
                                            "forced_split": seg.forced_split,
                                        }
                                    )
                                    await _send_safe({"type": "status", "state": "listening"})
                                elif kind == "cc":
                                    draft_buf.reset()
                                    text = str(payload.get("text", "")).strip()
                                    if not text:
                                        continue
                                    tr = await _run_on_gpu(
                                        app.state.gpu_lock,
                                        app.state.gpu_thread_lock,
                                        translator.translate,
                                        text,
                                        lang=payload.get("lang"),
                                        source_lang_override=snap_src,
                                        target_lang_override=snap_tgt,
                                        pronouns_override=snap_pron,
                                    )
                                    if item_gen != session_gen or not tr.get("text"):
                                        continue
                                    cue_id = next_cue_id
                                    next_cue_id += 1
                                    await _send_safe(
                                        {
                                            "type": "subtitle",
                                            "id": cue_id,
                                            "src": tr["src"],
                                            "text": tr["text"],
                                            "lang": tr["lang"],
                                            "target_lang": tr["target_lang"],
                                            "asr_ms": 0,
                                            "llm_ms": tr["llm_ms"],
                                            "total_ms": tr["llm_ms"],
                                            "audio_sec": 0.0,
                                            "forced_split": False,
                                        }
                                    )
                            except asyncio.CancelledError:
                                raise
                            except Exception as exc:
                                await _send_safe({"type": "error", "message": str(exc)})
                            finally:
                                work_queue.task_done()
                        elif pending_draft is not None:
                            snap_audio, d_gen, d_src = pending_draft
                            pending_draft = None
                            if d_gen != session_gen or not work_queue.empty():
                                continue
                            try:
                                raw_text, det_lang, asr_ms = await _run_on_gpu(
                                    app.state.gpu_lock,
                                    app.state.gpu_thread_lock,
                                    engine.transcribe,
                                    snap_audio,
                                    d_src,
                                )
                                if d_gen != session_gen or not work_queue.empty():
                                    continue
                                cleaned = translator.clean_source(raw_text, det_lang)
                                if not cleaned:
                                    continue
                                committed, draft = draft_buf.update(cleaned, lang=det_lang)
                                await _send_safe(
                                    {
                                        "type": "subtitle_draft",
                                        "committed": committed,
                                        "draft": draft,
                                        "lang": det_lang,
                                        "asr_ms": asr_ms,
                                    }
                                )
                            except asyncio.CancelledError:
                                raise
                            except Exception:
                                pass

            worker_task = asyncio.create_task(_worker())
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                raw_bytes = msg.get("bytes")
                if raw_bytes is not None:
                    usable_len = len(raw_bytes) - (len(raw_bytes) % 2)
                    if usable_len <= 0:
                        continue
                    pcm = np.frombuffer(raw_bytes[:usable_len], dtype="<i2").astype(np.float32) / 32768.0
                    for seg in segmenter.push(pcm):
                        _enqueue("segment", seg)
                    if drafts_enabled and work_queue.empty():
                        snap = segmenter.peek_active()
                        if snap is not None:
                            pending_draft = (snap, session_gen, translator.source_lang)
                            work_ready.set()
                    continue

                raw_text = msg.get("text")
                if not raw_text:
                    continue
                try:
                    ctrl = json.loads(raw_text)
                except json.JSONDecodeError:
                    await _send_safe({"type": "error", "message": "Invalid JSON control frame"})
                    continue
                if not isinstance(ctrl, dict):
                    await _send_safe({"type": "error", "message": "Control frame must be a JSON object"})
                    continue

                ctype = str(ctrl.get("type", "")).lower()
                if ctype == "config":
                    src_val = ctrl.get("source_lang")
                    tgt_val = ctrl.get("target_lang")
                    pron_val = ctrl.get("pronouns")
                    if src_val is not None:
                        if not isinstance(src_val, str) or src_val.strip().lower() not in VALID_SOURCE_LANGS:
                            await _send_safe({"type": "error", "message": f"Unsupported source_lang: {src_val}"})
                            continue
                        src_val = src_val.strip().lower()
                    if tgt_val is not None:
                        if not isinstance(tgt_val, str) or tgt_val.strip().lower() not in VALID_TARGET_LANGS:
                            await _send_safe({"type": "error", "message": f"Unsupported target_lang: {tgt_val}"})
                            continue
                        tgt_val = tgt_val.strip().lower()
                    if pron_val is not None and not isinstance(pron_val, str):
                        await _send_safe({"type": "error", "message": "pronouns must be a string"})
                        continue
                    new_threshold: float | None = None
                    if "vad_threshold" in ctrl and ctrl["vad_threshold"] is not None:
                        try:
                            new_threshold = float(ctrl["vad_threshold"])
                        except (TypeError, ValueError):
                            await _send_safe({"type": "error", "message": "Invalid vad_threshold"})
                            continue
                        if not np.isfinite(new_threshold):
                            await _send_safe({"type": "error", "message": "Invalid vad_threshold"})
                            continue
                    translator.configure(source_lang=src_val, target_lang=tgt_val, pronouns=pron_val)
                    if new_threshold is not None:
                        segmenter.set_threshold(new_threshold)
                    if "drafts" in ctrl and ctrl["drafts"] is not None:
                        drafts_enabled = bool(ctrl["drafts"])
                        if not drafts_enabled:
                            pending_draft = None
                            draft_buf.reset()
                    await _send_safe(
                        {
                            "type": "status",
                            "state": "configured",
                            "source_lang": translator.source_lang,
                            "target_lang": translator.target_lang,
                            "vad_threshold": segmenter.threshold,
                            "drafts": drafts_enabled,
                        }
                    )
                elif ctype == "reset":
                    session_gen += 1
                    pending_draft = None
                    draft_buf.reset()
                    _drain_queue(work_queue)
                    segmenter.reset()
                    translator.reset_context()
                    await _send_safe({"type": "status", "state": "reset_ok"})
                elif ctype == "flush":
                    for seg in segmenter.flush():
                        _enqueue("segment", seg)
                    await _send_safe({"type": "status", "state": "flushed"})
                elif ctype == "cc":
                    cc_text = ctrl.get("text", "")
                    cc_lang = ctrl.get("lang")
                    if not isinstance(cc_text, str) or (cc_lang is not None and not isinstance(cc_lang, str)):
                        await _send_safe({"type": "error", "message": "Invalid cc payload"})
                        continue
                    _enqueue("cc", {"text": cc_text, "lang": cc_lang})
                elif ctype == "ping":
                    await _send_safe({"type": "status", "state": "pong"})
                else:
                    await _send_safe({"type": "error", "message": f"Unknown control type: {ctype}"})
        except WebSocketDisconnect:
            pass
        finally:
            if worker_task is not None:
                worker_task.cancel()
                with suppress(asyncio.CancelledError):
                    await worker_task
            app.state.active_sessions = max(0, app.state.active_sessions - 1)

    return app


def build_runtime_app(
    *,
    profile_name: str = "auto",
    asr_override: str | None = None,
    llm_override: str | None = None,
    ctx_size: int | None = None,
    gpu_layers_override: int | None = None,
) -> FastAPI:
    gpu = detect_gpu_info()
    profile = get_active_profile(profile_name)
    flags = resolve_runtime_flags(profile, gpu)
    asr_backend = asr_override or profile.live_asr
    llm_id = llm_override or profile.live_llm_id
    eff_ctx = ctx_size or profile.live_ctx_size
    eff_llama_backend = str(flags.get("llama_backend", profile.llama_backend))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_env()
        register_cuda_dlls()

        engine = LiveAsrEngine(
            asr_backend,
            device=str(flags["device"]),
            torch_dtype=str(flags["torch_dtype"]),
            whisper_compute_type=str(flags["whisper_compute_type"]),
        )
        try:
            print(f"[live-server] Profile={profile.id} | Loading ASR '{asr_backend}'...", flush=True)
            await asyncio.to_thread(engine.load)
            await asyncio.to_thread(engine.warmup)

            model_path = resolve_llm_path(llm_id).resolve(strict=True)
            free_gib = get_free_vram_gib() if gpu.available else 0.0
            if gpu_layers_override is not None and gpu_layers_override >= 0:
                gpu_layers = int(gpu_layers_override)
            else:
                gpu_layers = compute_safe_gpu_layers(model_path, free_gib, gpu_available=gpu.available)
            print(
                f"[live-server] Free VRAM: {free_gib:.2f} GiB -> llama-server "
                f"({model_path.name}, backend={eff_llama_backend}, layers={gpu_layers}, flash_attn={flags['flash_attn']}, ctx={eff_ctx})",
                flush=True,
            )

            with llama_server(
                CACHE_DIR / "live",
                model_path=model_path,
                gpu_layers=gpu_layers,
                ctx_size=eff_ctx,
                flash_attn=bool(flags["flash_attn"]),
                log_name="live_llama.log",
            ) as client:
                app.state.asr_engine = engine
                app.state.llm_client = client
                app.state.server_info = ServerRuntimeInfo(
                    hardware_profile=profile.id,
                    asr_name=asr_backend,
                    llm_name=model_path.name,
                    llm_profile=llm_id,
                    gpu_layers=gpu_layers,
                    llama_backend=eff_llama_backend,
                )
                vram = query_vram_mb()
                print(
                    f"[live-server] Ready! VRAM: {vram.get('vram_used_mb')} / {vram.get('vram_total_mb')} MiB",
                    flush=True,
                )
                try:
                    yield
                finally:
                    app.state.asr_engine = None
                    app.state.llm_client = None
        finally:
            def _locked_unload() -> None:
                with app.state.gpu_thread_lock:
                    engine.unload()

            await asyncio.to_thread(_locked_unload)
            print("[live-server] Shutdown complete.", flush=True)

    return create_app(
        server_info=ServerRuntimeInfo(
            hardware_profile=profile.id,
            asr_name=asr_backend,
            llm_name="loading",
            llm_profile=llm_id,
            gpu_layers=0 if not gpu.available else (gpu_layers_override if gpu_layers_override is not None else 99),
            llama_backend=eff_llama_backend,
        ),
        lifespan=lifespan,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="SubLoom local live subtitle server (GTX & RTX).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--profile", default="auto", help="auto | gtx-low | gtx-8gb | rtx-mid | rtx-high")
    parser.add_argument("--asr", choices=ASR_BACKENDS, default=None)
    parser.add_argument("--llm", default=None)
    parser.add_argument("--ctx-size", type=int, default=None)
    parser.add_argument("--gpu-layers", type=int, default=None, help="Manual GPU layer offload override (0=CPU, 99=full GPU)")
    args = parser.parse_args()

    if args.host not in ("127.0.0.1", "localhost"):
        raise ValueError("Live server must bind strictly to loopback (127.0.0.1 or localhost).")

    import uvicorn

    app = build_runtime_app(
        profile_name=args.profile,
        asr_override=args.asr,
        llm_override=args.llm,
        ctx_size=args.ctx_size,
        gpu_layers_override=args.gpu_layers,
    )
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning"))
    if hasattr(signal, "SIGBREAK"):
        def _handle_sigbreak(_s: int, _f: Any) -> None:
            server.should_exit = True
        signal.signal(signal.SIGBREAK, _handle_sigbreak)

    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
