"""Local loopback FastAPI + WebSocket server for real-time JA/KO/ZH/EN -> 11 global languages subtitles (GTX & RTX)."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
import gc
from http.client import HTTPException as HttpClientError
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
from typing import Any, Callable, Protocol
from urllib.parse import unquote
import uuid

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
import numpy as np
from pydantic import BaseModel

from Engine import __version__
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
    LLAMA_SERVER,
    ROOT,
    configure_env,
    detect_installed_llama_backends,
    get_active_profile,
    load_local_config,
    register_cuda_dlls,
    resolve_llm_path,
    resolve_profile_flags,
)
from Engine.hardware import HARDWARE_PROFILES, detect_gpu_info
from Engine.live_draft import HypothesisBuffer
from Engine.live_translator import LiveTranslator, VALID_SOURCE_LANGS, VALID_TARGET_LANGS, VALID_TRANSLATOR_BACKENDS
from Engine.live_vad import SAMPLE_RATE, SpeechSegment, StreamingSpeechSegmenter
from Engine.llm import GoogleFreeTranslator, OpenAICompatibleChat, llama_server
from Engine.offline_jobs import (
    ALLOWED_OFFLINE_EXTENSIONS,
    OfflineJobManager,
    SUBTITLE_EXTENSIONS,
    sanitize_upload_filename,
)
from Engine.translate import JsonChatClient

_QWEN_HINT_MAP = {"ja": "Japanese", "ko": "Korean", "zh": "Chinese", "en": "English"}
_LOCAL_TRANSLATOR_ERROR = {
    "code": "local_translator_unavailable",
    "message": "Local translation is unavailable. Check the local model and llama-server installation, or explicitly select an online backend.",
}
_VRAM_TTL_SEC = 4.0
_FLUSH_TIMEOUT_SEC = 5.0
WEB_DIR = Path(__file__).resolve().parent / "web"
_UI_ASSETS: dict[str, tuple[Path, str]] = {
    "app.css": (WEB_DIR / "app.css", "text/css; charset=utf-8"),
    "app.js": (WEB_DIR / "app.js", "application/javascript; charset=utf-8"),
    "logo.png": (ROOT / "docs" / "logo.png", "image/png"),
}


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
    gpu_name: str = ""
    translator_backend: str = "local"
    available_translators: list[str] = field(default_factory=list)
    online_translation: bool = False


class TranslateTextRequest(BaseModel):
    text: str
    source_lang: str = "auto"
    target_lang: str = "en"
    pronouns: str = ""
    lang: str | None = None
    translator_backend: str | None = None
    online_translation: bool | None = None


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
        self.transcribe(np.zeros(SAMPLE_RATE // 2, dtype=np.float32), "ja")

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
    job_manager: OfflineJobManager | None = None,
    default_translator: str = "local",
    google_client: GoogleFreeTranslator | None = None,
) -> FastAPI:
    if default_translator == "external":
        default_translator = "openai"
    if default_translator not in VALID_TRANSLATOR_BACKENDS:
        raise ValueError(f"Unsupported default translator: {default_translator}")
    app = FastAPI(title="SubLoom Live Server", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^(chrome-extension://[a-z0-9-]+|extension://[a-z0-9-]+|https?://(127\.0\.0\.1|localhost)(:\d+)?)$",
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    app.state.asr_engine = asr_engine
    app.state.asr_status = "ready" if asr_engine is not None else "starting"
    app.state.llm_client = llm_client
    app.state.llm_health_check = getattr(llm_client, "request", None) if default_translator == "local" else None
    app.state.local_healthy = True
    info = server_info or ServerRuntimeInfo(
        hardware_profile="rtx-high",
        asr_name="mock-asr",
        llm_name="mock-llm",
        llm_profile="hy-mt-7b",
        gpu_layers=99,
    )
    available = [default_translator, "google"] if llm_client is not None and default_translator != "google" else ["google"]
    app.state.server_info = replace(
        info,
        translator_backend=default_translator,
        available_translators=available,
        online_translation=default_translator == "google" or (
            default_translator == "openai" and bool(getattr(llm_client, "online", info.online_translation))
        ),
    )
    app.state.gpu_lock = asyncio.Lock()
    app.state.gpu_thread_lock = threading.Lock()
    app.state.llm_lock = asyncio.Lock()
    app.state.llm_thread_lock = threading.Lock()
    app.state.started_at = time.time()
    app.state.sessions: dict[str, dict[str, Any]] = {}
    app.state.active_sessions = 0
    app.state.job_manager = job_manager or OfflineJobManager()
    google = google_client if google_client is not None else GoogleFreeTranslator()

    vram: dict[str, int | None] = dict.fromkeys(("vram_used_mb", "vram_total_mb", "vram_free_mb"))
    vram_updated = float("-inf")
    vram_refresh: asyncio.Task[None] | None = None

    async def _refresh_vram() -> None:
        nonlocal vram_updated
        vram.update(await asyncio.to_thread(query_vram_mb))
        vram_updated = time.monotonic()

    async def _refresh_local_health() -> None:
        check = app.state.llm_health_check
        if check is None:
            return
        try:
            response = await asyncio.to_thread(check, "/health", timeout=1)
            app.state.local_healthy = response.get("status") == "ok"
        except (OSError, ValueError, RuntimeError, AttributeError, HttpClientError):
            app.state.local_healthy = False

    def _available_translators() -> list[str]:
        return [
            backend for backend in app.state.server_info.available_translators
            if backend != "local" or app.state.local_healthy
        ]

    def _resolve_translator(requested: Any) -> str:
        if requested is None:
            requested = "auto"
        if not isinstance(requested, str):
            raise HTTPException(status_code=400, detail="translator_backend must be a string.")
        backend = requested.strip().lower()
        if backend == "auto":
            backend = default_translator
        if backend == "external":
            backend = "openai"
        if backend not in VALID_TRANSLATOR_BACKENDS:
            raise HTTPException(status_code=400, detail=f"Unsupported translator_backend: {requested}")
        if backend not in _available_translators():
            if backend == default_translator == "local":
                raise HTTPException(status_code=503, detail=_LOCAL_TRANSLATOR_ERROR)
            raise HTTPException(status_code=503, detail=f"Translator '{backend}' is unavailable. Choose an available translator or restart the server with that backend.")
        return backend

    async def _build_health_payload() -> dict[str, Any]:
        nonlocal vram_refresh
        if time.monotonic() - vram_updated >= _VRAM_TTL_SEC and (vram_refresh is None or vram_refresh.done()):
            vram_refresh = asyncio.create_task(_refresh_vram())
        await _refresh_local_health()
        info: ServerRuntimeInfo = app.state.server_info
        available = _available_translators()
        translator_ready = default_translator in available
        asr_status = app.state.asr_status
        status = "starting" if asr_status == "starting" else (
            "ok" if asr_status == "ready" and translator_ready else "degraded"
        )
        effective = default_translator if translator_ready else (
            "local_unavailable" if default_translator == "local" else "unavailable"
        )
        return {
            "status": status,
            "service": "subloom",
            "gpu_name": info.gpu_name or ("CPU / Unknown GPU" if info.llama_backend == "cpu" else ""),
            "hardware_profile": info.hardware_profile,
            "llama_backend": info.llama_backend,
            "asr": info.asr_name,
            "asr_status": asr_status,
            "asr_ready": asr_status == "ready",
            "llm": info.llm_name,
            "llm_profile": info.llm_profile,
            "gpu_layers": info.gpu_layers,
            "translator_backend": info.translator_backend,
            "effective_translator": effective,
            "available_translators": available,
            "online_translation": translator_ready and info.online_translation,
            **({"translation_error": _LOCAL_TRANSLATOR_ERROR} if effective == "local_unavailable" else {}),
            "active_sessions": app.state.active_sessions,
            "offline_jobs_active": app.state.job_manager.active_count(),
            "uptime_sec": int(max(0.0, time.time() - app.state.started_at)),
            "supported_source_langs": list(VALID_SOURCE_LANGS),
            "supported_target_langs": list(VALID_TARGET_LANGS),
            **vram,
        }

    @app.get("/", include_in_schema=False)
    async def web_index() -> FileResponse:
        index_path = WEB_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Web UI assets not found")
        return FileResponse(index_path, media_type="text/html; charset=utf-8")

    @app.get("/ui/{asset_name}", include_in_schema=False)
    async def web_asset(asset_name: str) -> FileResponse:
        entry = _UI_ASSETS.get(asset_name)
        if entry is None:
            raise HTTPException(status_code=404, detail="Asset not found")
        path, media_type = entry
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Asset missing on disk")
        return FileResponse(path, media_type=media_type)

    @app.get("/health")
    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return await _build_health_payload()

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        health_data = await _build_health_payload()
        sessions_list = sorted(app.state.sessions.values(), key=lambda s: s["connected_at"], reverse=True)
        return {
            **health_data,
            "sessions": sessions_list,
            "jobs": app.state.job_manager.list_jobs(),
            "supported_extensions": list(ALLOWED_OFFLINE_EXTENSIONS),
            "subtitle_extensions": list(SUBTITLE_EXTENSIONS),
        }

    @app.post("/api/offline/jobs")
    async def create_offline_job(
        request: Request,
        source_lang: str = "auto",
        target_lang: str = "en",
        fast: bool = False,
        bilingual: bool = False,
        mux: bool = False,
        pronouns: str = "",
    ) -> JSONResponse:
        if not _is_allowed_origin(request.headers.get("origin")):
            raise HTTPException(status_code=403, detail="Origin not allowed")
        info: ServerRuntimeInfo = app.state.server_info
        # The default offline job manager launches the bundled llama-server.
        if (
            info.hardware_profile == "lite"
            or (app.state.llm_client is None and not LLAMA_SERVER.is_file())
        ):
            raise HTTPException(status_code=503, detail="Offline file translation requires a full installation with local models.")

        norm_src = source_lang.strip().lower()
        norm_tgt = target_lang.strip().lower()
        if norm_src not in VALID_SOURCE_LANGS:
            raise HTTPException(status_code=400, detail=f"Unsupported source_lang: {source_lang}")
        if norm_tgt not in VALID_TARGET_LANGS:
            raise HTTPException(status_code=400, detail=f"Unsupported target_lang: {target_lang}")

        raw_name = unquote(request.headers.get("x-filename", "")).strip()
        try:
            safe_name = sanitize_upload_filename(raw_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        ext = Path(safe_name).suffix.lower()
        if mux and ext in SUBTITLE_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Cannot mux soft-sub MKV when input is a subtitle file")

        manager: OfflineJobManager = app.state.job_manager
        job_id, dest_path = manager.allocate_upload_path(safe_name)
        total_bytes = 0
        try:
            with dest_path.open("wb") as fh:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    fh.write(chunk)
                    total_bytes += len(chunk)
        except Exception as exc:
            with suppress(OSError):
                dest_path.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=f"Failed to receive upload: {exc}") from exc

        if total_bytes <= 0:
            with suppress(OSError):
                dest_path.unlink(missing_ok=True)
                dest_path.parent.rmdir()
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        active_profile = info.hardware_profile if info.hardware_profile in HARDWARE_PROFILES else "auto"
        job = manager.submit_job(
            job_id=job_id,
            filename=safe_name,
            input_path=dest_path,
            source_lang=norm_src,
            target_lang=norm_tgt,
            profile=active_profile,
            fast=fast,
            bilingual=bilingual,
            mux=mux,
            pronouns=pronouns[:200],
            size_bytes=total_bytes,
        )
        return JSONResponse(job.to_dict(), status_code=202)

    @app.get("/api/offline/jobs")
    async def list_offline_jobs() -> dict[str, Any]:
        return {"jobs": app.state.job_manager.list_jobs()}

    @app.get("/api/offline/jobs/{job_id}")
    async def get_offline_job(job_id: str) -> dict[str, Any]:
        job = app.state.job_manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job.to_dict()

    @app.post("/api/offline/jobs/{job_id}/cancel")
    async def cancel_offline_job(job_id: str, request: Request) -> dict[str, Any]:
        if not _is_allowed_origin(request.headers.get("origin")):
            raise HTTPException(status_code=403, detail="Origin not allowed")
        job = app.state.job_manager.cancel_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job.to_dict()

    @app.get("/api/offline/jobs/{job_id}/download/{kind}")
    async def download_offline_artifact(job_id: str, kind: str) -> FileResponse:
        resolved = app.state.job_manager.resolve_download(job_id, kind)
        if resolved is None:
            raise HTTPException(status_code=404, detail="Output file not available")
        file_path, download_name = resolved
        return FileResponse(file_path, filename=download_name, media_type="application/octet-stream")

    @app.post("/api/translate-text")
    async def translate_text(req: TranslateTextRequest, request: Request) -> dict[str, Any]:
        if not _is_allowed_origin(request.headers.get("origin")):
            raise HTTPException(status_code=403, detail="Origin not allowed")
        preferred = (req.translator_backend or "auto").strip().lower()
        if preferred == "local" or (preferred == "auto" and default_translator == "local"):
            await _refresh_local_health()
        backend = _resolve_translator(req.translator_backend)
        online = backend == "google" or (backend == "openai" and app.state.server_info.online_translation)
        if req.online_translation is not None and req.online_translation != online:
            raise HTTPException(status_code=409, detail={
                "code": "translation_route_changed",
                "message": "Translation privacy settings changed. Check the current route and try again.",
            })
        norm_src = req.source_lang.strip().lower()
        norm_tgt = req.target_lang.strip().lower()
        if norm_src not in VALID_SOURCE_LANGS:
            raise HTTPException(status_code=400, detail=f"Unsupported source_lang: {req.source_lang}")
        if norm_tgt not in VALID_TARGET_LANGS:
            raise HTTPException(status_code=400, detail=f"Unsupported target_lang: {req.target_lang}")
        if len(req.text) > 2000:
            raise HTTPException(status_code=400, detail="Input text exceeds 2000 character limit for live endpoint")
        translator = LiveTranslator(
            app.state.llm_client, google_client=google, translator_backend=backend,
            source_lang=norm_src, target_lang=norm_tgt, pronouns=req.pronouns,
        )
        try:
            return await _run_on_gpu(
                app.state.llm_lock,
                app.state.llm_thread_lock,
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
        await _refresh_local_health()
        engine: AsrEngineProtocol | None = app.state.asr_engine
        client: JsonChatClient | None = app.state.llm_client
        info: ServerRuntimeInfo = app.state.server_info
        if engine is None or app.state.asr_status != "ready":
            await websocket.send_json({"type": "error", "message": "Server models are not loaded."})
            await websocket.close(code=1013)
            return

        session_id = uuid.uuid4().hex[:8]
        session_meta: dict[str, Any] = {
            "id": session_id,
            "connected_at": round(time.time(), 3),
            "source_lang": "auto",
            "target_lang": "en",
            "translator_backend": default_translator,
            "state": "listening",
            "cues": 0,
            "last_ms": None,
        }
        app.state.sessions[session_id] = session_meta
        app.state.active_sessions = len(app.state.sessions)
        worker_task: asyncio.Task[None] | None = None
        try:
            segmenter = StreamingSpeechSegmenter(threshold=0.35)
            translator = LiveTranslator(client, google_client=google, translator_backend=default_translator)
            work_queue: asyncio.Queue[tuple[Any, ...]] = asyncio.Queue(maxsize=4)
            work_ready = asyncio.Event()
            pending_draft: tuple[np.ndarray, int, str] | None = None
            draft_buf = HypothesisBuffer()
            drafts_enabled = True
            # An unavailable default must never handle media before explicit configuration.
            backend_rejected = default_translator not in _available_translators()
            session_gen = 0
            next_cue_id = 1
            backlog_notice = False

            await websocket.send_json(
                {
                    "type": "ready",
                    "hardware_profile": info.hardware_profile,
                    "asr": info.asr_name,
                    "llm": info.llm_name,
                    "llm_profile": info.llm_profile,
                    "source_lang": translator.source_lang,
                    "target_lang": translator.target_lang,
                    "translator_backend": translator.translator_backend,
                    "available_translators": _available_translators(),
                    "supported_source_langs": list(VALID_SOURCE_LANGS),
                    "supported_target_langs": list(VALID_TARGET_LANGS),
                    "drafts": drafts_enabled,
                }
            )

            async def _send_safe(payload: dict[str, Any]) -> None:
                with suppress(Exception):
                    await websocket.send_json(payload)

            def _reset_session_barrier() -> None:
                nonlocal session_gen, pending_draft, backlog_notice
                translator.reset_context()
                session_gen += 1
                _drain_queue(work_queue)
                segmenter.reset()
                pending_draft = None
                draft_buf.reset()
                backlog_notice = False
                session_meta["state"] = "listening"

            def _work_item(kind: str, payload: Any) -> tuple[Any, ...]:
                return (
                    kind, payload, session_gen, translator.source_lang, translator.target_lang,
                    translator.pronouns, translator.translator_backend, translator.generation,
                )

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
                    work_queue.put_nowait(_work_item(kind, payload))
                work_ready.set()

            async def _flush_queue() -> None:
                for seg in segmenter.flush():
                    await work_queue.put(_work_item("segment", seg))
                    work_ready.set()
                await work_queue.join()

            def _translate_current(item_gen: int, text: str, **kwargs: Any) -> dict[str, Any] | None:
                # The item may have been invalidated while waiting for the translation lock.
                if item_gen != session_gen:
                    return None
                return translator.translate(text, **kwargs)

            async def _worker() -> None:
                nonlocal next_cue_id, backlog_notice, pending_draft
                while True:
                    await work_ready.wait()
                    work_ready.clear()
                    while not work_queue.empty() or pending_draft is not None:
                        if not work_queue.empty():
                            kind, payload, item_gen, snap_src, snap_tgt, snap_pron, snap_backend, snap_gen = (
                                work_queue.get_nowait()
                            )
                            try:
                                if item_gen != session_gen:
                                    continue
                                if backlog_notice:
                                    backlog_notice = False
                                    await _send_safe({"type": "status", "state": "dropped_backlog"})
                                    if item_gen != session_gen:
                                        continue

                                if kind == "segment":
                                    seg: SpeechSegment = payload
                                    draft_buf.reset()
                                    tr = None
                                    session_meta["state"] = "processing"
                                    try:
                                        await _send_safe({"type": "status", "state": "processing"})
                                        raw_text, det_lang, asr_ms = await _run_on_gpu(
                                            app.state.gpu_lock,
                                            app.state.gpu_thread_lock,
                                            engine.transcribe,
                                            seg.audio,
                                            snap_src,
                                        )
                                        if item_gen == session_gen:
                                            cleaned = translator.clean_source(raw_text, det_lang)
                                            if cleaned:
                                                tr = await _run_on_gpu(
                                                    app.state.llm_lock,
                                                    app.state.llm_thread_lock,
                                                    _translate_current,
                                                    item_gen,
                                                    cleaned,
                                                    lang=det_lang,
                                                    speaker=seg.speaker_id,
                                                    source_lang_override=snap_src,
                                                    target_lang_override=snap_tgt,
                                                    pronouns_override=snap_pron,
                                                    expected_backend=snap_backend,
                                                    expected_generation=snap_gen,
                                                )
                                    finally:
                                        session_meta["state"] = "listening"
                                    if item_gen != session_gen:
                                        continue
                                    if not tr or not tr.get("text"):
                                        await _send_safe({"type": "status", "state": "listening"})
                                        continue
                                    cue_id = next_cue_id
                                    next_cue_id += 1
                                    total_ms = asr_ms + int(tr.get("llm_ms", 0))
                                    session_meta["cues"] += 1
                                    session_meta["last_ms"] = total_ms
                                    await _send_safe(
                                        {
                                            "type": "subtitle",
                                            "id": cue_id,
                                            "src": tr["src"],
                                            "text": tr["text"],
                                            "lang": tr["lang"],
                                            "target_lang": tr["target_lang"],
                                            "speaker": seg.speaker_id,
                                            "speaker_changed": seg.speaker_changed,
                                            "split_reason": seg.split_reason,
                                            "asr_ms": asr_ms,
                                            "llm_ms": tr["llm_ms"],
                                            "total_ms": total_ms,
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
                                        app.state.llm_lock,
                                        app.state.llm_thread_lock,
                                        _translate_current,
                                        item_gen,
                                        text,
                                        lang=payload.get("lang"),
                                        source_lang_override=snap_src,
                                        target_lang_override=snap_tgt,
                                        pronouns_override=snap_pron,
                                        expected_backend=snap_backend,
                                        expected_generation=snap_gen,
                                    )
                                    if item_gen != session_gen or not tr or not tr.get("text"):
                                        continue
                                    cue_id = next_cue_id
                                    next_cue_id += 1
                                    session_meta["cues"] += 1
                                    session_meta["last_ms"] = tr["llm_ms"]
                                    session_meta["state"] = "listening"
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
                                if item_gen == session_gen:
                                    await _send_safe({"type": "error", "message": str(exc)})
                                    await _send_safe({"type": "status", "state": "listening"})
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
                    if backend_rejected:
                        continue
                    usable_len = len(raw_bytes) - (len(raw_bytes) % 2)
                    if usable_len <= 0:
                        continue
                    pcm = np.frombuffer(raw_bytes[:usable_len], dtype="<i2").astype(np.float32) / 32768.0
                    for seg in segmenter.push(pcm):
                        _enqueue("segment", seg)
                    if drafts_enabled and work_queue.empty():
                        snap = segmenter.peek_active()
                        if snap is not None and snap.size <= int(3.5 * SAMPLE_RATE):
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
                if backend_rejected and ctype in ("cc", "flush"):
                    continue
                if ctype == "config":
                    src_val = ctrl.get("source_lang")
                    tgt_val = ctrl.get("target_lang")
                    pron_val = ctrl.get("pronouns")
                    req_backend = ctrl.get("translator_backend")
                    backend = None
                    if req_backend is not None or (backend_rejected and default_translator not in _available_translators()):
                        try:
                            backend = _resolve_translator(req_backend)
                        except HTTPException as exc:
                            backend_rejected = True
                            _reset_session_barrier()
                            if isinstance(exc.detail, dict):
                                await _send_safe({"type": "error", **exc.detail})
                                continue
                            available = ", ".join(_available_translators())
                            await _send_safe({
                                "type": "error",
                                "code": "translator_unavailable",
                                "message": f"Translator '{req_backend}' is not available on this server (available: {available}).",
                            })
                            continue
                    backend_changed = backend is not None and backend != translator.translator_backend
                    if backend_changed:
                        _reset_session_barrier()
                        backend_rejected = True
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
                    previous_languages = (translator.source_lang, translator.target_lang)
                    translator.configure(source_lang=src_val, target_lang=tgt_val, pronouns=pron_val,
                                         translator_backend=backend)
                    if backend is not None:
                        backend_rejected = False
                    if not backend_changed and (translator.source_lang, translator.target_lang) != previous_languages:
                        _reset_session_barrier()
                    session_meta["source_lang"] = translator.source_lang
                    session_meta["target_lang"] = translator.target_lang
                    session_meta["translator_backend"] = translator.translator_backend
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
                            "translator_backend": translator.translator_backend,
                            "vad_threshold": segmenter.threshold,
                            "drafts": drafts_enabled,
                        }
                    )
                elif ctype == "reset":
                    _reset_session_barrier()
                    await _send_safe({"type": "status", "state": "reset_ok"})
                elif ctype == "flush":
                    pending_draft = None
                    try:
                        await asyncio.wait_for(_flush_queue(), timeout=_FLUSH_TIMEOUT_SEC)
                    except TimeoutError:
                        await _send_safe({
                            "type": "error", "code": "flush_timeout",
                            "message": "Timed out waiting for final subtitles.",
                        })
                    else:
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
            app.state.sessions.pop(session_id, None)
            app.state.active_sessions = len(app.state.sessions)

    return app


def build_runtime_app(
    *,
    profile_name: str = "auto",
    asr_override: str | None = None,
    llm_override: str | None = None,
    ctx_size: int | None = None,
    gpu_layers_override: int | None = None,
    port: int = 8766,
    translator: str = "auto",
    llm_url: str | None = None,
    llm_model: str | None = None,
    llm_api_key: str | None = None,
    allow_online_translation: bool = False,
) -> FastAPI:
    if translator == "external":
        translator = "openai"
    if llm_url and translator in ("local", "google"):
        raise ValueError(
            f"Conflicting flags: --llm-url cannot be combined with --translator {translator}. "
            "Use --translator auto or --translator openai."
        )
    gpu = detect_gpu_info()
    profile = get_active_profile(profile_name)
    flags = resolve_profile_flags(profile, gpu)
    asr_backend = asr_override or profile.live_asr
    llm_id = llm_override or profile.live_llm_id
    eff_ctx = ctx_size or profile.live_ctx_size
    preferred_backend = str(flags.get("llama_backend", profile.llama_backend))
    recorded_backend = load_local_config().get("llama_backend")
    detected_backends = detect_installed_llama_backends(LLAMA_SERVER)
    eff_llama_backend = next(
        (backend for backend in (recorded_backend, preferred_backend, "cuda", "vulkan", "cpu")
         if isinstance(backend, str) and backend in detected_backends),
        recorded_backend if recorded_backend in ("cuda", "vulkan", "cpu") else preferred_backend,
    )
    external_client = None
    model_path = None
    default_translator = translator
    if llm_url is not None or translator == "openai":
        if not llm_url:
            raise ValueError("--translator openai requires --llm-url.")
        external_client = OpenAICompatibleChat(
            base_url=llm_url, model=llm_model, api_key=llm_api_key or os.getenv("SUBLOOM_LLM_API_KEY"),
        )
        default_translator = "openai"
        llm_id = external_client.model
    elif translator == "google" or (profile.id == "lite" and translator == "auto"):
        default_translator = "google"
    elif translator in ("auto", "local"):
        default_translator = "local"
        candidate = resolve_llm_path(llm_id)
        if LLAMA_SERVER.is_file() and candidate.is_file():
            default_translator = "local"
            model_path = candidate
        elif translator == "local":
            missing = LLAMA_SERVER.name if not LLAMA_SERVER.is_file() else candidate.name
            raise FileNotFoundError(f"Local translator requires {missing}. Run a full install or choose --translator google.")
        elif allow_online_translation:
            default_translator = "google"
    else:
        raise ValueError(f"Unsupported translator: {translator}")

    if default_translator == "google":
        llm_id = "google"
    info = ServerRuntimeInfo(
        hardware_profile=profile.id,
        asr_name=asr_backend,
        llm_name=model_path.name if model_path else ("Free Google Translate" if default_translator == "google" else llm_id),
        llm_profile=llm_id,
        gpu_layers=0,
        llama_backend=eff_llama_backend,
        gpu_name=gpu.name,
        translator_backend=default_translator,
        online_translation=default_translator == "google" or bool(external_client and external_client.online),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_env()
        register_cuda_dlls()

        app.state.asr_status = "starting"
        app.state.local_healthy = True
        engine = LiveAsrEngine(
            asr_backend,
            device=str(flags["device"]),
            torch_dtype=str(flags["torch_dtype"]),
            whisper_compute_type=str(flags["whisper_compute_type"]),
        )
        chat_stack = ExitStack()
        try:
            print(f"[live-server] Profile={profile.id} | Loading ASR '{asr_backend}'...", flush=True)
            try:
                await asyncio.to_thread(engine.load)
                await asyncio.to_thread(engine.warmup)
            except Exception as exc:
                app.state.asr_status = "failed"
                print(f"[live-server] ASR startup failed ({type(exc).__name__}).", flush=True)
            else:
                app.state.asr_engine = engine
                app.state.asr_status = "ready"

            gpu_layers = 0
            client = external_client
            if model_path is not None:
                try:
                    use_gpu = flags["device"] == "cuda"
                    free_gib = await asyncio.to_thread(get_free_vram_gib) if use_gpu else 0.0
                    if gpu_layers_override is not None and gpu_layers_override >= 0:
                        gpu_layers = gpu_layers_override
                    else:
                        gpu_layers = compute_safe_gpu_layers(model_path, free_gib, gpu_available=use_gpu)
                    print(
                        f"[live-server] Free VRAM: {free_gib:.2f} GiB -> llama-server "
                        f"({model_path.name}, backend={eff_llama_backend}, layers={gpu_layers}, "
                        f"flash_attn={flags['flash_attn']}, ctx={eff_ctx})",
                        flush=True,
                    )
                    chat_context = llama_server(
                        CACHE_DIR / "live", model_path=model_path, gpu_layers=gpu_layers,
                        ctx_size=eff_ctx, flash_attn=bool(flags["flash_attn"]), log_name="live_llama.log",
                    )
                    client = await asyncio.to_thread(chat_stack.enter_context, chat_context)
                except Exception as exc:
                    gpu_layers = 0
                    print(f"[live-server] llama-server startup failed ({type(exc).__name__}). See live_llama.log.", flush=True)

            app.state.llm_client = client
            app.state.llm_health_check = getattr(client, "request", None) if model_path is not None else None
            available = [default_translator, "google"] if client is not None else ["google"]
            app.state.server_info = replace(info, gpu_layers=gpu_layers, available_translators=available)
            ready = app.state.asr_status == "ready" and default_translator in available
            if not ready and default_translator == "local" and client is None:
                print(f"[live-server] {_LOCAL_TRANSLATOR_ERROR['message']}", flush=True)
            print(
                f"[live-server] {'Ready' if ready else 'Degraded'} | Dashboard: http://127.0.0.1:{port}",
                flush=True,
            )
            yield
        finally:
            app.state.asr_engine = None
            app.state.asr_status = "starting"
            app.state.llm_client = None
            app.state.llm_health_check = None
            app.state.server_info = replace(info, available_translators=["google"])
            app.state.job_manager.shutdown()
            await asyncio.to_thread(chat_stack.close)

            def _locked_unload() -> None:
                with app.state.gpu_thread_lock:
                    engine.unload()

            await asyncio.to_thread(_locked_unload)
            print("[live-server] Shutdown complete.", flush=True)

    return create_app(server_info=info, lifespan=lifespan, default_translator=default_translator)


def main() -> int:
    parser = argparse.ArgumentParser(description="SubLoom local live subtitle server (GTX & RTX).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--profile", default="auto", help="auto | lite | gtx-low | gtx-8gb | rtx-mid | rtx-high")
    parser.add_argument("--asr", choices=ASR_BACKENDS, default=None)
    parser.add_argument("--llm", default=None)
    parser.add_argument("--translator", choices=("auto", *VALID_TRANSLATOR_BACKENDS, "external"), default="auto")
    parser.add_argument("--allow-online-translation", action="store_true",
                        help="Allow auto mode to use Google Translate when local translation assets are missing.")
    parser.add_argument("--llm-url", help="HTTP(S) base URL for an OpenAI-compatible translation API.")
    parser.add_argument("--llm-model", help="Model name for the OpenAI-compatible API.")
    parser.add_argument("--llm-api-key", help="Optional bearer key (defaults to SUBLOOM_LLM_API_KEY).")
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
        port=args.port,
        translator=args.translator,
        llm_url=args.llm_url,
        llm_model=args.llm_model,
        llm_api_key=args.llm_api_key,
        allow_online_translation=args.allow_online_translation,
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
