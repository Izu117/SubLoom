"""Background sequential job manager for offline video/subtitle translation via the local Web UI."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import uuid

from Engine.config import CACHE_DIR, OUTPUT_DIR, ROOT

VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".mkv", ".mov", ".avi", ".wmv", ".ts", ".webm")
SUBTITLE_EXTENSIONS: tuple[str, ...] = (".srt", ".vtt", ".ass", ".ssa")
ALLOWED_OFFLINE_EXTENSIONS: tuple[str, ...] = VIDEO_EXTENSIONS + SUBTITLE_EXTENSIONS

_ILLEGAL_WIN_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_MAX_LOG_LINES = 80
_MAX_HISTORY = 30


def sanitize_upload_filename(raw_name: str) -> str:
    """Sanitize a client-supplied filename and enforce allowed video/subtitle extensions."""
    raw = (raw_name or "").strip().replace("\\", "/")
    base = raw.rsplit("/", 1)[-1].strip()
    if not base:
        raise ValueError("Missing filename.")
    cleaned = _ILLEGAL_WIN_CHARS_RE.sub("_", base).strip(". ")
    if not cleaned:
        raise ValueError("Invalid filename.")
    path_obj = Path(cleaned)
    ext = path_obj.suffix.lower()
    if ext not in ALLOWED_OFFLINE_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext or '(none)'}'. Allowed: {', '.join(ALLOWED_OFFLINE_EXTENSIONS)}"
        )
    stem = path_obj.stem.strip(". ") or "upload"
    if len(stem) > 100:
        stem = stem[:100].rstrip(". ") or "upload"
    return f"{stem}{ext}"


def _detect_stage_from_line(line: str, current_stage: str) -> str:
    low = line.lower()
    if "[stage 1/audio]" in low:
        return "Extracting audio & vocals"
    if "[stage 2/asr]" in low:
        return "Transcribing speech (ASR)"
    if "[stage 3/translate]" in low:
        return "Translating subtitles (LLM)"
    if "mux" in low and "mkv" in low:
        return "Muxing soft-sub MKV"
    if line.startswith("DONE ["):
        return "Completed"
    return current_stage


@dataclass
class OfflineJob:
    id: str
    filename: str
    input_path: Path
    run_name: str
    source_lang: str
    target_lang: str
    profile: str
    fast: bool = False
    bilingual: bool = False
    mux: bool = False
    pronouns: str = ""
    size_bytes: int = 0
    is_subtitle: bool = False
    output_dir: Path | None = None
    status: str = "queued"
    stage: str = "Queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    cues_count: int | None = None
    alignment_ok: bool | None = None
    outputs: dict[str, str | None] = field(default_factory=dict)
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=_MAX_LOG_LINES))
    error: str | None = None

    def elapsed_sec(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at if self.finished_at is not None else time.time()
        return round(max(0.0, end - self.started_at), 1)

    def to_dict(self) -> dict[str, Any]:
        downloads: dict[str, str] = {}
        for kind, key in (
            ("tgt", "tgt_srt"),
            ("src", "src_srt"),
            ("bilingual", "bilingual_srt"),
            ("mkv", "mkv"),
            ("audit", "audit_json"),
        ):
            raw_path = self.outputs.get(key)
            if raw_path and Path(raw_path).is_file():
                downloads[kind] = f"/api/offline/jobs/{self.id}/download/{kind}"

        return {
            "id": self.id,
            "filename": self.filename,
            "run_name": self.run_name,
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "profile": self.profile,
            "fast": self.fast,
            "bilingual": self.bilingual,
            "mux": self.mux,
            "pronouns": self.pronouns,
            "size_bytes": self.size_bytes,
            "is_subtitle": self.is_subtitle,
            "status": self.status,
            "stage": self.stage,
            "created_at": round(self.created_at, 3),
            "started_at": round(self.started_at, 3) if self.started_at is not None else None,
            "finished_at": round(self.finished_at, 3) if self.finished_at is not None else None,
            "elapsed_sec": self.elapsed_sec(),
            "cues_count": self.cues_count,
            "alignment_ok": self.alignment_ok,
            "downloads": downloads,
            "output_dir": str((self.output_dir or OUTPUT_DIR) / self.run_name) if self.status == "completed" else None,
            "logs": list(self.logs),
            "error": self.error,
        }


JobRunner = Callable[[OfflineJob, Callable[[str], None], threading.Event], dict[str, Any]]


class OfflineJobManager:
    """Runs offline SubLoom pipeline jobs one at a time in a background worker thread."""

    def __init__(
        self,
        *,
        upload_dir: Path | None = None,
        output_dir: Path | None = None,
        runner: JobRunner | None = None,
    ) -> None:
        self.upload_dir = upload_dir or (CACHE_DIR / "web_uploads")
        self.output_dir = output_dir or OUTPUT_DIR
        self._runner = runner
        self._lock = threading.Lock()
        self._jobs: dict[str, OfflineJob] = {}
        self._order: deque[str] = deque()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._active_job_id: str | None = None
        self._active_cancel = threading.Event()
        self._active_proc: subprocess.Popen[str] | None = None
        self._worker: threading.Thread | None = None

    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._worker_loop, name="subloom-offline-worker", daemon=True)
        self._worker.start()

    def allocate_upload_path(self, safe_filename: str) -> tuple[str, Path]:
        job_id = uuid.uuid4().hex[:10]
        dest_dir = self.upload_dir / job_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        return job_id, dest_dir / safe_filename

    def submit_job(
        self,
        *,
        job_id: str,
        filename: str,
        input_path: Path,
        source_lang: str,
        target_lang: str,
        profile: str,
        fast: bool = False,
        bilingual: bool = False,
        mux: bool = False,
        pronouns: str = "",
        size_bytes: int = 0,
    ) -> OfflineJob:
        ext = input_path.suffix.lower()
        is_sub = ext in SUBTITLE_EXTENSIONS
        stem_clean = re.sub(r"[^A-Za-z0-9._-]+", "_", input_path.stem).strip("._-") or "media"
        run_name = f"web_{stem_clean[:40]}_{job_id[:6]}"

        job = OfflineJob(
            id=job_id,
            filename=filename,
            input_path=input_path,
            run_name=run_name,
            source_lang=source_lang,
            target_lang=target_lang,
            profile=profile,
            fast=False if is_sub else bool(fast),
            bilingual=bool(bilingual),
            mux=False if is_sub else bool(mux),
            pronouns=pronouns.strip(),
            size_bytes=size_bytes,
            is_subtitle=is_sub,
            output_dir=self.output_dir,
        )
        with self._lock:
            self._jobs[job.id] = job
            self._order.appendleft(job.id)
            while len(self._order) > _MAX_HISTORY:
                old_id = self._order.pop()
                old = self._jobs.get(old_id)
                if old and old.status not in ("queued", "running"):
                    self._jobs.pop(old_id, None)
        self._ensure_worker()
        self._queue.put(job.id)
        return job

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid].to_dict() for jid in self._order if jid in self._jobs]

    def get_job(self, job_id: str) -> OfflineJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.status in ("queued", "running"))

    def cancel_job(self, job_id: str) -> OfflineJob | None:
        proc_to_stop: subprocess.Popen[str] | None = None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status == "queued":
                job.status = "cancelled"
                job.stage = "Cancelled"
                job.finished_at = time.time()
                return job
            if job.status == "running" and self._active_job_id == job_id:
                self._active_cancel.set()
                job.stage = "Cancelling…"
                proc_to_stop = self._active_proc

        if proc_to_stop is not None:
            try:
                proc_to_stop.terminate()
            except Exception:
                pass
        return job

    def resolve_download(self, job_id: str, kind: str) -> tuple[Path, str] | None:
        key_map = {
            "tgt": "tgt_srt",
            "src": "src_srt",
            "bilingual": "bilingual_srt",
            "mkv": "mkv",
            "audit": "audit_json",
        }
        out_key = key_map.get(kind)
        if out_key is None:
            return None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            raw_path = job.outputs.get(out_key)
        if not raw_path:
            return None
        file_path = Path(raw_path)
        if not file_path.is_file():
            return None
        return file_path, file_path.name

    def shutdown(self) -> None:
        self._stop_event.set()
        proc_to_stop: subprocess.Popen[str] | None = None
        with self._lock:
            self._active_cancel.set()
            proc_to_stop = self._active_proc
        if proc_to_stop is not None:
            try:
                proc_to_stop.terminate()
                proc_to_stop.wait(timeout=3)
            except Exception:
                try:
                    proc_to_stop.kill()
                except Exception:
                    pass
        if self._worker is not None and self._worker.is_alive():
            self._queue.put(None)
            self._worker.join(timeout=3)

    def _run_default_subprocess(
        self,
        job: OfflineJob,
        on_log: Callable[[str], None],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        cmd = [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            "-m",
            "Engine.pipeline",
            "--input",
            str(job.input_path),
            "--run",
            job.run_name,
            "--profile",
            job.profile,
            "--source-lang",
            job.source_lang,
            "--target-lang",
            job.target_lang,
        ]
        if job.fast and not job.is_subtitle:
            cmd.append("--no-demucs")
        if job.bilingual:
            cmd.append("--bilingual")
        if job.mux and not job.is_subtitle:
            cmd.append("--mux")
        if job.pronouns:
            cmd.extend(["--pronouns", job.pronouns])

        on_log(f"[web] Starting pipeline ({job.source_lang} -> {job.target_lang}, profile={job.profile})")
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        with self._lock:
            self._active_proc = proc
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                if line:
                    on_log(line)
                if cancel_event.is_set():
                    proc.terminate()
                    break
            rc = proc.wait(timeout=10) if cancel_event.is_set() else proc.wait()
        finally:
            with self._lock:
                self._active_proc = None

        if cancel_event.is_set():
            return {"cancelled": True}
        if rc != 0:
            raise RuntimeError(f"Offline pipeline exited with code {rc}. Check job log for details.")

        report_path = self.output_dir / job.run_name / "audit_report.json"
        if report_path.is_file():
            audit = json.loads(report_path.read_text(encoding="utf-8-sig"))
            outputs = dict(audit.get("outputs") or {})
            outputs["audit_json"] = str(report_path)
            return {
                "cues_count": audit.get("tgt_cues"),
                "alignment_ok": audit.get("alignment_1to1"),
                "outputs": outputs,
            }
        return {"outputs": {}}

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if job_id is None:
                self._queue.task_done()
                break

            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job.status == "cancelled":
                    self._queue.task_done()
                    continue
                job.status = "running"
                job.stage = "Starting pipeline"
                job.started_at = time.time()
                self._active_job_id = job.id
                self._active_cancel = threading.Event()
                cancel_event = self._active_cancel

            def _append_log(line: str) -> None:
                with self._lock:
                    job.logs.append(line)
                    job.stage = _detect_stage_from_line(line, job.stage)

            try:
                runner = self._runner or self._run_default_subprocess
                result = runner(job, _append_log, cancel_event)
                with self._lock:
                    if cancel_event.is_set() or result.get("cancelled"):
                        job.status = "cancelled"
                        job.stage = "Cancelled"
                    else:
                        job.status = "completed"
                        job.stage = "Completed"
                        job.cues_count = result.get("cues_count")
                        job.alignment_ok = result.get("alignment_ok")
                        job.outputs = dict(result.get("outputs") or {})
                    job.finished_at = time.time()
            except Exception as exc:
                with self._lock:
                    if cancel_event.is_set():
                        job.status = "cancelled"
                        job.stage = "Cancelled"
                    else:
                        job.status = "failed"
                        job.stage = "Failed"
                        job.error = str(exc)
                        job.logs.append(f"[error] {exc}")
                    job.finished_at = time.time()
            finally:
                with self._lock:
                    self._active_job_id = None
                    self._active_proc = None
                self._queue.task_done()
