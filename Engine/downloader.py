"""Automatic asset downloader for SubLoom (ffmpeg, llama-server Vulkan/CUDA/CPU, ASR, and GGUF)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any
from urllib.request import Request, urlopen
import zipfile

from Engine.config import (
    ASR_MODEL_SPECS,
    BIN_DIR,
    FFMPEG,
    LLAMA_DIR,
    LLAMA_SERVER,
    LLM_DIR,
    LLM_MODEL_SPECS,
    configure_env,
    get_install_profile,
    has_asr_model,
    has_llm_model,
    load_local_config,
    save_local_config,
)
from Engine.hardware import GpuInfo, HardwareProfile, detect_gpu_info

FFMPEG_ESSENTIALS_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
# ggml-org/llama.cpp publishes prebuilt Windows binaries under rolling bXXXXX releases (marked prerelease=true).
LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15"
_CUDA_VER_RE = re.compile(r"bin-win-cuda-([0-9.]+)-x64\.zip$", re.IGNORECASE)


def plan_downloads(
    profile: HardwareProfile,
    *,
    include_offline: bool = True,
    gpu: GpuInfo | None = None,
    installed_llama_backend: str | None = None,
    no_llm: bool = False,
) -> dict[str, Any]:
    """Compute exact binaries and models required for the chosen GTX, RTX, or CPU profile."""
    effective_backend = "cpu" if (gpu is not None and not gpu.available) else profile.llama_backend
    no_llm = no_llm or profile.id == "lite"

    asr_ids = [profile.live_asr]
    if include_offline and profile.offline_asr not in asr_ids:
        asr_ids.append(profile.offline_asr)
    if include_offline and profile.use_aligner and "qwen3-aligner" not in asr_ids:
        asr_ids.append("qwen3-aligner")

    llm_ids = [profile.live_llm_id]
    if include_offline and profile.offline_llm_id not in llm_ids:
        llm_ids.append(profile.offline_llm_id)

    if no_llm:
        llm_ids = []
    backend_changed = not no_llm and installed_llama_backend not in (None, effective_backend)
    need_llama = not no_llm and (not LLAMA_SERVER.is_file() or backend_changed)

    return {
        "profile": profile.id,
        "llama_backend": effective_backend,
        "need_ffmpeg": not FFMPEG.is_file(),
        "need_llama_server": need_llama,
        "llama_backend_changed": backend_changed,
        "asr_models": [
            {
                "id": aid,
                "repo_id": ASR_MODEL_SPECS[aid]["repo_id"],
                "dir": str(ASR_MODEL_SPECS[aid]["dir"]),
                "present": has_asr_model(aid),
                "approx_gb": ASR_MODEL_SPECS[aid]["approx_gb"],
            }
            for aid in asr_ids
        ],
        "llm_models": [
            {
                "id": lid,
                "repo_id": LLM_MODEL_SPECS[lid]["repo_id"],
                "filename": LLM_MODEL_SPECS[lid]["filename"],
                "path": str(LLM_MODEL_SPECS[lid]["path"]),
                "present": has_llm_model(lid),
                "approx_gb": LLM_MODEL_SPECS[lid]["approx_gb"],
            }
            for lid in llm_ids
        ],
    }


def _download_file(url: str, dest: Path, *, retries: int = 3) -> None:
    """Download URL to dest atomically with retry/backoff and progress output."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")
    last_err: Exception | None = None

    for attempt in range(1, max(1, retries) + 1):
        try:
            req = Request(url, headers={"User-Agent": "SubLoom-Downloader/1.1"})
            with urlopen(req, timeout=180) as resp, part_path.open("wb") as out:
                total_hdr = resp.headers.get("Content-Length")
                total_bytes = int(total_hdr) if (total_hdr and total_hdr.isdigit()) else 0
                downloaded = 0
                next_report = 10 * 1024 * 1024  # report every 10 MiB
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_report or (total_bytes and downloaded == total_bytes):
                        if total_bytes > 0:
                            pct = min(100.0, downloaded * 100.0 / total_bytes)
                            print(
                                f"  [progress] {downloaded / (1024**2):.1f} / {total_bytes / (1024**2):.1f} MiB ({pct:.0f}%)",
                                flush=True,
                            )
                        else:
                            print(f"  [progress] {downloaded / (1024**2):.1f} MiB downloaded", flush=True)
                        next_report = downloaded + 10 * 1024 * 1024
            part_path.replace(dest)
            return
        except Exception as exc:
            last_err = exc
            part_path.unlink(missing_ok=True)
            if attempt < retries:
                wait_sec = 2 * attempt
                print(f"[download] Attempt {attempt}/{retries} failed ({exc}); retrying in {wait_sec}s...", flush=True)
                time.sleep(wait_sec)
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}") from last_err


def download_ffmpeg() -> Path:
    """Download Gyan.dev ffmpeg essentials zip and atomically extract ffmpeg.exe into Engine/bin/."""
    if FFMPEG.is_file():
        return FFMPEG
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[download] Fetching ffmpeg from {FFMPEG_ESSENTIALS_URL}...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "ffmpeg.zip"
        _download_file(FFMPEG_ESSENTIALS_URL, zip_path)
        tmp_exe = FFMPEG.with_name(FFMPEG.name + ".tmp")
        try:
            with zipfile.ZipFile(zip_path) as zf:
                target = next((n for n in zf.namelist() if n.lower().endswith("/bin/ffmpeg.exe")), None)
                if not target:
                    raise RuntimeError("Could not locate bin/ffmpeg.exe inside downloaded archive.")
                with zf.open(target) as src, tmp_exe.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            tmp_exe.replace(FFMPEG)
        except Exception:
            tmp_exe.unlink(missing_ok=True)
            raise
    print(f"[download] Installed {FFMPEG}", flush=True)
    return FFMPEG


def select_llama_release_assets(assets: list[dict[str, Any]], backend: str) -> list[str]:
    """Choose the matching Windows x64 llama.cpp release zip URL(s) for 'vulkan', 'cuda', or 'cpu'."""
    urls: list[str] = []
    names_to_urls = {str(a.get("name", "")): str(a.get("browser_download_url", "")) for a in assets}

    if backend == "cuda":
        # Prefer CUDA 12.4 for broad RTX 20xx-50xx driver compatibility, or fall back to another matched CUDA version.
        chosen_ver: str | None = None
        main_asset = next(
            (u for n, u in names_to_urls.items() if "bin-win-cuda-12.4-x64.zip" in n.lower() and "cudart" not in n.lower()),
            None,
        )
        if main_asset:
            chosen_ver = "12.4"
        else:
            for name, url in names_to_urls.items():
                low = name.lower()
                if "cudart" in low:
                    continue
                m = _CUDA_VER_RE.search(low)
                if m:
                    main_asset = url
                    chosen_ver = m.group(1)
                    break

        cudart_asset = None
        if chosen_ver:
            cudart_asset = next(
                (u for n, u in names_to_urls.items() if f"cudart-llama-bin-win-cuda-{chosen_ver}-x64.zip" in n.lower()),
                None,
            ) or next(
                (u for n, u in names_to_urls.items() if "cudart" in n.lower() and f"cuda-{chosen_ver}" in n.lower() and "x64.zip" in n.lower()),
                None,
            )
        if main_asset:
            urls.append(main_asset)
        if cudart_asset:
            urls.append(cudart_asset)
    elif backend == "cpu":
        cpu_asset = next(
            (u for n, u in names_to_urls.items() if "bin-win-cpu-x64.zip" in n.lower()),
            None,
        )
        if cpu_asset:
            urls.append(cpu_asset)
    else:
        vulkan_asset = next(
            (u for n, u in names_to_urls.items() if "bin-win-vulkan-x64.zip" in n.lower()),
            None,
        )
        if vulkan_asset:
            urls.append(vulkan_asset)

    if not urls:
        fallback = next(
            (u for n, u in names_to_urls.items() if "bin-win-vulkan-x64.zip" in n.lower() or "bin-win-cpu-x64.zip" in n.lower()),
            None,
        )
        if fallback:
            urls.append(fallback)
    return urls


def select_llama_release_from_list(
    releases: list[dict[str, Any]],
    backend: str,
) -> tuple[str, list[str]]:
    """Scan recent GitHub releases (including rolling bXXXXX prereleases) for Windows x64 binaries."""
    for rel in releases:
        if not isinstance(rel, dict) or rel.get("draft"):
            continue
        assets = rel.get("assets") or []
        urls = select_llama_release_assets(assets, backend)
        if urls:
            return str(rel.get("tag_name") or "unknown"), urls
    return "", []


def download_llama_server(backend: str, *, force: bool = False) -> Path:
    """Fetch latest prebuilt Windows x64 llama-server (Vulkan for GTX, CUDA for RTX, CPU fallback)."""
    if LLAMA_SERVER.is_file() and not force:
        return LLAMA_SERVER
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[download] Querying recent ggml-org/llama.cpp releases (backend={backend})...", flush=True)
    req = Request(LLAMA_RELEASES_API, headers={"User-Agent": "SubLoom-Downloader/1.1"})
    with urlopen(req, timeout=30) as resp:
        payload = json.load(resp)

    releases = payload if isinstance(payload, list) else [payload]
    tag, urls = select_llama_release_from_list(releases, backend)
    if not urls:
        raise RuntimeError(f"No matching Windows x64 llama.cpp release asset found for backend={backend!r}.")

    print(f"[download] Selected llama.cpp release {tag} ({len(urls)} archive(s))", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage_dir = Path(tmp) / "stage"
        stage_dir.mkdir(parents=True, exist_ok=True)
        for idx, url in enumerate(urls):
            zip_path = Path(tmp) / f"llama_{idx}.zip"
            print(f"[download] Fetching {url}...", flush=True)
            _download_file(url, zip_path)
            with zipfile.ZipFile(zip_path) as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    filename = Path(member.filename).name
                    if filename.lower().endswith((".exe", ".dll")):
                        with zf.open(member) as src, (stage_dir / filename).open("wb") as dst:
                            shutil.copyfileobj(src, dst)

        if not (stage_dir / "llama-server.exe").is_file():
            raise RuntimeError(f"llama-server.exe was not found in extracted release {tag}")

        # Remove stale binaries when replacing/switching backends (e.g. Vulkan <-> CUDA).
        for old_file in LLAMA_DIR.iterdir():
            if old_file.is_file() and old_file.suffix.lower() in (".exe", ".dll"):
                old_file.unlink(missing_ok=True)

        for staged in stage_dir.iterdir():
            if staged.is_file():
                shutil.move(str(staged), str(LLAMA_DIR / staged.name))

    if not LLAMA_SERVER.is_file():
        raise RuntimeError(f"llama-server.exe was not found after extracting into {LLAMA_DIR}")
    print(f"[download] Installed {LLAMA_SERVER} (release={tag}, backend={backend})", flush=True)
    return LLAMA_SERVER


def download_models(plan: dict[str, Any]) -> None:
    """Download required ASR & GGUF models from HuggingFace Hub into Models/."""
    configure_env()
    from huggingface_hub import hf_hub_download, snapshot_download

    for item in plan["asr_models"]:
        if item["present"]:
            print(f"[download] ASR already present: {item['id']}", flush=True)
            continue
        target_dir = Path(item["dir"])
        target_dir.mkdir(parents=True, exist_ok=True)
        print(f"[download] Downloading ASR {item['repo_id']} (~{item['approx_gb']} GB)...", flush=True)
        snapshot_download(item["repo_id"], local_dir=str(target_dir))

    for item in plan["llm_models"]:
        if item["present"]:
            print(f"[download] LLM already present: {item['id']}", flush=True)
            continue
        LLM_DIR.mkdir(parents=True, exist_ok=True)
        print(
            f"[download] Downloading LLM {item['repo_id']} / {item['filename']} (~{item['approx_gb']} GB)...",
            flush=True,
        )
        hf_hub_download(
            repo_id=item["repo_id"],
            filename=item["filename"],
            local_dir=str(LLM_DIR),
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Download binaries and models matched to your GTX/RTX GPU.")
    parser.add_argument("--profile", default="auto", help="auto | lite | gtx-low | gtx-8gb | rtx-mid | rtx-high")
    parser.add_argument("--live-only", action="store_true", help="Only fetch live ASR + live LLM models.")
    parser.add_argument("--skip-models", action="store_true", help="Only fetch ffmpeg and llama-server binaries.")
    parser.add_argument("--no-llm", action="store_true", help="Only fetch ffmpeg and ASR assets.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved download plan without downloading.")
    args = parser.parse_args()

    gpu = detect_gpu_info()
    profile = get_install_profile(args.profile, gpu)
    cfg = load_local_config()
    plan = plan_downloads(
        profile,
        include_offline=not args.live_only,
        gpu=gpu,
        installed_llama_backend=cfg.get("llama_backend"),
        no_llm=args.no_llm,
    )

    if args.dry_run:
        print(json.dumps({"gpu": gpu.__dict__, "plan": plan}, ensure_ascii=False, indent=2))
        return 0

    cfg["profile"] = profile.id
    cfg["gpu_detected"] = gpu.name
    save_local_config(cfg)

    if plan["need_ffmpeg"]:
        download_ffmpeg()
    if plan["need_llama_server"]:
        download_llama_server(plan["llama_backend"], force=bool(plan["llama_backend_changed"]))
        cfg["llama_backend"] = plan["llama_backend"]
        save_local_config(cfg)
    if not args.skip_models:
        download_models(plan)

    print(f"[download] All assets ready for profile '{profile.id}'.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
