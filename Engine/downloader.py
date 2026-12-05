"""Automatic asset downloader for Subtitles-Open (ffmpeg, llama-server Vulkan/CUDA, ASR, and GGUF)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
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
    has_asr_model,
    has_llm_model,
    load_local_config,
    save_local_config,
)
from Engine.hardware import HardwareProfile, detect_gpu_info, get_profile

FFMPEG_ESSENTIALS_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"


def plan_downloads(profile: HardwareProfile, *, include_offline: bool = True) -> dict[str, Any]:
    """Compute exact binaries and models required for the chosen GTX or RTX hardware profile."""
    asr_ids = [profile.live_asr]
    if include_offline and profile.offline_asr not in asr_ids:
        asr_ids.append(profile.offline_asr)
    if include_offline and profile.use_aligner and "qwen3-aligner" not in asr_ids:
        asr_ids.append("qwen3-aligner")

    llm_ids = [profile.live_llm_id]
    if include_offline and profile.offline_llm_id not in llm_ids:
        llm_ids.append(profile.offline_llm_id)

    return {
        "profile": profile.id,
        "llama_backend": profile.llama_backend,
        "need_ffmpeg": not FFMPEG.is_file(),
        "need_llama_server": not LLAMA_SERVER.is_file(),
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


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = Request(url, headers={"User-Agent": "Subtitles-Open-Downloader/1.0"})
    with urlopen(req, timeout=180) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)


def download_ffmpeg() -> Path:
    """Download Gyan.dev ffmpeg essentials zip and extract ffmpeg.exe into Engine/bin/."""
    if FFMPEG.is_file():
        return FFMPEG
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[download] Fetching ffmpeg from {FFMPEG_ESSENTIALS_URL}...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "ffmpeg.zip"
        _download_file(FFMPEG_ESSENTIALS_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            target = next((n for n in zf.namelist() if n.lower().endswith("/bin/ffmpeg.exe")), None)
            if not target:
                raise RuntimeError("Could not locate bin/ffmpeg.exe inside downloaded archive.")
            with zf.open(target) as src, FFMPEG.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    print(f"[download] Installed {FFMPEG}", flush=True)
    return FFMPEG


def select_llama_release_assets(assets: list[dict[str, Any]], backend: str) -> list[str]:
    """Choose the matching Windows x64 llama.cpp release zip URL(s) for 'vulkan' or 'cuda'."""
    urls: list[str] = []
    names_to_urls = {str(a.get("name", "")): str(a.get("browser_download_url", "")) for a in assets}

    if backend == "cuda":
        main_asset = next(
            (u for n, u in names_to_urls.items() if "bin-win-cuda-12.4-x64.zip" in n.lower()),
            None,
        ) or next(
            (u for n, u in names_to_urls.items() if "bin-win-cuda" in n.lower() and "x64.zip" in n.lower() and "cudart" not in n.lower()),
            None,
        )
        cudart_asset = next(
            (u for n, u in names_to_urls.items() if "cudart-llama-bin-win-cuda-12.4-x64.zip" in n.lower()),
            None,
        ) or next(
            (u for n, u in names_to_urls.items() if "cudart" in n.lower() and "win-cuda" in n.lower() and "x64.zip" in n.lower()),
            None,
        )
        if main_asset:
            urls.append(main_asset)
        if cudart_asset:
            urls.append(cudart_asset)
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


def download_llama_server(backend: str) -> Path:
    """Fetch latest prebuilt Windows x64 llama-server (Vulkan for GTX, CUDA 12.4 for RTX)."""
    if LLAMA_SERVER.is_file():
        return LLAMA_SERVER
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[download] Querying latest ggml-org/llama.cpp release (backend={backend})...", flush=True)
    req = Request(LLAMA_RELEASES_API, headers={"User-Agent": "Subtitles-Open-Downloader/1.0"})
    with urlopen(req, timeout=30) as resp:
        release = json.load(resp)
    urls = select_llama_release_assets(release.get("assets", []), backend)
    if not urls:
        raise RuntimeError(f"No matching Windows x64 llama.cpp release asset found for backend={backend!r}.")

    with tempfile.TemporaryDirectory() as tmp:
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
                        with zf.open(member) as src, (LLAMA_DIR / filename).open("wb") as dst:
                            shutil.copyfileobj(src, dst)

    if not LLAMA_SERVER.is_file():
        raise RuntimeError(f"llama-server.exe was not found after extracting into {LLAMA_DIR}")
    print(f"[download] Installed {LLAMA_SERVER}", flush=True)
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

    LLM_DIR.mkdir(parents=True, exist_ok=True)
    for item in plan["llm_models"]:
        if item["present"]:
            print(f"[download] LLM already present: {item['id']}", flush=True)
            continue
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
    parser.add_argument("--profile", default="auto", help="auto | gtx-low | gtx-8gb | rtx-mid | rtx-high")
    parser.add_argument("--live-only", action="store_true", help="Only fetch live ASR + live LLM models.")
    parser.add_argument("--skip-models", action="store_true", help="Only fetch ffmpeg and llama-server binaries.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved download plan without downloading.")
    args = parser.parse_args()

    gpu = detect_gpu_info()
    profile = get_profile(args.profile, gpu)
    plan = plan_downloads(profile, include_offline=not args.live_only)

    if args.dry_run:
        print(json.dumps({"gpu": gpu.__dict__, "plan": plan}, ensure_ascii=False, indent=2))
        return 0

    cfg = load_local_config()
    cfg["profile"] = profile.id
    cfg["gpu_detected"] = gpu.name
    save_local_config(cfg)

    if plan["need_ffmpeg"]:
        download_ffmpeg()
    if plan["need_llama_server"]:
        download_llama_server(profile.llama_backend)
    if not args.skip_models:
        download_models(plan)

    print(f"[download] All assets ready for profile '{profile.id}'.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
