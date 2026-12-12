"""Self-contained paths, model registry, profile persistence, and environment self-checks."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from Engine.hardware import (
    HARDWARE_PROFILES,
    GpuInfo,
    HardwareProfile,
    detect_gpu_info,
    get_profile,
    resolve_runtime_flags,
)

ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT / "Engine" / "bin"
LLAMA_DIR = ROOT / "Engine" / "llama"
FFMPEG = Path(os.environ.get("SUB_FFMPEG") or (BIN_DIR / "ffmpeg.exe"))
LLAMA_SERVER = Path(os.environ.get("SUB_LLAMA_SERVER") or (LLAMA_DIR / "llama-server.exe"))

MODELS_DIR = ROOT / "Models"
ASR_DIR = MODELS_DIR / "ASR"
LLM_DIR = MODELS_DIR / "LLM"
CACHE_DIR = ROOT / "Cache"
OUTPUT_DIR = ROOT / "Output_Subtitles"
LOCAL_CONFIG_PATH = ROOT / "config.local.json"
LITE_PROFILE = replace(
    HARDWARE_PROFILES["gtx-low"], id="lite", label="No-GPU laptop",
    summary="CPU Whisper int8 and Free Google Translate", torch_cuda_tag="cpu",
    llama_backend="cpu", offline_asr="whisper-small",
)

ASR_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "whisper-small": {
        "repo_id": "Systran/faster-whisper-small",
        "dir": ASR_DIR / "faster-whisper-small",
        "kind": "faster-whisper",
        "approx_gb": 0.5,
    },
    "whisper-medium": {
        "repo_id": "Systran/faster-whisper-medium",
        "dir": ASR_DIR / "faster-whisper-medium",
        "kind": "faster-whisper",
        "approx_gb": 1.5,
    },
    "whisper-large-v3": {
        "repo_id": "Systran/faster-whisper-large-v3",
        "dir": ASR_DIR / "faster-whisper-large-v3",
        "kind": "faster-whisper",
        "approx_gb": 3.1,
    },
    "qwen3-0.6b": {
        "repo_id": "Qwen/Qwen3-ASR-0.6B",
        "dir": ASR_DIR / "qwen3-asr-0.6b",
        "kind": "qwen3-asr",
        "approx_gb": 1.8,
    },
    "qwen3-1.7b": {
        "repo_id": "Qwen/Qwen3-ASR-1.7B",
        "dir": ASR_DIR / "qwen3-asr-1.7b",
        "kind": "qwen3-asr",
        "approx_gb": 3.8,
    },
    "qwen3-aligner": {
        "repo_id": "Qwen/Qwen3-ForcedAligner-0.6B",
        "dir": ASR_DIR / "qwen3-forced-aligner-0.6b",
        "kind": "qwen3-aligner",
        "approx_gb": 1.8,
    },
}

LLM_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen2.5-3b": {
        "repo_id": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "path": LLM_DIR / "qwen2.5-3b-instruct-q4_k_m.gguf",
        "approx_gb": 2.1,
    },
    "qwen2.5-7b": {
        "repo_id": "bartowski/Qwen2.5-7B-Instruct-GGUF",
        "filename": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "path": LLM_DIR / "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "approx_gb": 4.7,
    },
    "hy-mt-7b": {
        "repo_id": "tencent/HY-MT1.5-7B-GGUF",
        "filename": "HY-MT1.5-7B-Q4_K_M.gguf",
        "path": LLM_DIR / "HY-MT1.5-7B-Q4_K_M.gguf",
        "approx_gb": 4.6,
    },
    "qwen2.5-14b": {
        "repo_id": "bartowski/Qwen2.5-14B-Instruct-GGUF",
        "filename": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "path": LLM_DIR / "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "approx_gb": 9.0,
    },
}

_DLL_HANDLES: list[object] = []


def load_local_config() -> dict[str, Any]:
    if not LOCAL_CONFIG_PATH.is_file():
        return {}
    try:
        data = json.loads(LOCAL_CONFIG_PATH.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_local_config(data: dict[str, Any]) -> None:
    LOCAL_CONFIG_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def get_install_profile(name: str, gpu: GpuInfo | None = None) -> HardwareProfile:
    return LITE_PROFILE if name.strip().lower() == "lite" else get_profile(name, gpu)


def get_active_profile(override: str | None = None) -> HardwareProfile:
    for override_name in (override, os.environ.get("SUB_PROFILE")):
        if override_name and override_name != "auto":
            return get_install_profile(override_name)
    saved = load_local_config().get("profile")
    if isinstance(saved, str) and (saved == "lite" or saved in HARDWARE_PROFILES):
        return get_install_profile(saved)
    return get_profile("auto")


def resolve_profile_flags(profile: HardwareProfile, gpu: GpuInfo) -> dict[str, Any]:
    return resolve_runtime_flags(profile, replace(gpu, available=False) if profile.id == "lite" else gpu)


def has_asr_model(model_id: str) -> bool:
    spec = ASR_MODEL_SPECS.get(model_id)
    if not spec:
        return False
    folder: Path = spec["dir"]
    if not (folder / "config.json").is_file():
        return False
    if spec["kind"] == "faster-whisper":
        return (folder / "model.bin").is_file()
    return any(
        (folder / name).is_file()
        for name in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")
    )


def has_llm_model(model_id: str) -> bool:
    spec = LLM_MODEL_SPECS.get(model_id)
    return bool(spec and Path(spec["path"]).is_file())


def resolve_llm_path(model_id: str) -> Path:
    if model_id not in LLM_MODEL_SPECS:
        raise ValueError(f"Unknown LLM model id: {model_id!r}. Choose from {list(LLM_MODEL_SPECS)}")
    return Path(LLM_MODEL_SPECS[model_id]["path"])


def configure_env(*, offline: bool = False) -> None:
    """Keep HuggingFace/Torch/temp caches inside Cache/ and isolate user-site."""
    env_paths = {
        "HF_HOME": CACHE_DIR / "hf",
        "TORCH_HOME": CACHE_DIR / "torch",
        "TEMP": CACHE_DIR / "tmp",
        "TMP": CACHE_DIR / "tmp",
    }
    for key, path in env_paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)

    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["PYTHONNOUSERSITE"] = "1"
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def register_cuda_dlls() -> None:
    """Expose torch/nvidia CUDA DLL directories to Windows loader and ctranslate2."""
    venv_site = Path(sys.prefix) / "Lib" / "site-packages"
    candidates = [
        venv_site / "torch" / "lib",
        venv_site / "nvidia" / "cublas" / "bin",
        venv_site / "nvidia" / "cudnn" / "bin",
        venv_site / "ctranslate2",
    ]
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    added: list[str] = []
    for folder in candidates:
        if not folder.is_dir():
            continue
        folder_str = str(folder)
        if hasattr(os, "add_dll_directory"):
            _DLL_HANDLES.append(os.add_dll_directory(folder_str))
        if folder_str not in path_parts:
            added.append(folder_str)
    if added:
        os.environ["PATH"] = os.pathsep.join(added + path_parts)


def detect_installed_llama_backends(server: Path) -> set[str]:
    if not server.is_file():
        return set()
    # GPU distributions also carry CPU DLLs. Check their GPU DLLs first.
    backends = {
        backend for backend in ("cuda", "vulkan")
        if server.with_name(f"ggml-{backend}.dll").is_file()
    }
    if not backends and any(server.parent.glob("ggml-cpu*.dll")):
        backends.add("cpu")
    return backends


def run_checks(
    profile_override: str | None = None,
    *,
    live_only: bool = False,
    skip_models: bool = False,
    no_llm: bool = False,
    redact: bool = False,
) -> int:
    """Verify GPU profile, ffmpeg, llama-server, Python deps, and matched ASR/LLM models."""
    configure_env()
    register_cuda_dlls()
    gpu = detect_gpu_info()
    profile = get_active_profile(profile_override)
    flags = resolve_profile_flags(profile, gpu)
    no_llm = no_llm or profile.id == "lite"
    expected_llama_backend = str(flags.get("llama_backend", profile.llama_backend))
    failures: list[str] = []

    python_path = " [path redacted]" if redact else f" ({sys.executable})"
    print(f"Python: {sys.version.split()[0]}{python_path}")
    print(f"GPU: {gpu.name} | VRAM: {gpu.vram_gib:.2f} GiB | sm_{gpu.compute_major}{gpu.compute_minor}")
    print(f"Active profile: {profile.id} ({profile.label})")
    print(
        f"Runtime flags: device={flags['device']}, dtype={flags['torch_dtype']}, "
        f"whisper={flags['whisper_compute_type']}, flash_attn={flags['flash_attn']}, llama={expected_llama_backend}"
    )

    asr_to_check = [profile.live_asr] if live_only else sorted({profile.live_asr, profile.offline_asr})
    llm_to_check = [profile.live_llm_id] if live_only else sorted({profile.live_llm_id, profile.offline_llm_id})

    required_pkgs = ["torch", "silero_vad", "soundfile", "scipy", "numpy", "fastapi", "uvicorn", "websockets"]
    if any(a.startswith("whisper") for a in asr_to_check):
        required_pkgs.append("faster_whisper")
    if any(a.startswith("qwen3") for a in asr_to_check):
        required_pkgs.extend(["transformers", "qwen_asr"])

    for pkg in required_pkgs:
        try:
            __import__(pkg)
            print(f"Package OK: {pkg}")
        except Exception as exc:
            detail = type(exc).__name__ if redact else str(exc)
            failures.append(f"Missing/broken package {pkg}: {detail}")

    if not FFMPEG.is_file():
        failures.append("ffmpeg missing" if redact else f"ffmpeg missing: {FFMPEG}")
    else:
        proc = subprocess.run([str(FFMPEG), "-version"], capture_output=True, text=True)
        if proc.returncode != 0:
            failures.append(f"ffmpeg exited {proc.returncode}")
        else:
            detail = f": {proc.stdout.splitlines()[0]}" if proc.stdout and not redact else ""
            print(f"FFmpeg OK{detail}")

    if no_llm:
        print("Local LLM check omitted (--no-llm).")
        llm_to_check = []
    elif not LLAMA_SERVER.is_file():
        failures.append("llama-server.exe missing" if redact else f"llama-server.exe missing: {LLAMA_SERVER}")
    else:
        proc = subprocess.run([str(LLAMA_SERVER), "--version"], cwd=LLAMA_SERVER.parent, capture_output=True, text=True)
        if proc.returncode != 0:
            failures.append(f"llama-server --version failed (exit {proc.returncode})")
        else:
            recorded = load_local_config().get("llama_backend")
            installed_backends = detect_installed_llama_backends(LLAMA_SERVER)
            if recorded and (
                recorded not in (expected_llama_backend, "vulkan", "cpu")
                or (installed_backends and recorded not in installed_backends)
            ):
                failures.append(
                    "llama-server backend mismatch with config.local.json. Re-run setup.ps1."
                )
            else:
                if recorded and recorded != expected_llama_backend:
                    print(f"WARNING: llama-server backend fallback to {recorded} (profile prefers {expected_llama_backend}).")
                version_lines = (proc.stdout or proc.stderr or "").strip().splitlines()
                detail = f": {version_lines[-1]}" if version_lines and not redact else ""
                print(f"llama-server OK{detail}")

    if not skip_models:
        for asr_id in asr_to_check:
            if has_asr_model(asr_id):
                detail = "" if redact else f" ({ASR_MODEL_SPECS[asr_id]['dir']})"
                print(f"ASR OK: {asr_id}{detail}")
            else:
                failures.append(f"ASR model missing for profile '{profile.id}': {asr_id}")

        if not live_only and profile.use_aligner:
            if has_asr_model("qwen3-aligner"):
                print(f"Aligner OK: qwen3-aligner ({ASR_MODEL_SPECS['qwen3-aligner']['dir']})")
            else:
                print("Aligner OPTIONAL missing: qwen3-aligner")

        for llm_id in llm_to_check:
            if has_llm_model(llm_id):
                p = resolve_llm_path(llm_id)
                name = "" if redact else f"{p.name}, "
                print(f"LLM OK: {llm_id} ({name}{p.stat().st_size / 1e9:.2f} GB)")
            else:
                failures.append(f"LLM GGUF missing for profile '{profile.id}': {llm_id}")

    if failures:
        print("\nFAILED CHECKS:")
        for item in failures:
            print(f"  - {item}")
        return 1

    print("\nALL CHECKS PASSED.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect SubLoom environment and hardware profile.")
    parser.add_argument("--check", action="store_true", help="Run full verification for active profile.")
    parser.add_argument("--profile", default="auto", help="Override profile (auto|lite|gtx-low|gtx-8gb|rtx-mid|rtx-high)")
    parser.add_argument("--live-only", action="store_true", help="Verify only live ASR/LLM assets.")
    parser.add_argument("--skip-models", action="store_true", help="Skip model file verification.")
    parser.add_argument("--no-llm", action="store_true", help="Skip llama-server and GGUF verification.")
    parser.add_argument("--redact", action="store_true", help="Omit paths and raw command/import details from --check output.")
    parser.add_argument("--print-profile-json", action="store_true", help="Print resolved GPU + profile JSON.")
    args = parser.parse_args()

    if args.print_profile_json:
        gpu = detect_gpu_info()
        prof = get_active_profile(args.profile)
        flags = resolve_profile_flags(prof, gpu)
        print(json.dumps({"gpu": gpu.__dict__, "profile": prof.to_dict(), "runtime_flags": flags}, indent=2))
        return 0
    if args.check:
        try:
            return run_checks(
                args.profile if args.profile != "auto" else None,
                live_only=args.live_only,
                skip_models=args.skip_models,
                no_llm=args.no_llm,
                redact=args.redact,
            )
        except OSError as exc:
            if not args.redact:
                raise
            print(f"Environment check stopped: {type(exc).__name__} [details redacted]")
            return 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
