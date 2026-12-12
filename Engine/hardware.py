"""GPU detection and GTX / RTX hardware tier profiles (safe dtypes, flash-attn, and model routing)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
import subprocess
from typing import Any


@dataclass(frozen=True)
class GpuInfo:
    name: str
    vram_mb: int
    compute_major: int
    compute_minor: int
    available: bool

    @property
    def vram_gib(self) -> float:
        return round(self.vram_mb / 1024.0, 2) if self.vram_mb > 0 else 0.0

    @property
    def sm(self) -> int:
        return self.compute_major * 10 + self.compute_minor

    @property
    def supports_bf16(self) -> bool:
        return self.available and self.sm >= 80

    @property
    def supports_flash_attn(self) -> bool:
        return self.available and self.sm >= 80

    @property
    def is_gtx_pascal_or_turing(self) -> bool:
        return self.available and (self.sm < 75 or "GTX" in self.name.upper())


@dataclass(frozen=True)
class HardwareProfile:
    id: str
    label: str
    summary: str
    torch_cuda_tag: str  # cu121 | cu124 | cu128
    llama_backend: str  # vulkan | cuda
    flash_attn: bool
    asr_dtype: str  # int8 | float16 | bfloat16 | float32
    live_asr: str
    offline_asr: str
    use_aligner: bool
    live_llm_id: str
    offline_llm_id: str
    live_ctx_size: int
    offline_ctx_size: int
    batch_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "gtx-low": HardwareProfile(
        id="gtx-low",
        label="GTX 4–6 GB (GTX 1050 Ti / 1060 / 1650 / 1660 / Super)",
        summary="CTranslate2 Whisper int8 + Vulkan llama-server + Qwen2.5-3B Q4_K_M (no bf16/flash-attn hazard)",
        torch_cuda_tag="cu124",
        llama_backend="vulkan",
        flash_attn=False,
        asr_dtype="int8",
        live_asr="whisper-small",
        offline_asr="whisper-medium",
        use_aligner=False,
        live_llm_id="qwen2.5-3b",
        offline_llm_id="qwen2.5-3b",
        live_ctx_size=1536,
        offline_ctx_size=4096,
        batch_size=8,
    ),
    "gtx-8gb": HardwareProfile(
        id="gtx-8gb",
        label="GTX 8–11 GB (GTX 1070 / 1080 / 1080 Ti)",
        summary="CTranslate2 Whisper int8 (medium/large-v3) + Vulkan llama-server + Qwen2.5-7B Q4_K_M",
        torch_cuda_tag="cu124",
        llama_backend="vulkan",
        flash_attn=False,
        asr_dtype="int8",
        live_asr="whisper-medium",
        offline_asr="whisper-large-v3",
        use_aligner=False,
        live_llm_id="qwen2.5-7b",
        offline_llm_id="qwen2.5-7b",
        live_ctx_size=2048,
        offline_ctx_size=6144,
        batch_size=10,
    ),
    "rtx-mid": HardwareProfile(
        id="rtx-mid",
        label="RTX 8–12 GB (RTX 2060 / 3060 / 3070 / 4060 / 4070)",
        summary="Qwen3-ASR (0.6B live / 1.7B offline) + CUDA llama-server + HY-MT1.5-7B / Qwen2.5-7B Q4_K_M",
        torch_cuda_tag="cu124",
        llama_backend="cuda",
        flash_attn=True,
        asr_dtype="float16",
        live_asr="qwen3-0.6b",
        offline_asr="qwen3-1.7b",
        use_aligner=True,
        live_llm_id="hy-mt-7b",
        offline_llm_id="qwen2.5-7b",
        live_ctx_size=2048,
        offline_ctx_size=8192,
        batch_size=12,
    ),
    "rtx-high": HardwareProfile(
        id="rtx-high",
        label="RTX 16+ GB (RTX 4080 / 4090 / 5070 Ti / 5080 / 5090)",
        summary="Qwen3-ASR (bf16) + ForcedAligner + CUDA llama-server (HY-MT1.5-7B live / Qwen2.5-14B offline)",
        torch_cuda_tag="cu128",
        llama_backend="cuda",
        flash_attn=True,
        asr_dtype="bfloat16",
        live_asr="qwen3-0.6b",
        offline_asr="qwen3-1.7b",
        use_aligner=True,
        live_llm_id="hy-mt-7b",
        offline_llm_id="qwen2.5-14b",
        live_ctx_size=2048,
        offline_ctx_size=8192,
        batch_size=12,
    ),
}


def detect_gpu_info() -> GpuInfo:
    """Detect NVIDIA GPU model, VRAM, and compute capability via nvidia-smi (no torch import)."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            name = parts[0]
            vram_mb = int(float(parts[1])) if len(parts) > 1 else 0
            major, minor = 0, 0
            if len(parts) > 2:
                m = re.match(r"(\d+)\.(\d+)", parts[2])
                if m:
                    major, minor = int(m.group(1)), int(m.group(2))
            return GpuInfo(name=name, vram_mb=vram_mb, compute_major=major, compute_minor=minor, available=True)
    except Exception:
        pass
    return GpuInfo(name="CPU / Unknown GPU", vram_mb=0, compute_major=0, compute_minor=0, available=False)


def recommend_profile(gpu: GpuInfo | None = None) -> HardwareProfile:
    """Select the safest high-performance profile for the detected GTX or RTX GPU."""
    info = gpu or detect_gpu_info()
    if not info.available:
        return HARDWARE_PROFILES["gtx-low"]

    is_rtx = "RTX" in info.name.upper() or info.supports_bf16
    vram_gb = info.vram_mb / 1024.0

    if is_rtx and not info.is_gtx_pascal_or_turing:
        if vram_gb >= 14.5:
            return HARDWARE_PROFILES["rtx-high"]
        if vram_gb >= 7.5:
            return HARDWARE_PROFILES["rtx-mid"]
        return HARDWARE_PROFILES["gtx-low"]

    if vram_gb >= 7.5:
        return HARDWARE_PROFILES["gtx-8gb"]
    return HARDWARE_PROFILES["gtx-low"]


def recommend_torch_cuda_tag(profile: HardwareProfile, gpu: GpuInfo | None = None) -> str:
    """Choose the safe PyTorch wheel index tag ('cpu' | 'cu124' | 'cu128') for the GPU."""
    info = gpu or detect_gpu_info()
    if not info.available:
        return "cpu"
    # Pascal (GTX 10xx, sm_61) was dropped by cu128 -> must stay on cu124.
    if 0 < info.sm < 75:
        return "cu124"
    # Blackwell (RTX 50xx, sm_120) requires cu128 even on 8-12 GB cards (rtx-mid).
    if info.sm >= 120 or profile.id == "rtx-high":
        return "cu128"
    return "cu124"


def resolve_runtime_flags(profile: HardwareProfile, gpu: GpuInfo | None = None) -> dict[str, Any]:
    """Compute runtime-safe torch dtype, faster-whisper compute_type, flash-attn, and llama backend."""
    info = gpu or detect_gpu_info()
    if not info.available:
        return {
            "device": "cpu",
            "torch_dtype": "float32",
            "whisper_compute_type": "int8",
            "flash_attn": False,
            "llama_backend": "cpu",
            "torch_cuda_tag": "cpu",
        }

    # GTX 10xx (sm_61) & GTX 16xx (sm_75 without Tensor Core) must NEVER run bf16 or flash-attn.
    if info.is_gtx_pascal_or_turing or profile.id.startswith("gtx"):
        return {
            "device": "cuda",
            "torch_dtype": "float32",
            "whisper_compute_type": "int8",
            "flash_attn": False,
            "llama_backend": profile.llama_backend,
            "torch_cuda_tag": recommend_torch_cuda_tag(profile, info),
        }

    # RTX 20xx (sm_75): supports fp16 Tensor Cores, but NOT native bf16 or modern flash-attn
    if not info.supports_bf16:
        return {
            "device": "cuda",
            "torch_dtype": "float16",
            "whisper_compute_type": "float16",
            "flash_attn": False,
            "llama_backend": profile.llama_backend,
            "torch_cuda_tag": recommend_torch_cuda_tag(profile, info),
        }

    # RTX 30xx / 40xx / 50xx (sm >= 80): full bf16 + flash-attn
    return {
        "device": "cuda",
        "torch_dtype": "bfloat16" if profile.asr_dtype == "bfloat16" else "float16",
        "whisper_compute_type": "int8_float16" if profile.id == "rtx-mid" else "float16",
        "flash_attn": bool(profile.flash_attn and info.supports_flash_attn),
        "llama_backend": profile.llama_backend,
        "torch_cuda_tag": recommend_torch_cuda_tag(profile, info),
    }


def get_profile(name: str | None = None, gpu: GpuInfo | None = None) -> HardwareProfile:
    """Return an explicit profile by id, or auto-recommend based on detected GPU."""
    key = (name or "auto").strip().lower()
    if key == "auto":
        return recommend_profile(gpu)
    if key not in HARDWARE_PROFILES:
        raise ValueError(f"Unknown hardware profile: {name!r}. Valid: auto, {', '.join(HARDWARE_PROFILES)}")
    return HARDWARE_PROFILES[key]
