"""Unit tests for GTX / RTX hardware tier detection, safe runtime flags, and download planner."""

from __future__ import annotations

import pytest

from Engine.downloader import plan_downloads, select_llama_release_assets
from Engine.hardware import HARDWARE_PROFILES, GpuInfo, get_profile, recommend_profile, resolve_runtime_flags


@pytest.mark.parametrize(
    ("gpu", "expected_profile", "expected_dtype", "expected_whisper", "expected_fa"),
    [
        (GpuInfo("NVIDIA GeForce GTX 1060 6GB", 6144, 6, 1, True), "gtx-low", "float32", "int8", False),
        (GpuInfo("NVIDIA GeForce GTX 1660 SUPER", 6144, 7, 5, True), "gtx-low", "float32", "int8", False),
        (GpuInfo("NVIDIA GeForce GTX 1080 Ti", 11264, 6, 1, True), "gtx-8gb", "float32", "int8", False),
        (GpuInfo("NVIDIA GeForce RTX 2060 SUPER", 8192, 7, 5, True), "rtx-mid", "float16", "float16", False),
        (GpuInfo("NVIDIA GeForce RTX 3060", 12288, 8, 6, True), "rtx-mid", "float16", "int8_float16", True),
        (GpuInfo("NVIDIA GeForce RTX 5070 Ti", 16303, 12, 0, True), "rtx-high", "bfloat16", "float16", True),
        (GpuInfo("CPU / Unknown GPU", 0, 0, 0, False), "gtx-low", "float32", "int8", False),
    ],
)
def test_recommend_profile_and_runtime_flags(
    gpu: GpuInfo,
    expected_profile: str,
    expected_dtype: str,
    expected_whisper: str,
    expected_fa: bool,
) -> None:
    prof = recommend_profile(gpu)
    assert prof.id == expected_profile
    flags = resolve_runtime_flags(prof, gpu)
    assert flags["torch_dtype"] == expected_dtype
    assert flags["whisper_compute_type"] == expected_whisper
    assert flags["flash_attn"] is expected_fa
    assert flags["device"] == ("cuda" if gpu.available else "cpu")


def test_get_profile_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unknown hardware profile"):
        get_profile("rtx-9999")


def test_plan_downloads_gtx_vs_rtx_and_live_only() -> None:
    gtx_plan = plan_downloads(HARDWARE_PROFILES["gtx-low"], include_offline=True)
    assert gtx_plan["llama_backend"] == "vulkan"
    assert [m["id"] for m in gtx_plan["asr_models"]] == ["whisper-small", "whisper-medium"]
    assert [m["id"] for m in gtx_plan["llm_models"]] == ["qwen2.5-3b"]

    rtx_full = plan_downloads(HARDWARE_PROFILES["rtx-high"], include_offline=True)
    assert rtx_full["llama_backend"] == "cuda"
    assert [m["id"] for m in rtx_full["asr_models"]] == ["qwen3-0.6b", "qwen3-1.7b", "qwen3-aligner"]
    assert [m["id"] for m in rtx_full["llm_models"]] == ["hy-mt-7b", "qwen2.5-14b"]

    rtx_live_only = plan_downloads(HARDWARE_PROFILES["rtx-high"], include_offline=False)
    assert [m["id"] for m in rtx_live_only["asr_models"]] == ["qwen3-0.6b"]
    assert [m["id"] for m in rtx_live_only["llm_models"]] == ["hy-mt-7b"]


def test_select_llama_release_assets_vulkan_and_cuda() -> None:
    fake_assets = [
        {"name": "llama-b5000-bin-win-vulkan-x64.zip", "browser_download_url": "https://example.test/vulkan.zip"},
        {"name": "llama-b5000-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.test/cuda.zip"},
        {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.test/cudart.zip"},
        {"name": "llama-b5000-bin-win-cpu-x64.zip", "browser_download_url": "https://example.test/cpu.zip"},
    ]
    assert select_llama_release_assets(fake_assets, "vulkan") == ["https://example.test/vulkan.zip"]
    assert select_llama_release_assets(fake_assets, "cuda") == [
        "https://example.test/cuda.zip",
        "https://example.test/cudart.zip",
    ]
