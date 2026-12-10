"""Unit tests for GTX / RTX hardware tier detection, safe runtime flags, and download planner."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from Engine import config, downloader
from Engine.downloader import (
    plan_downloads,
    select_llama_release_assets,
    select_llama_release_from_list,
)
from Engine.hardware import (
    HARDWARE_PROFILES,
    GpuInfo,
    get_profile,
    recommend_profile,
    recommend_torch_cuda_tag,
    resolve_runtime_flags,
)


@pytest.mark.parametrize(
    ("gpu", "expected_profile", "expected_dtype", "expected_whisper", "expected_fa", "expected_torch", "expected_llama"),
    [
        (GpuInfo("NVIDIA GeForce GTX 1060 6GB", 6144, 6, 1, True), "gtx-low", "float32", "int8", False, "cu124", "vulkan"),
        (GpuInfo("NVIDIA GeForce GTX 1660 SUPER", 6144, 7, 5, True), "gtx-low", "float32", "int8", False, "cu124", "vulkan"),
        (GpuInfo("NVIDIA GeForce GTX 1080 Ti", 11264, 6, 1, True), "gtx-8gb", "float32", "int8", False, "cu124", "vulkan"),
        (GpuInfo("NVIDIA GeForce RTX 2060 SUPER", 8192, 7, 5, True), "rtx-mid", "float16", "float16", False, "cu124", "cuda"),
        (GpuInfo("NVIDIA GeForce RTX 3060", 12288, 8, 6, True), "rtx-mid", "float16", "int8_float16", True, "cu124", "cuda"),
        (GpuInfo("NVIDIA GeForce RTX 5060 Ti", 8192, 12, 0, True), "rtx-mid", "float16", "int8_float16", True, "cu128", "cuda"),
        (GpuInfo("NVIDIA GeForce RTX 5070", 12288, 12, 0, True), "rtx-mid", "float16", "int8_float16", True, "cu128", "cuda"),
        (GpuInfo("NVIDIA GeForce RTX 5070 Ti", 16303, 12, 0, True), "rtx-high", "bfloat16", "float16", True, "cu128", "cuda"),
        (GpuInfo("CPU / Unknown GPU", 0, 0, 0, False), "gtx-low", "float32", "int8", False, "cpu", "cpu"),
    ],
)
def test_recommend_profile_and_runtime_flags(
    gpu: GpuInfo,
    expected_profile: str,
    expected_dtype: str,
    expected_whisper: str,
    expected_fa: bool,
    expected_torch: str,
    expected_llama: str,
) -> None:
    prof = recommend_profile(gpu)
    assert prof.id == expected_profile
    flags = resolve_runtime_flags(prof, gpu)
    assert flags["torch_dtype"] == expected_dtype
    assert flags["whisper_compute_type"] == expected_whisper
    assert flags["flash_attn"] is expected_fa
    assert flags["device"] == ("cuda" if gpu.available else "cpu")
    assert flags["torch_cuda_tag"] == expected_torch
    assert flags["llama_backend"] == expected_llama
    assert recommend_torch_cuda_tag(prof, gpu) == expected_torch


def test_get_profile_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unknown hardware profile"):
        get_profile("rtx-9999")


def test_plan_downloads_gtx_vs_rtx_cpu_and_backend_switch() -> None:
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

    cpu_gpu = GpuInfo("CPU / Unknown GPU", 0, 0, 0, False)
    cpu_plan = plan_downloads(HARDWARE_PROFILES["gtx-low"], include_offline=False, gpu=cpu_gpu)
    assert cpu_plan["llama_backend"] == "cpu"

    switched = plan_downloads(
        HARDWARE_PROFILES["rtx-mid"],
        include_offline=False,
        installed_llama_backend="vulkan",
    )
    assert switched["llama_backend_changed"] is True
    assert switched["need_llama_server"] is True


def test_lite_profile_uses_cpu_and_only_plans_whisper_small(monkeypatch, tmp_path) -> None:
    gpu = GpuInfo("NVIDIA GeForce RTX 4060", 8192, 8, 9, True)
    monkeypatch.delenv("SUB_PROFILE", raising=False)
    monkeypatch.setattr(config, "load_local_config", lambda: {"profile": "lite"})
    monkeypatch.setattr(downloader, "FFMPEG", tmp_path / "ffmpeg.exe")
    profile = config.get_active_profile()
    assert profile.id == "lite"
    flags = config.resolve_profile_flags(profile, gpu)
    assert (flags["device"], flags["whisper_compute_type"], flags["torch_cuda_tag"]) == ("cpu", "int8", "cpu")
    plan = plan_downloads(profile, gpu=gpu, installed_llama_backend="cuda")
    assert plan["need_ffmpeg"]
    assert [item["id"] for item in plan["asr_models"]] == ["whisper-small"]
    assert not plan["need_llama_server"] and not plan["llama_backend_changed"]
    assert plan["llm_models"] == []


def test_no_llm_flag_preserves_asr_plan_and_passes_self_check(monkeypatch, tmp_path, capsys) -> None:
    ffmpeg = tmp_path / "ffmpeg.exe"
    ffmpeg.touch()
    monkeypatch.setattr(config, "FFMPEG", ffmpeg)
    monkeypatch.setattr(config, "LLAMA_SERVER", tmp_path / "llama-server.exe")
    monkeypatch.setattr(config, "configure_env", lambda: None)
    monkeypatch.setattr(config, "register_cuda_dlls", lambda: None)
    monkeypatch.setattr(config, "detect_gpu_info", lambda: GpuInfo("CPU", 0, 0, 0, False))
    monkeypatch.setattr(config, "__import__", lambda pkg: None, raising=False)
    monkeypatch.setattr(config, "has_asr_model", lambda model: model == "whisper-small")
    monkeypatch.setattr(config, "has_llm_model", lambda _: pytest.fail("Unexpected GGUF check"))

    def version(args, **_kwargs):
        assert args == [str(ffmpeg), "-version"]
        return SimpleNamespace(returncode=0, stdout="ffmpeg version test")

    monkeypatch.setattr(config.subprocess, "run", version)
    profile = HARDWARE_PROFILES["gtx-low"]
    plan = plan_downloads(profile, include_offline=False, no_llm=True)
    assert [item["id"] for item in plan["asr_models"]] == ["whisper-small"]
    assert plan["llm_models"] == [] and not plan["need_llama_server"]
    assert config.run_checks("gtx-low", live_only=True, no_llm=True) == 0
    assert "ALL CHECKS PASSED." in capsys.readouterr().out
    monkeypatch.setattr(config, "has_asr_model", lambda _: False)
    assert config.run_checks("lite", no_llm=True) == 1
    assert "ASR model missing" in capsys.readouterr().out


def test_select_llama_release_assets_and_prerelease_list_scan() -> None:
    fake_assets = [
        {"name": "llama-b13026-bin-win-vulkan-x64.zip", "browser_download_url": "https://example.test/vulkan.zip"},
        {"name": "llama-b13026-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.test/cuda124.zip"},
        {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.test/cudart124.zip"},
        {"name": "llama-b13026-bin-win-cuda-13.5-x64.zip", "browser_download_url": "https://example.test/cuda135.zip"},
        {"name": "cudart-llama-bin-win-cuda-13.5-x64.zip", "browser_download_url": "https://example.test/cudart135.zip"},
        {"name": "llama-b13026-bin-win-cpu-x64.zip", "browser_download_url": "https://example.test/cpu.zip"},
    ]
    assert select_llama_release_assets(fake_assets, "vulkan") == ["https://example.test/vulkan.zip"]
    assert select_llama_release_assets(fake_assets, "cpu") == ["https://example.test/cpu.zip"]
    assert select_llama_release_assets(fake_assets, "cuda") == [
        "https://example.test/cuda124.zip",
        "https://example.test/cudart124.zip",
    ]

    # When 12.4 is absent, fallback must match the same CUDA version for both main & cudart archives.
    cuda13_only = [a for a in fake_assets if "12.4" not in a["name"]]
    assert select_llama_release_assets(cuda13_only, "cuda") == [
        "https://example.test/cuda135.zip",
        "https://example.test/cudart135.zip",
    ]

    # Rolling prerelease scan skips empty non-prerelease tags (like v1.1.1) and draft releases.
    releases = [
        {"tag_name": "v1.1.1", "prerelease": False, "draft": False, "assets": []},
        {"tag_name": "b13099", "prerelease": True, "draft": True, "assets": fake_assets},
        {"tag_name": "b13026", "prerelease": True, "draft": False, "assets": fake_assets},
    ]
    tag_cuda, urls_cuda = select_llama_release_from_list(releases, "cuda")
    assert tag_cuda == "b13026"
    assert urls_cuda == ["https://example.test/cuda124.zip", "https://example.test/cudart124.zip"]
    tag_vk, urls_vk = select_llama_release_from_list(releases, "vulkan")
    assert tag_vk == "b13026"
    assert urls_vk == ["https://example.test/vulkan.zip"]
