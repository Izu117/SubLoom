"""Unit tests for GTX / RTX hardware tier detection, safe runtime flags, and download planner."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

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


@pytest.mark.parametrize(
    ("recorded", "installed", "exit_code"),
    [("cpu", "cpu", 0), ("vulkan", "vulkan", 0), ("cpu", "vulkan", 1), ("vulkan", "cpu", 1)],
)
def test_config_check_verifies_recorded_llama_fallback(monkeypatch, tmp_path, capsys, recorded, installed, exit_code) -> None:
    ffmpeg = tmp_path / "ffmpeg.exe"
    llama = tmp_path / "llama-server.exe"
    for path in (ffmpeg, llama, tmp_path / f"ggml-{installed}.dll"):
        path.touch()
    monkeypatch.setattr(config, "FFMPEG", ffmpeg)
    monkeypatch.setattr(config, "LLAMA_SERVER", llama)
    monkeypatch.setattr(config, "configure_env", lambda: None)
    monkeypatch.setattr(config, "register_cuda_dlls", lambda: None)
    monkeypatch.setattr(config, "detect_gpu_info", lambda: GpuInfo("RTX 4060", 8192, 8, 9, True))
    monkeypatch.setattr(config, "load_local_config", lambda: {"llama_backend": recorded})
    monkeypatch.setattr(config, "__import__", lambda pkg: None, raising=False)
    monkeypatch.setattr(
        config.subprocess, "run",
        lambda args, **_: SimpleNamespace(returncode=0, stdout=f"version info from {args[0]}", stderr=""),
    )
    monkeypatch.setattr(
        sys, "argv", ["config", "--check", "--profile", "rtx-mid", "--skip-models", "--redact"]
    )

    assert config.main() == exit_code
    output = capsys.readouterr().out
    assert str(tmp_path) not in output and sys.executable not in output
    if exit_code == 0:
        assert f"WARNING: llama-server backend fallback to {recorded} (profile prefers cuda)." in output
        assert "ALL CHECKS PASSED." in output
    else:
        assert "llama-server backend mismatch with config.local.json" in output


def test_config_check_redacts_missing_asset_and_import_details(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(config, "FFMPEG", tmp_path / "ffmpeg.exe")
    monkeypatch.setattr(config, "configure_env", lambda: None)
    monkeypatch.setattr(config, "register_cuda_dlls", lambda: None)
    monkeypatch.setattr(config, "detect_gpu_info", lambda: GpuInfo("CPU", 0, 0, 0, False))

    def broken_import(pkg):
        raise ImportError(f"Broken import of {pkg} at {tmp_path}")

    monkeypatch.setattr(config, "__import__", broken_import, raising=False)
    assert config.run_checks("lite", skip_models=True) == 1
    assert str(tmp_path) in capsys.readouterr().out
    assert config.run_checks("lite", skip_models=True, redact=True) == 1
    output = capsys.readouterr().out
    assert str(tmp_path) not in output and sys.executable not in output
    assert "Missing/broken package torch: ImportError" in output
    assert "ffmpeg missing" in output

    def fail_setup():
        raise OSError(f"Cannot open {tmp_path}")

    monkeypatch.setattr(config, "configure_env", fail_setup)
    monkeypatch.setattr(sys, "argv", ["config", "--check", "--redact"])
    assert config.main() == 1
    output = capsys.readouterr().out
    assert str(tmp_path) not in output
    assert "Environment check stopped: OSError" in output


@pytest.mark.parametrize(("requested", "actual"), [("cuda", "vulkan"), ("vulkan", "cpu")])
def test_select_llama_release_reports_fallback_backend(requested, actual) -> None:
    url = f"https://example.test/{actual}.zip"
    assets = [{"name": f"llama-test-bin-win-{actual}-x64.zip", "browser_download_url": url}]
    assert downloader.select_llama_release_assets_with_backend(assets, requested) == (actual, [url])


@pytest.fixture
def downloader_install(monkeypatch, tmp_path):
    install = tmp_path / "llama"
    install.mkdir()
    server = install / "llama-server.exe"
    server.write_bytes(b"previous server")
    (install / "ggml-vulkan.dll").write_bytes(b"previous backend")
    (install / "notes.txt").write_text("keep", encoding="utf-8")
    ffmpeg = tmp_path / "ffmpeg.exe"
    ffmpeg.touch()
    config_file = tmp_path / "config.local.json"
    config_file.write_text('{"profile": "gtx-low", "llama_backend": "vulkan", "keep": true}\n', encoding="utf-8")
    monkeypatch.setattr(config, "LOCAL_CONFIG_PATH", config_file)
    monkeypatch.setattr(downloader, "LOCAL_CONFIG_PATH", config_file)
    monkeypatch.setattr(downloader, "LLAMA_DIR", install)
    monkeypatch.setattr(downloader, "LLAMA_SERVER", server)
    monkeypatch.setattr(downloader, "FFMPEG", ffmpeg)
    monkeypatch.setattr(downloader, "detect_gpu_info", lambda: GpuInfo("RTX 4060", 8192, 8, 9, True))
    monkeypatch.setattr(sys, "argv", ["downloader", "--profile", "rtx-mid"])

    cpu_asset = {"name": "llama-test-bin-win-cpu-x64.zip", "browser_download_url": "https://example.test/cpu.zip"}
    releases = [{"tag_name": "test", "assets": [cpu_asset]}]
    monkeypatch.setattr(downloader, "urlopen", lambda *_args, **_kwargs: BytesIO(json.dumps(releases).encode()))

    def fetch(url, dest):
        assert url == cpu_asset["browser_download_url"]
        with zipfile.ZipFile(dest, "w") as archive:
            archive.writestr("bin/llama-server.exe", b"new CPU server")
            archive.writestr("bin/ggml-cpu.dll", b"new backend")

    monkeypatch.setattr(downloader, "_download_file", fetch)
    monkeypatch.setattr(downloader, "download_models", lambda _plan: None)
    monkeypatch.setattr(downloader.subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(returncode=0))
    return server, config_file


def test_downloader_does_not_mislabel_cpu_as_cuda(monkeypatch, downloader_install) -> None:
    server, config_file = downloader_install
    old_config = config_file.read_bytes()

    def models(plan):
        assert plan["llama_backend"] == "cuda"
        assert config_file.read_bytes() == old_config
        assert server.read_bytes() == b"previous server"

    monkeypatch.setattr(downloader, "download_models", models)
    assert downloader.main() == 0
    assert json.loads(config_file.read_bytes()) == {"profile": "rtx-mid", "llama_backend": "cpu", "keep": True}
    assert server.read_bytes() == b"new CPU server"
    assert {file.name for file in server.parent.iterdir()} == {server.name, "ggml-cpu.dll", "notes.txt"}


def test_downloader_replaces_mislabeled_cuda_install(downloader_install) -> None:
    server, config_file = downloader_install
    config_file.write_text('{"profile": "rtx-mid", "llama_backend": "cuda", "keep": true}\n', encoding="utf-8")
    (server.parent / "ggml-vulkan.dll").unlink()
    (server.parent / "ggml-cpu-haswell.dll").touch()

    assert downloader.main() == 0
    assert server.read_bytes() == b"new CPU server"
    assert json.loads(config_file.read_bytes()) == {"profile": "rtx-mid", "llama_backend": "cpu", "keep": True}
    assert not (server.parent / "ggml-cpu-haswell.dll").exists()


@pytest.mark.parametrize("failure", ["nonzero", "os-error"])
def test_downloader_staged_version_failure_preserves_install_and_config(monkeypatch, downloader_install, failure) -> None:
    server, config_file = downloader_install
    old_config = config_file.read_bytes()
    old_install = {file.name: file.read_bytes() for file in server.parent.iterdir()}
    checked = []

    def verify(command, *, cwd, capture_output, timeout):
        staged = cwd / server.name
        assert cwd != server.parent
        assert command == [str(staged), "--version"]
        assert staged.read_bytes() == b"new CPU server"
        assert (cwd / "ggml-cpu.dll").is_file()
        assert capture_output and timeout == 10
        assert server.read_bytes() == old_install[server.name]
        assert config_file.read_bytes() == old_config
        checked.append(staged)
        if failure == "os-error":
            raise OSError("missing DLL")
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(downloader.subprocess, "run", verify)
    with pytest.raises(RuntimeError, match="Staged llama-server --version"):
        downloader.main()
    assert len(checked) == 1
    assert config_file.read_bytes() == old_config
    assert {file.name: file.read_bytes() for file in server.parent.iterdir()} == old_install


@pytest.mark.parametrize("failure", ["models", "archive", "swap", "config"])
def test_downloader_failure_preserves_previous_install(monkeypatch, downloader_install, failure) -> None:
    server, config_file = downloader_install
    old_config = config_file.read_bytes()
    old_install = {file.name: file.read_bytes() for file in server.parent.iterdir()}

    def fail(*_args):
        raise OSError("simulated failure")

    if failure == "config":
        replace = Path.replace

        def fail_commit(path, target):
            if target == config_file:
                fail()
            return replace(path, target)

        monkeypatch.setattr(Path, "replace", fail_commit)
    elif failure == "swap":
        rename = Path.rename

        def fail_install(path, target):
            if path.name == "stage":
                fail()
            return rename(path, target)

        monkeypatch.setattr(Path, "rename", fail_install)
    else:
        target = {"models": "download_models", "archive": "_download_file"}[failure]
        monkeypatch.setattr(downloader, target, fail)

    with pytest.raises(OSError, match="simulated failure"):
        downloader.main()
    assert config_file.read_bytes() == old_config
    assert {file.name: file.read_bytes() for file in server.parent.iterdir()} == old_install
