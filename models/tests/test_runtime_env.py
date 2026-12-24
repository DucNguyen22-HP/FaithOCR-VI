"""Unit tests for cross-platform OS and hardware helpers in models.runtime_env."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from models import runtime_env


def test_detect_os_environment_windows() -> None:
    with patch.object(runtime_env.sys, "platform", "win32"), patch.object(
        runtime_env.os, "name", "nt"
    ):
        assert runtime_env.detect_os_environment() == "windows"


def test_detect_os_environment_macos() -> None:
    with patch.object(runtime_env.sys, "platform", "darwin"), patch.object(
        runtime_env.os, "name", "posix"
    ):
        assert runtime_env.detect_os_environment() == "macos"


def test_detect_os_environment_wsl_by_release() -> None:
    with patch.object(runtime_env.sys, "platform", "linux"), patch.object(
        runtime_env.os, "name", "posix"
    ), patch.object(
        runtime_env.platform, "release", return_value="6.18.58-microsoft-standard-WSL2"
    ):
        assert runtime_env.detect_os_environment() == "wsl"


def test_detect_os_environment_native_linux(tmp_path) -> None:
    fake_proc = tmp_path / "version"
    fake_proc.write_text("Linux version 6.8.0-generic", encoding="utf-8")
    with patch.object(runtime_env.sys, "platform", "linux"), patch.object(
        runtime_env.os, "name", "posix"
    ), patch.object(
        runtime_env.platform, "release", return_value="6.8.0-generic"
    ), patch.dict(
        os.environ, {}, clear=False
    ), patch.object(
        runtime_env.os.path, "isdir", return_value=False
    ), patch.object(
        runtime_env, "Path", return_value=fake_proc
    ):
        os.environ.pop("WSL_DISTRO_NAME", None)
        assert runtime_env.detect_os_environment() == "linux"


def test_recommend_hf_load_config_cuda_8gb_auto_4bit() -> None:
    hw = {
        "os_env": "wsl",
        "device": "cuda",
        "gpu_count": 1,
        "vram_total_gib": 8.0,
        "bf16_supported": True,
        "bitsandbytes_available": True,
        "accelerate_available": True,
    }
    cfg = runtime_env.recommend_hf_load_config(hw)
    assert cfg == {
        "device": "cuda",
        "dtype_name": "bfloat16",
        "use_4bit": True,
        "device_map": {"": 0},
    }


def test_recommend_hf_load_config_cuda_turing_no_bf16() -> None:
    hw = {
        "os_env": "windows",
        "device": "cuda",
        "gpu_count": 1,
        "vram_total_gib": 12.0,
        "bf16_supported": False,
        "bitsandbytes_available": True,
        "accelerate_available": True,
    }
    cfg = runtime_env.recommend_hf_load_config(hw)
    assert cfg["dtype_name"] == "float16"
    assert cfg["use_4bit"] is True
    assert cfg["device_map"] == {"": 0}


def test_recommend_hf_load_config_cuda_24gb_multi_gpu() -> None:
    hw = {
        "os_env": "linux",
        "device": "cuda",
        "gpu_count": 2,
        "vram_total_gib": 24.0,
        "bf16_supported": True,
        "bitsandbytes_available": True,
        "accelerate_available": True,
    }
    cfg = runtime_env.recommend_hf_load_config(hw)
    assert cfg["use_4bit"] is False
    assert cfg["device_map"] == "auto"


def test_recommend_hf_load_config_cpu_and_mps() -> None:
    cpu_hw = {
        "device": "cpu",
        "bitsandbytes_available": False,
        "accelerate_available": False,
    }
    assert runtime_env.recommend_hf_load_config(cpu_hw) == {
        "device": "cpu",
        "dtype_name": "float32",
        "use_4bit": False,
        "device_map": None,
    }
    with pytest.raises(RuntimeError):
        runtime_env.recommend_hf_load_config(cpu_hw, load_in_4bit=True)

    mps_hw = {
        "device": "mps",
        "bitsandbytes_available": False,
        "accelerate_available": True,
    }
    assert runtime_env.recommend_hf_load_config(mps_hw) == {
        "device": "mps",
        "dtype_name": "float16",
        "use_4bit": False,
        "device_map": None,
    }


def test_ensure_runtime_env_idempotent_and_temp_cache(tmp_path) -> None:
    with patch.object(runtime_env.os, "access", return_value=False), patch.object(
        runtime_env.tempfile, "gettempdir", return_value=str(tmp_path)
    ), patch.dict(os.environ, {}, clear=False):
        os.environ.pop("MPLCONFIGDIR", None)
        env1 = runtime_env.ensure_runtime_env(force=True)
        env2 = runtime_env.ensure_runtime_env()
        assert env1 == env2
        assert os.environ["MPLCONFIGDIR"].startswith(str(tmp_path))
