"""Cross-platform OS and hardware runtime helpers for FaithOCR-VI.

Uses only the Python standard library at import time so it can safely bootstrap
CUDA/driver paths and writable cache directories on Windows, native Linux, WSL2,
and macOS *before* importing ``torch``, ``bitsandbytes``, ``transformers``, or
``vllm``.
"""

from __future__ import annotations

import ctypes
import glob
import importlib.util
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, Literal, Sequence

logger = logging.getLogger(__name__)

OSEnv = Literal["windows", "wsl", "linux", "macos", "other"]

_REPO_ROOT = Path(__file__).resolve().parent.parent
_RUNTIME_INITIALIZED = False


def detect_os_environment() -> OSEnv:
    """Detect whether the current process runs on Windows, WSL, Linux, or macOS."""
    if sys.platform == "win32" or os.name == "nt":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    if sys.platform.startswith("linux"):
        release = platform.release().lower()
        if "microsoft" in release or "wsl" in release:
            return "wsl"
        if os.environ.get("WSL_DISTRO_NAME"):
            return "wsl"
        if os.path.isdir("/usr/lib/wsl"):
            return "wsl"
        try:
            proc_ver = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
            if "microsoft" in proc_ver or "wsl" in proc_ver:
                return "wsl"
        except OSError:
            pass
        return "linux"
    return "other"


def _prepend_env_path(env_key: str, entries: Sequence[str], *, sep: str) -> None:
    """Prepend existing directory entries to a PATH-like environment variable."""
    current = os.environ.get(env_key, "")
    parts = [p for p in current.split(sep) if p]
    changed = False
    for entry in reversed(entries):
        if entry and os.path.isdir(entry) and entry not in parts:
            parts.insert(0, entry)
            changed = True
    if changed:
        os.environ[env_key] = sep.join(parts)


def _configure_wsl_cuda() -> None:
    """Configure WSL2 CUDA driver library paths and preload PTX JIT compiler."""
    hits = sorted(glob.glob("/usr/lib/wsl/drivers/*/libnvidia-ptxjitcompiler.so.1"))
    lib_dirs: list[str] = []
    if hits:
        ptxjit_path = hits[0]
        driver_dir = os.path.dirname(ptxjit_path)
        lib_dirs.extend([driver_dir, "/usr/lib/wsl/lib"])
        _prepend_env_path("LD_LIBRARY_PATH", lib_dirs, sep=":")
        try:
            ctypes.CDLL(ptxjit_path, mode=ctypes.RTLD_GLOBAL)
        except OSError as exc:
            logger.warning("Failed to preload %s: %s", ptxjit_path, exc)
    elif os.path.isdir("/usr/lib/wsl/lib"):
        _prepend_env_path("LD_LIBRARY_PATH", ["/usr/lib/wsl/lib"], sep=":")

    _configure_unix_cuda_home()


def _configure_unix_cuda_home() -> None:
    """Locate CUDA toolkit on Linux/WSL when CUDA_HOME is unset."""
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if not cuda_home:
        candidates = sorted(glob.glob("/usr/local/cuda*"), reverse=True)
        for cuda_dir in ["/usr/local/cuda", *candidates]:
            nvcc_path = os.path.join(cuda_dir, "bin", "nvcc")
            if os.path.isfile(nvcc_path):
                cuda_home = cuda_dir
                os.environ["CUDA_HOME"] = cuda_dir
                break
    if cuda_home and os.path.isdir(cuda_home):
        _prepend_env_path("PATH", [os.path.join(cuda_home, "bin")], sep=":")
        _prepend_env_path("LD_LIBRARY_PATH", [os.path.join(cuda_home, "lib64")], sep=":")


def _configure_windows_cuda() -> None:
    """Locate CUDA toolkit on Windows and register DLL search directories."""
    cuda_home = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if not cuda_home:
        base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if base.is_dir():
            versions = sorted((p for p in base.glob("v*") if p.is_dir()), reverse=True)
            for ver in versions:
                if (ver / "bin" / "nvcc.exe").is_file() or (ver / "bin").is_dir():
                    cuda_home = str(ver)
                    os.environ.setdefault("CUDA_HOME", cuda_home)
                    break

    if cuda_home:
        bin_dir = os.path.join(cuda_home, "bin")
        if os.path.isdir(bin_dir):
            _prepend_env_path("PATH", [bin_dir], sep=os.pathsep)
            add_dll_dir = getattr(os, "add_dll_directory", None)
            if callable(add_dll_dir):
                try:
                    add_dll_dir(bin_dir)
                except OSError:
                    pass


def _configure_writable_caches() -> None:
    """Redirect cache directories to the OS temp dir when $HOME is not writable."""
    home_dir = os.path.expanduser("~")
    if home_dir and os.access(home_dir, os.W_OK):
        return
    cache_root = Path(tempfile.gettempdir()) / "faithocr_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    for env_key, sub in (
        ("XDG_CACHE_HOME", "xdg"),
        ("TRITON_CACHE_DIR", "triton"),
        ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"),
        ("VLLM_CACHE_ROOT", "vllm"),
        ("FLASHINFER_WORKSPACE_DIR", "flashinfer"),
        ("TILELANG_CACHE_DIR", "tilelang"),
        ("TILELANG_TMP_DIR", "tilelang_tmp"),
        ("MPLCONFIGDIR", "matplotlib"),
    ):
        target = cache_root / sub
        target.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(env_key, str(target))


def ensure_runtime_env(*, force: bool = False) -> OSEnv:
    """Configure OS-specific CUDA/DLL paths and cache directories (idempotent)."""
    global _RUNTIME_INITIALIZED
    os_env = detect_os_environment()
    if _RUNTIME_INITIALIZED and not force:
        return os_env

    venv_bin = os.path.dirname(os.path.abspath(sys.executable))
    if venv_bin:
        _prepend_env_path("PATH", [venv_bin], sep=os.pathsep)

    if os_env == "wsl":
        _configure_wsl_cuda()
    elif os_env == "linux":
        _configure_unix_cuda_home()
    elif os_env == "windows":
        _configure_windows_cuda()

    _configure_writable_caches()

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        module=r"torch\.jit\._script",
    )
    jit_warn_rule = "ignore::FutureWarning:torch.jit._script"
    existing_pw = os.environ.get("PYTHONWARNINGS", "")
    pw_parts = [part.strip() for part in existing_pw.split(",") if part.strip()]
    if jit_warn_rule not in pw_parts:
        pw_parts.append(jit_warn_rule)
        os.environ["PYTHONWARNINGS"] = ",".join(pw_parts)

    _RUNTIME_INITIALIZED = True
    return os_env


def _query_nvidia_smi() -> dict[str, Any] | None:
    """Query GPU properties via nvidia-smi if available on PATH."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.check_output(
            [
                exe,
                "--query-gpu=name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        name, free_mib, total_mib = [x.strip() for x in lines[0].split(",")]
        return {
            "gpu_name": name,
            "gpu_count": len(lines),
            "vram_free_gib": round(float(free_mib) / 1024.0, 3),
            "vram_total_gib": round(float(total_mib) / 1024.0, 3),
        }
    except Exception:
        return None


def detect_hardware_profile() -> dict[str, Any]:
    """Detect OS environment, compute device, VRAM, and quantization packages."""
    os_env = ensure_runtime_env()
    bnb_ok = importlib.util.find_spec("bitsandbytes") is not None
    accel_ok = importlib.util.find_spec("accelerate") is not None
    smi = _query_nvidia_smi()

    profile: dict[str, Any] = {
        "os_env": os_env,
        "device": "cpu",
        "gpu_name": smi["gpu_name"] if smi else None,
        "gpu_count": smi["gpu_count"] if smi else 0,
        "vram_total_gib": smi["vram_total_gib"] if smi else None,
        "vram_free_gib": smi["vram_free_gib"] if smi else None,
        "compute_capability": None,
        "bf16_supported": False,
        "bitsandbytes_available": bnb_ok,
        "accelerate_available": accel_ok,
    }

    if importlib.util.find_spec("torch") is None:
        return profile

    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            profile["device"] = "cuda"
            profile["gpu_name"] = props.name
            profile["gpu_count"] = torch.cuda.device_count()
            profile["vram_total_gib"] = round(total_b / (1024**3), 3)
            profile["vram_free_gib"] = round(free_b / (1024**3), 3)
            profile["compute_capability"] = f"{props.major}.{props.minor}"
            profile["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            profile["device"] = "mps"
    except Exception as exc:
        logger.debug("PyTorch device probe failed: %s", exc)

    return profile


def recommend_hf_load_config(
    hw: dict[str, Any],
    *,
    load_in_4bit: bool | None = None,
) -> dict[str, Any]:
    """Select dtype, 4-bit quantization, and device_map for HuggingFace models."""
    device = hw.get("device", "cpu")
    bnb_ok = bool(hw.get("bitsandbytes_available", False))
    accel_ok = bool(hw.get("accelerate_available", False))
    gpu_count = int(hw.get("gpu_count", 0) or 0)
    vram_total = hw.get("vram_total_gib")
    bf16_ok = bool(hw.get("bf16_supported", False))

    if device == "cuda":
        dtype_name = "bfloat16" if bf16_ok else "float16"
        if load_in_4bit is True:
            if not bnb_ok:
                raise RuntimeError(
                    "Requested 4-bit quantization, but 'bitsandbytes' is not installed. "
                    "Install with: pip install bitsandbytes accelerate"
                )
            use_4bit = True
        elif load_in_4bit is False:
            use_4bit = False
        else:
            # Auto-enable 4-bit on < 14 GiB VRAM GPUs when bitsandbytes is present
            use_4bit = bnb_ok and (vram_total is None or float(vram_total) < 14.0)

        if accel_ok:
            device_map: dict[str, int] | str | None = {"": 0} if gpu_count <= 1 else "auto"
        else:
            device_map = None

        return {
            "device": "cuda",
            "dtype_name": dtype_name,
            "use_4bit": use_4bit,
            "device_map": device_map,
        }

    if load_in_4bit is True:
        raise RuntimeError(
            f"4-bit bitsandbytes quantization requires CUDA (detected device={device!r})."
        )

    if device == "mps":
        return {
            "device": "mps",
            "dtype_name": "float16",
            "use_4bit": False,
            "device_map": None,
        }

    return {
        "device": "cpu",
        "dtype_name": "float32",
        "use_4bit": False,
        "device_map": None,
    }


def find_system_font(preferred: Sequence[str] | None = None) -> str | None:
    """Locate a Unicode-capable TrueType font across Windows, Linux, WSL, and macOS."""
    candidates: list[str] = []
    if preferred:
        candidates.extend(preferred)

    repo_fonts = _REPO_ROOT / "data" / "assets" / "fonts"
    for name in ("NotoSans.ttf", "BeVietnamPro-Regular.ttf", "Roboto.ttf", "OpenSans.ttf"):
        candidates.append(str(repo_fonts / name))

    os_env = detect_os_environment()
    if os_env == "windows":
        candidates.extend(
            [
                r"C:\Windows\Fonts\arial.ttf",
                r"C:\Windows\Fonts\segoeui.ttf",
                r"C:\Windows\Fonts\times.ttf",
            ]
        )
    elif os_env == "macos":
        candidates.extend(
            [
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/Library/Fonts/Arial.ttf",
            ]
        )
    else:
        candidates.extend(
            [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            ]
        )

    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None
