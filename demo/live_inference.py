"""Wrapper suy luận trực tiếp 1 ảnh (Live GPU) cho Tab 3 của `demo/app.py`.

Hỗ trợ so sánh trực tiếp `Baseline (nothink)` vs `M1 (m1_verbatim_vi)` vs
`Baseline (think)` vs `M2 (anti_override / prefer_think)` vs `M2-Selective (dual_fast)`
trên cùng một runner được giữ trong bộ nhớ GPU (giải phóng runner cũ khi đổi model hoặc
backend để không bao giờ nạp đồng thời 2 VLM 4B trên GPU 8 GB VRAM).

Cơ chế tự chọn backend 3 tầng an toàn trên WSL2 / GPU 8 GB:
1. `vllm` khi VRAM trống thực tế (`nvidia-smi`) >= 6.4 GiB (nhanh nhất).
2. `hf_4bit` (`transformers` + `bitsandbytes` NF4 kèm `llm_int8_skip_modules` bảo vệ
   tháp thị giác) khi VRAM trống bị hệ điều hành chiếm nhiều (< 6.4 GiB) để tránh
   vLLM overcommit VRAM lúc nạp shard gây reset WSL2.
3. `fallback_no_gpu` (chế độ Offline-Safe + video dự phòng) khi máy không có GPU CUDA
   hoặc thiếu thư viện suy luận.

An toàn khi import trên máy không có GPU: không import `torch`/`vllm`/`transformers`
ở top-level.
"""

from __future__ import annotations

import gc
import importlib.util
import re
import threading
import time
import unicodedata
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from PIL import Image

from eval.metrics import cer
from methods.crosscheck import (
    assess_override_risk,
    crosscheck_pair,
    load_vi_syllable_lexicon,
    selective_crosscheck_rows,
)
from models.runtime_env import _query_nvidia_smi, detect_hardware_profile, ensure_runtime_env

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIVE_MODEL = "Qwen/Qwen3.5-4B"
SUPPORTED_LIVE_MODELS: tuple[str, ...] = (
    "Qwen/Qwen3.5-4B",
    "baidu/Qianfan-OCR",
)
BACKUP_VIDEO_PATH = REPO_ROOT / "demo" / "live_demo_backup.mp4"
VLLM_MIN_FREE_VRAM_GIB = 6.4

BackendOption = Literal["auto", "vllm", "hf_4bit"]
ResolvedBackend = Literal["vllm", "hf_4bit"]

_QIANFAN_LAYOUT_TAG_RE = re.compile(
    r"</?(?:box|label|brief)>|<COORD_\d+>", re.IGNORECASE
)

_RUNNER_LOCK = threading.Lock()
_RUNNER_STATE: dict[str, Any] = {
    "model": None,
    "backend": None,
    "runner": None,
    "quantization": None,
}


def _has_vllm() -> bool:
    return importlib.util.find_spec("vllm") is not None


def _has_hf_4bit() -> bool:
    return (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("bitsandbytes") is not None
    )


def _select_live_backend(requested: BackendOption = "auto") -> ResolvedBackend | None:
    """Chọn backend suy luận an toàn theo yêu cầu và VRAM trống thực tế (`nvidia-smi`)."""
    has_vllm = _has_vllm()
    has_hf4 = _has_hf_4bit()

    if requested == "vllm":
        return "vllm" if has_vllm else None
    if requested == "hf_4bit":
        return "hf_4bit" if has_hf4 else None

    if requested != "auto":
        raise ValueError(
            f"Backend không hợp lệ: {requested!r}. Chọn trong ('auto', 'vllm', 'hf_4bit')."
        )

    smi = _query_nvidia_smi()
    smi_free_gib = (
        float(smi["vram_free_gib"]) if smi and smi.get("vram_free_gib") is not None else None
    )
    if has_vllm and (smi_free_gib is None or smi_free_gib >= VLLM_MIN_FREE_VRAM_GIB):
        return "vllm"
    if has_hf4:
        return "hf_4bit"
    if has_vllm:
        return "vllm"
    return None


def _parse_thinking_light(
    raw_text: str,
    enable_thinking: bool,
    *,
    model_family: Literal["qianfan_ocr", "qwen3_5", "generic"] = "generic",
) -> tuple[str | None, str]:
    """Bản thuần Python của `models/runners.py:parse_thinking_output` (không import `vllm`)."""
    text = raw_text or ""

    match = re.search(
        r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE
    )
    if match:
        reasoning = match.group(1).strip() or None
        answer = (text[: match.start()] + text[match.end() :]).strip()
        return reasoning, answer

    close_match = re.search(r"</think>", text, flags=re.IGNORECASE)
    if close_match:
        before = text[: close_match.start()]
        after = text[close_match.end() :]
        reasoning = re.sub(r"<think>", "", before, flags=re.IGNORECASE).strip() or None
        return reasoning, after.strip()

    if enable_thinking:
        has_think_tag = bool(re.search(r"<think>", text, flags=re.IGNORECASE))
        has_layout_tag = bool(_QIANFAN_LAYOUT_TAG_RE.search(text))
        if (
            model_family == "qianfan_ocr"
            and not has_think_tag
            and not has_layout_tag
        ):
            return None, text.strip()
        cleaned = re.sub(r"<think>", "", text, flags=re.IGNORECASE).strip()
        return (cleaned or None), ""

    return None, text.strip()


def is_live_gpu_available(min_vram_gib: float = 6.0) -> tuple[bool, str]:
    """Kiểm tra nhanh máy hiện tại có đủ GPU CUDA (>= `min_vram_gib`) và backend suy luận không."""
    try:
        ensure_runtime_env()
        hw = detect_hardware_profile()
    except Exception as exc:
        return False, f"Không thể kiểm tra phần cứng GPU: {exc}"

    if hw.get("device") != "cuda":
        return False, "Máy hiện tại không có GPU CUDA khả dụng."

    vram_total = float(hw.get("vram_total_gib") or 0.0)
    gpu_name = str(hw.get("gpu_name") or "CUDA GPU")
    if vram_total < min_vram_gib:
        return (
            False,
            f"GPU {gpu_name} chỉ có {vram_total:.2f} GiB VRAM (yêu cầu tối thiểu {min_vram_gib:.1f} GiB).",
        )

    if not (_has_vllm() or _has_hf_4bit()):
        return (
            False,
            "Môi trường Python hiện tại chưa cài đặt `vllm` hoặc `transformers` + `bitsandbytes`.",
        )

    return True, f"{gpu_name} ({vram_total:.2f} GiB VRAM)"


def _wait_for_vram_reclaim(
    free_before_gib: float | None,
    *,
    max_wait_s: float = 6.0,
    poll_interval_s: float = 0.25,
) -> None:
    """Chờ tiến trình con (vLLM EngineCore) thoát hẳn và trả VRAM về driver CUDA/WSL2."""
    if free_before_gib is None or free_before_gib >= VLLM_MIN_FREE_VRAM_GIB:
        return
    deadline = time.monotonic() + max_wait_s
    prev_free = free_before_gib
    stable_hits = 0
    while time.monotonic() < deadline:
        smi = _query_nvidia_smi()
        if not smi or smi.get("vram_free_gib") is None:
            return
        free_now = float(smi["vram_free_gib"])
        if free_now >= VLLM_MIN_FREE_VRAM_GIB:
            return
        if free_now >= free_before_gib + 1.0:
            if abs(free_now - prev_free) < 0.05:
                stable_hits += 1
                if stable_hits >= 2:
                    return
            else:
                stable_hits = 0
        prev_free = free_now
        time.sleep(poll_interval_s)


def release_live_runner(*, wait_for_vram: bool = True, max_wait_s: float = 6.0) -> None:
    """Đóng và giải phóng runner (`vllm` hoặc `hf_4bit`) đang cache trên GPU."""
    runner = _RUNNER_STATE.get("runner")
    backend = _RUNNER_STATE.get("backend")
    _RUNNER_STATE["model"] = None
    _RUNNER_STATE["backend"] = None
    _RUNNER_STATE["runner"] = None
    _RUNNER_STATE["quantization"] = None

    free_before_gib: float | None = None
    if runner is not None and backend == "vllm" and wait_for_vram:
        smi_before = _query_nvidia_smi()
        if smi_before and smi_before.get("vram_free_gib") is not None:
            free_before_gib = float(smi_before["vram_free_gib"])

    if runner is not None:
        if backend == "vllm":
            try:
                from models.runners import close_runner

                close_runner(runner)
            except Exception:
                pass
        elif isinstance(runner, dict):
            runner.clear()
        del runner

    gc.collect()
    gc.collect()
    try:
        import sys

        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available():
            try:
                torch_mod.cuda.synchronize()
            except Exception:
                pass
            try:
                torch_mod.cuda.empty_cache()
            except Exception:
                pass
            ipc_collect = getattr(torch_mod.cuda, "ipc_collect", None)
            if callable(ipc_collect):
                try:
                    ipc_collect()
                except Exception:
                    pass
    except Exception:
        pass

    if backend == "vllm" and wait_for_vram:
        _wait_for_vram_reclaim(free_before_gib, max_wait_s=max_wait_s)


def _build_single_image_config(model: str) -> Any:
    """Tạo `RunnerConfig` gọn cho suy luận 1 ảnh bằng vLLM trên GPU 8 GB VRAM."""
    import torch

    from models.runners import RunnerConfig

    smi = _query_nvidia_smi()
    smi_free_gib = (
        float(smi["vram_free_gib"]) if smi and smi.get("vram_free_gib") is not None else None
    )
    smi_total_gib = (
        float(smi["vram_total_gib"]) if smi and smi.get("vram_total_gib") is not None else None
    )

    torch_free_gib = 0.0
    torch_total_gib = 8.0
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        torch_free_gib = free_bytes / (1024**3)
        torch_total_gib = total_bytes / (1024**3)

    # Trên WSL2 WDDM, torch.cuda.mem_get_info có thể báo cao hơn thực tế ~1 GiB;
    # lấy giá trị nhỏ hơn giữa nvidia-smi và PyTorch để tránh tràn VRAM làm reset WSL2.
    free_gib = min(torch_free_gib, smi_free_gib) if smi_free_gib is not None else torch_free_gib
    total_gib = smi_total_gib or torch_total_gib
    safe_util = (
        round(min(0.78, max(0.45, (free_gib / total_gib) - 0.08)), 3)
        if free_gib > 0 and total_gib > 0
        else None
    )

    if model == "baidu/Qianfan-OCR":
        return RunnerConfig(
            model=model,
            quantization="mxfp4_w4a16",
            kv_cache_dtype="fp8_e4m3",
            max_model_len=4096,
            max_num_seqs=2,
            max_num_batched_tokens=1024,
            mm_processor_cache_gb=0.25,
            optimization_level=3,
            performance_mode="interactivity",
            gpu_memory_utilization=safe_util,
        )

    if free_gib >= VLLM_MIN_FREE_VRAM_GIB:
        quant = "fp8_per_tensor"
        opt_level = 2
        perf_mode = "balanced"
    else:
        quant = "mxfp4_w4a16"
        opt_level = 2
        perf_mode = "balanced"

    return RunnerConfig(
        model=model,
        quantization=quant,
        kv_cache_dtype="fp8_e4m3",
        max_model_len=2048,
        max_num_seqs=2,
        max_num_batched_tokens=1024,
        mm_processor_cache_gb=0.25,
        optimization_level=opt_level,
        performance_mode=perf_mode,
        gpu_memory_utilization=safe_util,
    )


def _load_hf4_bundle(model: str) -> dict[str, Any]:
    """Nạp VLM ở chế độ 4-bit NF4 kèm bảo vệ tháp thị giác (`llm_int8_skip_modules`)."""
    ensure_runtime_env()
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    from methods.vcd import (
        _cap_processor_vision_budget,
        _detect_model_family_light,
        resolve_local_or_hub_model_path,
    )

    resolved_path = resolve_local_or_hub_model_path(model)
    model_family = _detect_model_family_light(resolved_path)
    compute_dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    skip_modules = (
        ["vision_model", "mlp1", "lm_head"]
        if model_family == "qianfan_ocr"
        else ["visual", "lm_head", "mtp"]
    )
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=skip_modules,
    )

    processor = AutoProcessor.from_pretrained(resolved_path, trust_remote_code=True)
    _cap_processor_vision_budget(processor, model_family)

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": "auto",
        "quantization_config": bnb_cfg,
        "dtype": compute_dtype,
    }
    try:
        hf_model = AutoModelForImageTextToText.from_pretrained(resolved_path, **model_kwargs)
    except TypeError:
        dtype_val = model_kwargs.pop("dtype", compute_dtype)
        model_kwargs["torch_dtype"] = dtype_val
        hf_model = AutoModelForImageTextToText.from_pretrained(resolved_path, **model_kwargs)

    hf_model.eval()
    if hasattr(hf_model, "config"):
        hf_model.config.use_cache = True
        if getattr(hf_model.config, "text_config", None) is not None:
            hf_model.config.text_config.use_cache = True

    device = next(hf_model.parameters()).device
    return {
        "model": hf_model,
        "processor": processor,
        "model_family": model_family,
        "compute_dtype": compute_dtype,
        "device": device,
        "skip_modules": skip_modules,
    }


def _run_hf4_single(
    bundle: dict[str, Any],
    rgb_img: Image.Image,
    *,
    prompt_variant: str,
    enable_thinking: bool,
    max_tokens: int,
) -> SimpleNamespace:
    """Chạy suy luận 1 ảnh qua HuggingFace 4-bit NF4 theo đúng giao thức giải mã đồng nhất."""
    import torch

    from methods.vcd import _build_chat_messages

    hf_model = bundle["model"]
    processor = bundle["processor"]
    model_family = bundle["model_family"]
    compute_dtype = bundle["compute_dtype"]
    device = bundle["device"]

    msgs = _build_chat_messages(rgb_img, prompt_variant)
    tpl_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    try:
        prompt_text = processor.apply_chat_template(
            msgs, enable_thinking=enable_thinking, **tpl_kwargs
        )
    except TypeError:
        prompt_text = processor.apply_chat_template(msgs, **tpl_kwargs)

    batch = processor(text=[prompt_text], images=[rgb_img], return_tensors="pt")
    inputs: dict[str, Any] = {}
    for k, v in batch.items():
        if hasattr(v, "to"):
            if getattr(v, "is_floating_point", lambda: False)():
                inputs[k] = v.to(device=device, dtype=compute_dtype)
            else:
                inputs[k] = v.to(device=device)
        else:
            inputs[k] = v

    tokenizer = getattr(processor, "tokenizer", processor)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        raw_eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(raw_eos, int):
            pad_token_id = raw_eos
        elif isinstance(raw_eos, (list, tuple)) and raw_eos:
            pad_token_id = int(raw_eos[0])

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_tokens),
        "use_cache": True,
    }
    if pad_token_id is not None:
        gen_kwargs["pad_token_id"] = int(pad_token_id)

    if enable_thinking and model_family != "qianfan_ocr":
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = 0.6
        gen_kwargs["top_p"] = 0.95
        gen_kwargs["top_k"] = 20
    else:
        gen_kwargs["do_sample"] = False

    input_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
    t0 = time.perf_counter()
    with torch.inference_mode():
        output_ids = hf_model.generate(**inputs, **gen_kwargs)
    latency_s = max(time.perf_counter() - t0, 1e-9)

    new_ids = output_ids[0, input_len:] if input_len > 0 else output_ids[0]
    completion_tokens = int(new_ids.shape[0])
    raw_text = tokenizer.decode(new_ids, skip_special_tokens=True)
    reasoning, text = _parse_thinking_light(
        raw_text, enable_thinking=enable_thinking, model_family=model_family
    )
    return SimpleNamespace(
        text=text,
        reasoning=reasoning,
        completion_tokens=completion_tokens,
        latency_s=latency_s,
        tokens_per_second=completion_tokens / latency_s,
    )


def get_or_load_runner(
    model: str,
    *,
    backend: BackendOption = "auto",
) -> tuple[ResolvedBackend, Any]:
    """Nạp hoặc tái sử dụng runner đã cache cho `(model, backend)`."""
    if model not in SUPPORTED_LIVE_MODELS:
        raise ValueError(
            f"Mô hình không được hỗ trợ cho live demo: {model!r}. "
            f"Chọn trong {SUPPORTED_LIVE_MODELS}."
        )
    if backend not in ("auto", "vllm", "hf_4bit"):
        raise ValueError(
            f"Backend không hợp lệ: {backend!r}. Chọn trong ('auto', 'vllm', 'hf_4bit')."
        )

    cached_runner = _RUNNER_STATE["runner"]
    cached_model = _RUNNER_STATE["model"]
    cached_backend = _RUNNER_STATE["backend"]
    if cached_runner is not None and cached_model == model:
        if backend == "auto" or backend == cached_backend:
            return cached_backend, cached_runner

    if _RUNNER_STATE["runner"] is not None:
        release_live_runner(wait_for_vram=True)

    resolved_backend = _select_live_backend(backend)
    if resolved_backend is None:
        raise RuntimeError(
            f"Không tìm thấy backend phù hợp cho yêu cầu {backend!r}."
        )

    ensure_runtime_env()
    if resolved_backend == "hf_4bit":
        bundle = _load_hf4_bundle(model)
        _RUNNER_STATE["model"] = model
        _RUNNER_STATE["backend"] = "hf_4bit"
        _RUNNER_STATE["runner"] = bundle
        _RUNNER_STATE["quantization"] = "nf4_4bit_vision_protected"
        return "hf_4bit", bundle

    from models.runners import get_runner

    cfg = _build_single_image_config(model)
    runner = get_runner(model, config=cfg)
    _RUNNER_STATE["model"] = model
    _RUNNER_STATE["backend"] = "vllm"
    _RUNNER_STATE["runner"] = runner
    _RUNNER_STATE["quantization"] = cfg.quantization
    return "vllm", runner


def _coerce_rgb_image(image: Image.Image | str | Path) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    img_path = Path(image)
    if not img_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy ảnh đầu vào: {img_path}")
    with Image.open(img_path) as im:
        return im.convert("RGB")


def _result_to_row(
    sample_id: str,
    model: str,
    mode: str,
    method: str,
    res: Any,
) -> dict[str, Any]:
    return {
        "id": sample_id,
        "model": model,
        "mode": mode,
        "method": method,
        "prediction": unicodedata.normalize("NFC", str(res.text or "")),
        "num_tokens": int(res.completion_tokens),
        "latency_s": round(float(res.latency_s), 4),
        "tokens_per_second": round(float(res.tokens_per_second), 2),
        "reasoning": res.reasoning,
    }


def _query_vram_snapshot() -> dict[str, float] | None:
    smi = _query_nvidia_smi()
    if smi and smi.get("vram_total_gib") is not None and smi.get("vram_free_gib") is not None:
        total_gib = float(smi["vram_total_gib"])
        free_gib = float(smi["vram_free_gib"])
        return {
            "total_gib": round(total_gib, 3),
            "free_gib": round(free_gib, 3),
            "used_gib": round(max(0.0, total_gib - free_gib), 3),
        }
    try:
        import sys

        torch_mod = sys.modules.get("torch")
        if torch_mod is None or not torch_mod.cuda.is_available():
            return None
        free_b, total_b = torch_mod.cuda.mem_get_info(0)
        return {
            "total_gib": round(total_b / (1024**3), 3),
            "free_gib": round(free_b / (1024**3), 3),
            "used_gib": round((total_b - free_b) / (1024**3), 3),
        }
    except Exception:
        return None


def _attach_cer(item: dict[str, Any], reference_text: str | None) -> dict[str, Any]:
    if reference_text and reference_text.strip():
        item["cer"] = round(cer(reference_text, str(item.get("prediction", ""))), 6)
    return item


def run_live_single_image(
    image: Image.Image | str | Path,
    model: str = DEFAULT_LIVE_MODEL,
    *,
    backend: BackendOption = "auto",
    max_tokens_direct: int = 512,
    max_tokens_think: int = 1024,
    m2_strategy: str = "anti_override",
    reference_text: str | None = None,
) -> dict[str, Any]:
    """Chạy suy luận trực tiếp 1 ảnh: Baseline (`nothink` & `think`), M1 (`m1_verbatim_vi`), M2 & M2-Selective.

    Trả về dict JSON-serializable. Nếu máy không có GPU đủ VRAM hoặc thiếu backend suy luận,
    hàm tự fallback an toàn với `status="fallback_no_gpu"` mà không ném lỗi.
    """
    if model not in SUPPORTED_LIVE_MODELS:
        raise ValueError(
            f"Mô hình không được hỗ trợ cho live demo: {model!r}. "
            f"Chọn trong {SUPPORTED_LIVE_MODELS}."
        )

    rgb_img = _coerce_rgb_image(image)
    gpu_ok, gpu_reason = is_live_gpu_available()
    backup_str = str(BACKUP_VIDEO_PATH) if BACKUP_VIDEO_PATH.is_file() else None

    if not gpu_ok or _select_live_backend(backend) is None:
        reason = gpu_reason if not gpu_ok else f"Backend {backend!r} không khả dụng."
        oov_risk = None
        if reference_text and reference_text.strip():
            lex = load_vi_syllable_lexicon()
            flagged, reasons = assess_override_risk(
                reference_text, lexicon=lex, gate_mode="oov_or_name"
            )
            oov_risk = {"flagged": flagged, "reasons": reasons}
        return {
            "status": "fallback_no_gpu",
            "gpu_available": False,
            "model": model,
            "backend": None,
            "reason": reason,
            "backup_video": backup_str,
            "oov_risk": oov_risk,
        }

    with _RUNNER_LOCK:
        t_load0 = time.perf_counter()
        backend_used, runner = get_or_load_runner(model, backend=backend)
        load_s = round(time.perf_counter() - t_load0, 3)

        sample_id = "live_sandbox_01"
        t_total0 = time.perf_counter()

        if backend_used == "hf_4bit":
            res_base_nt = _run_hf4_single(
                runner,
                rgb_img,
                prompt_variant="baseline",
                enable_thinking=False,
                max_tokens=max_tokens_direct,
            )
            res_m1_nt = _run_hf4_single(
                runner,
                rgb_img,
                prompt_variant="m1_verbatim_vi",
                enable_thinking=False,
                max_tokens=max_tokens_direct,
            )
            res_base_th = _run_hf4_single(
                runner,
                rgb_img,
                prompt_variant="baseline",
                enable_thinking=True,
                max_tokens=max_tokens_think,
            )
        else:
            from models.runners import run_inference

            # Tuân thủ hoàn toàn giao thức build_sampling_params() trong models/runners.py
            res_base_nt = run_inference(
                runner,
                images=rgb_img,
                prompt_variant="baseline",
                enable_thinking=False,
                max_tokens=max_tokens_direct,
            )
            res_m1_nt = run_inference(
                runner,
                images=rgb_img,
                prompt_variant="m1_verbatim_vi",
                enable_thinking=False,
                max_tokens=max_tokens_direct,
            )
            res_base_th = run_inference(
                runner,
                images=rgb_img,
                prompt_variant="baseline",
                enable_thinking=True,
                max_tokens=max_tokens_think,
            )
        total_live_s = round(time.perf_counter() - t_total0, 4)

        row_base_nt = _result_to_row(sample_id, model, "nothink", "baseline", res_base_nt)
        row_m1_nt = _result_to_row(sample_id, model, "nothink", "m1_verbatim_vi", res_m1_nt)
        row_base_th = _result_to_row(sample_id, model, "think", "baseline", res_base_th)

        m2_anti = crosscheck_pair(row_base_nt, row_base_th, strategy="anti_override")
        m2_pref = crosscheck_pair(row_base_nt, row_base_th, strategy="prefer_think")

        sel_results, sel_summary = selective_crosscheck_rows(
            [row_base_nt],
            [row_base_th],
            secondary_direct_rows=[row_m1_nt],
            gate_mode="dual_fast",
            strategy=m2_strategy,  # type: ignore[arg-type]
        )
        sel_dict = sel_results[0].to_contract_dict(include_diagnostics=True)
        sel_dict["think_called"] = bool(sel_summary.get("n_think_called", 0) > 0)
        sel_dict["gate_mode"] = "dual_fast"
        sel_dict["strategy"] = m2_strategy

        lex = load_vi_syllable_lexicon()
        oov_flagged, oov_reasons = assess_override_risk(
            row_base_nt["prediction"], lexicon=lex, gate_mode="oov_or_name"
        )

        m2_anti_dict = m2_anti.to_contract_dict(include_diagnostics=True)
        m2_pref_dict = m2_pref.to_contract_dict(include_diagnostics=True)

        _attach_cer(row_base_nt, reference_text)
        _attach_cer(row_m1_nt, reference_text)
        _attach_cer(row_base_th, reference_text)
        _attach_cer(m2_anti_dict, reference_text)
        _attach_cer(m2_pref_dict, reference_text)
        _attach_cer(sel_dict, reference_text)

        return {
            "status": "ok",
            "gpu_available": True,
            "model": model,
            "backend": backend_used,
            "quantization": _RUNNER_STATE.get("quantization"),
            "hardware": {
                "description": gpu_reason,
                "vram": _query_vram_snapshot(),
                "runner_load_s": load_s,
            },
            "oov_risk_on_baseline": {
                "flagged": oov_flagged,
                "reasons": oov_reasons,
            },
            "baseline_nothink": row_base_nt,
            "m1_verbatim_vi": row_m1_nt,
            "baseline_think": row_base_th,
            "m2_anti_override": m2_anti_dict,
            "m2_prefer_think": m2_pref_dict,
            "m2_selective": sel_dict,
            "total_live_latency_s": total_live_s,
            "backup_video": backup_str,
        }
