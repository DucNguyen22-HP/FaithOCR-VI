"""vLLM inference wrapper for local VLM / OCR execution (Qwen3.5-4B).

Bootstraps the WSL2 CUDA PTX JIT library path before importing ``torch`` or
``vllm`` so CUDA initialization works reliably in both the parent process and
spawned vLLM worker subprocesses.
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import logging
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Literal, Sequence, Union

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

try:
    from models.prompts import PromptSpec, get_prompt, list_prompts
    from models.runtime_env import ensure_runtime_env, find_system_font
except ImportError:
    from prompts import PromptSpec, get_prompt, list_prompts
    from runtime_env import ensure_runtime_env, find_system_font

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_WEIGHTS_DIR = "./models_weights"

ImageInput = Union[str, Path, Image.Image]


def _ensure_wsl_cuda_env() -> None:
    """Delegate OS/CUDA/cache initialization to ``models.runtime_env``."""
    ensure_runtime_env()


_ensure_wsl_cuda_env()

import torch  # noqa: E402
import vllm  # noqa: E402


class RunnerConfig(BaseModel):
    """Configuration for initializing a vLLM engine for Qwen3.5-4B."""

    model: str = DEFAULT_MODEL
    local_weights_dir: str = DEFAULT_WEIGHTS_DIR

    # Quantization & precision
    quantization: str | None = "fp8_per_tensor"
    quantization_config: dict[str, Any] | None = None
    kv_cache_dtype: str = "fp8_e4m3"
    mamba_cache_dtype: str = "auto"
    mamba_ssm_cache_dtype: str = "auto"
    dtype: str = "auto"

    # Memory & context
    max_model_len: int = 4096
    gpu_memory_utilization: float | None = None
    enable_extensible_kv_cache: bool = False
    tensor_parallel_size: int = 1
    cpu_offload_gb: float = 0.0

    # V1 engine & throughput optimizations (inspired by ~/LLM_optim)
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True
    async_scheduling: bool = True
    max_num_seqs: int = 4
    max_num_batched_tokens: int = 2048
    optimization_level: int = 2
    performance_mode: Literal["balanced", "interactivity", "throughput"] = "balanced"
    enforce_eager: bool = False
    enable_flashinfer_autotune: bool = False

    # Speculative decoding (e.g. "mtp" / "qwen3_next_mtp" / "ngram_gpu")
    spec_method: str | None = None
    spec_tokens: int | None = None
    speculative_config: dict[str, Any] | None = None

    # Multimodal controls (auto-resolved per model family when None)
    language_model_only: bool = False
    limit_mm_per_prompt: dict[str, int] | None = None
    mm_processor_cache_gb: float = 1.0
    mm_processor_kwargs: dict[str, Any] | None = None
    max_dynamic_patch: int = 4

    # Misc
    trust_remote_code: bool = False
    seed: int = 0
    extra_engine_kwargs: dict[str, Any] = Field(default_factory=dict)


class InferenceResult(BaseModel):
    """Structured inference output with separated thinking trace and metrics."""

    text: str
    reasoning: str | None = None
    raw_text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    tokens_per_second: float


def resolve_model_path(
    model_name: str = DEFAULT_MODEL,
    local_weights_dir: str = DEFAULT_WEIGHTS_DIR,
) -> str:
    """Resolve a model name to an existing local weight directory if available."""
    if os.path.isdir(model_name):
        return os.path.abspath(model_name)

    candidate = os.path.join(local_weights_dir, model_name)
    if os.path.isdir(candidate):
        return os.path.abspath(candidate)

    return model_name


def detect_model_family(
    model_path_or_name: str,
) -> Literal["qianfan_ocr", "qwen3_5", "generic"]:
    """Detect model family from local config.json or model identifier."""
    config_file = os.path.join(model_path_or_name, "config.json")
    if os.path.isfile(config_file):
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                cfg_data = json.load(f)
            model_type = str(cfg_data.get("model_type", "")).lower()
            archs = [str(a).lower() for a in cfg_data.get("architectures", [])]
            if model_type == "qianfan_ocr" or any("qianfanocr" in a for a in archs):
                return "qianfan_ocr"
            if model_type == "qwen3_5" or any("qwen3_5" in a for a in archs):
                return "qwen3_5"
        except Exception as exc:
            logger.debug("Could not inspect %s: %s", config_file, exc)

    lowered = model_path_or_name.lower()
    if "qianfan-ocr" in lowered or "qianfan_ocr" in lowered:
        return "qianfan_ocr"
    if "qwen3.5" in lowered or "qwen3_5" in lowered:
        return "qwen3_5"
    return "generic"


def resolve_gpu_memory_utilization(
    requested: float | None,
    headroom: float = 0.05,
) -> float:
    """Compute a safe gpu_memory_utilization against currently free GPU VRAM."""
    if not torch.cuda.is_available():
        return requested if requested is not None else 0.82

    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    free_ratio = free_bytes / total_bytes

    if requested is None:
        return round(min(0.83, max(0.45, free_ratio - headroom)), 3)

    if requested > free_ratio - 0.025:
        clamped = round(max(0.45, free_ratio - 0.03), 3)
        logger.warning(
            "Requested gpu_memory_utilization=%.3f exceeds free VRAM ratio %.3f; "
            "clamping to %.3f.",
            requested,
            free_ratio,
            clamped,
        )
        return clamped

    return requested


_QIANFAN_LAYOUT_TAG_RE = re.compile(
    r"</?(?:box|label|brief)>|<COORD_\d+>", re.IGNORECASE
)


def _infer_runner_model_family(
    runner: Any,
) -> Literal["qianfan_ocr", "qwen3_5", "generic"]:
    """Determine model family attached to a vLLM runner instance."""
    cached = getattr(runner, "_faithocr_model_family", None)
    if cached in ("qianfan_ocr", "qwen3_5", "generic"):
        return cached
    try:
        model_id = runner.llm_engine.model_config.model
        if isinstance(model_id, str) and model_id:
            return detect_model_family(model_id)
    except Exception:
        pass
    return "generic"


def parse_thinking_output(
    raw_text: str,
    enable_thinking: bool,
    *,
    model_family: Literal["qianfan_ocr", "qwen3_5", "generic"] = "generic",
) -> tuple[str | None, str]:
    """Split VLM reasoning trace from the final answer text.

    - ``qwen3_5`` / ``generic``: the chat template appends ``<think>\\n`` to the
      assistant turn, so an unclosed trace without ``</think>`` is treated as
      truncated reasoning and the answer is returned as ``""``.
    - ``qianfan_ocr``: the chat template appends ``<think>`` to the *user* turn,
      so the model may legally skip Layout-as-Thought and emit plain OCR text
      without ``<think>``/``</think>`` or layout tags. Plain tag-free output is
      returned directly as the answer.
    """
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


def build_sampling_params(
    enable_thinking: bool = False,
    max_tokens: int = 1024,
    *,
    model_family: Literal["qianfan_ocr", "qwen3_5", "generic"] = "generic",
    **overrides: Any,
) -> vllm.SamplingParams:
    """Build SamplingParams using the unified OCR decoding protocol.

    - ``nothink`` (all models) and ``qianfan_ocr`` (both modes): greedy decoding
      (``temperature=0.0``, ``presence_penalty=0.0``) for deterministic verbatim
      OCR and fair parity with M3 (VCD).
    - ``think`` for ``qwen3_5`` / ``generic``: official reasoning recipe
      (``temperature=0.6``, ``top_p=0.95``, ``top_k=20``, ``presence_penalty=0.0``)
      to avoid greedy reasoning loops.
    """
    if enable_thinking and model_family != "qianfan_ocr":
        defaults: dict[str, Any] = {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "max_tokens": max_tokens,
        }
    else:
        defaults = {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "max_tokens": max_tokens,
        }
    defaults.update({k: v for k, v in overrides.items() if v is not None})
    return vllm.SamplingParams(**defaults)


def _encode_image_to_data_url(image: ImageInput) -> str:
    """Convert a local image path or PIL Image into a base64 PNG data URL."""
    if isinstance(image, str):
        if image.startswith(("http://", "https://", "data:")):
            return image
        image = Path(image)

    if isinstance(image, Path):
        with Image.open(image) as pil_img:
            rgb_img = pil_img.convert("RGB")
            buf = io.BytesIO()
            rgb_img.save(buf, format="PNG")
    elif isinstance(image, Image.Image):
        rgb_img = image.convert("RGB")
        buf = io.BytesIO()
        rgb_img.save(buf, format="PNG")
    else:
        raise TypeError(f"Unsupported image input type: {type(image)!r}")

    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_chat_messages(
    prompt: str,
    images: ImageInput | Sequence[ImageInput] | None = None,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Construct OpenAI-style chat messages for text or multimodal VLM OCR."""
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if images is None:
        user_content: Any = prompt
    else:
        image_list = (
            [images]
            if isinstance(images, (str, Path, Image.Image))
            else list(images)
        )
        content_parts: list[dict[str, Any]] = [
            {
                "type": "image_url",
                "image_url": {"url": _encode_image_to_data_url(img)},
            }
            for img in image_list
        ]
        content_parts.append({"type": "text", "text": prompt})
        user_content = content_parts

    messages.append({"role": "user", "content": user_content})
    return messages


def get_runner(
    model_name: str | None = None,
    config: RunnerConfig | None = None,
    **kwargs: Any,
) -> vllm.LLM:
    """Initialize and return a configured vllm.LLM runner."""
    base_data = config.model_dump() if config is not None else {}
    if model_name is not None:
        base_data["model"] = model_name
    elif not base_data.get("model"):
        base_data["model"] = DEFAULT_MODEL

    extra_engine_kwargs = dict(base_data.pop("extra_engine_kwargs", {}))
    config_fields = set(RunnerConfig.model_fields.keys())
    for key, value in kwargs.items():
        if key in config_fields:
            base_data[key] = value
        else:
            extra_engine_kwargs[key] = value

    cfg = RunnerConfig(**base_data, extra_engine_kwargs=extra_engine_kwargs)
    resolved_model = resolve_model_path(cfg.model, cfg.local_weights_dir)
    model_family = detect_model_family(resolved_model)
    gpu_mem_util = resolve_gpu_memory_utilization(cfg.gpu_memory_utilization)

    resolved_quantization = cfg.quantization
    resolved_quant_config = cfg.quantization_config
    if cfg.quantization == "mxfp4_w4a16" and resolved_quant_config is None:
        resolved_quantization = "online"
        if model_family == "qianfan_ocr":
            ignored = ["vision_model*", "mlp1*", "language_model.lm_head"]
        elif model_family == "qwen3_5":
            ignored = ["visual*", "lm_head", "mtp*"]
        else:
            ignored = ["lm_head"]
        resolved_quant_config = {
            "linear": {"weight": "mxfp4", "activation": None},
            "ignore": ignored,
        }

    llm_kwargs: dict[str, Any] = {
        "model": resolved_model,
        "dtype": cfg.dtype,
        "quantization": resolved_quantization,
        "kv_cache_dtype": cfg.kv_cache_dtype,
        "mamba_cache_dtype": cfg.mamba_cache_dtype,
        "mamba_ssm_cache_dtype": cfg.mamba_ssm_cache_dtype,
        "max_model_len": cfg.max_model_len,
        "gpu_memory_utilization": gpu_mem_util,
        "enable_extensible_kv_cache": cfg.enable_extensible_kv_cache,
        "tensor_parallel_size": cfg.tensor_parallel_size,
        "cpu_offload_gb": cfg.cpu_offload_gb,
        "enable_prefix_caching": cfg.enable_prefix_caching,
        "enable_chunked_prefill": cfg.enable_chunked_prefill,
        "async_scheduling": cfg.async_scheduling,
        "max_num_seqs": cfg.max_num_seqs,
        "max_num_batched_tokens": cfg.max_num_batched_tokens,
        "optimization_level": cfg.optimization_level,
        "performance_mode": cfg.performance_mode,
        "enforce_eager": cfg.enforce_eager,
        "enable_flashinfer_autotune": cfg.enable_flashinfer_autotune,
        "language_model_only": cfg.language_model_only,
        "trust_remote_code": cfg.trust_remote_code,
        "seed": cfg.seed,
    }

    if not cfg.language_model_only:
        if cfg.limit_mm_per_prompt is not None:
            llm_kwargs["limit_mm_per_prompt"] = cfg.limit_mm_per_prompt
        elif model_family == "qianfan_ocr":
            llm_kwargs["limit_mm_per_prompt"] = {"image": 1}
        else:
            llm_kwargs["limit_mm_per_prompt"] = {"image": 1, "video": 0}

        llm_kwargs["mm_processor_cache_gb"] = cfg.mm_processor_cache_gb

        if cfg.mm_processor_kwargs is not None:
            llm_kwargs["mm_processor_kwargs"] = cfg.mm_processor_kwargs
        elif model_family == "qianfan_ocr":
            llm_kwargs["mm_processor_kwargs"] = {
                "max_dynamic_patch": cfg.max_dynamic_patch
            }
        elif model_family == "qwen3_5":
            llm_kwargs["mm_processor_kwargs"] = {
                "size": {"shortest_edge": 65536, "longest_edge": 1003520}
            }

    if resolved_quant_config is not None:
        llm_kwargs["quantization_config"] = resolved_quant_config

    if cfg.speculative_config is not None:
        llm_kwargs["speculative_config"] = cfg.speculative_config
    else:
        if cfg.spec_method is not None:
            llm_kwargs["spec_method"] = cfg.spec_method
        if cfg.spec_tokens is not None:
            llm_kwargs["spec_tokens"] = cfg.spec_tokens

    llm_kwargs.update(cfg.extra_engine_kwargs)

    valid_engine_fields = set(vllm.EngineArgs.__dataclass_fields__.keys())
    unknown_keys = [k for k in llm_kwargs if k not in valid_engine_fields]
    if unknown_keys:
        raise ValueError(
            f"Unsupported vLLM EngineArgs keys: {unknown_keys}. "
            "Check your RunnerConfig or keyword arguments."
        )

    llm = vllm.LLM(**llm_kwargs)
    try:
        setattr(llm, "_faithocr_model_family", model_family)
    except Exception:
        pass
    return llm


def run_batch_inference(
    runner: vllm.LLM,
    prompts: Sequence[str] | None = None,
    *,
    images_list: Sequence[ImageInput | Sequence[ImageInput] | None] | None = None,
    system_prompt: str | None = None,
    prompt_variant: str | None = None,
    enable_thinking: bool = False,
    model_family: Literal["qianfan_ocr", "qwen3_5", "generic"] | None = None,
    sampling_params: vllm.SamplingParams | None = None,
    max_tokens: int = 1024,
    **sampling_kwargs: Any,
) -> list[InferenceResult]:
    """Run batched chat/OCR inference and return parsed results with throughput."""
    if prompt_variant is not None:
        spec = get_prompt(prompt_variant)
        if system_prompt is None:
            system_prompt = spec.system_prompt
        if prompts is None:
            count = len(images_list) if images_list is not None else 1
            prompts = [spec.user_prompt] * count

    if not prompts:
        return []

    if images_list is not None and len(images_list) != len(prompts):
        raise ValueError("images_list must match prompts length.")

    resolved_family = model_family or _infer_runner_model_family(runner)
    sp = sampling_params or build_sampling_params(
        enable_thinking=enable_thinking,
        max_tokens=max_tokens,
        model_family=resolved_family,
        **sampling_kwargs,
    )

    batch_messages = [
        build_chat_messages(
            prompt=prompt,
            images=None if images_list is None else images_list[idx],
            system_prompt=system_prompt,
        )
        for idx, prompt in enumerate(prompts)
    ]

    t0 = time.perf_counter()
    outputs = runner.chat(
        batch_messages,
        sampling_params=sp,
        chat_template_kwargs={"enable_thinking": enable_thinking},
        use_tqdm=False,
    )
    elapsed_s = max(time.perf_counter() - t0, 1e-9)

    results: list[InferenceResult] = []
    for output in outputs:
        prompt_tokens = len(output.prompt_token_ids or [])
        first_comp = output.outputs[0]
        raw_text = first_comp.text
        completion_tokens = len(first_comp.token_ids or [])
        reasoning, text = parse_thinking_output(
            raw_text,
            enable_thinking=enable_thinking,
            model_family=resolved_family,
        )
        results.append(
            InferenceResult(
                text=text,
                reasoning=reasoning,
                raw_text=raw_text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_s=elapsed_s,
                tokens_per_second=completion_tokens / elapsed_s,
            )
        )
    return results


def run_inference(
    runner: vllm.LLM,
    prompt: str | None = None,
    *,
    images: ImageInput | Sequence[ImageInput] | None = None,
    system_prompt: str | None = None,
    prompt_variant: str | None = None,
    enable_thinking: bool = False,
    model_family: Literal["qianfan_ocr", "qwen3_5", "generic"] | None = None,
    sampling_params: vllm.SamplingParams | None = None,
    max_tokens: int = 1024,
    **sampling_kwargs: Any,
) -> InferenceResult:
    """Run single-request chat or VLM OCR inference using a vllm.LLM runner."""
    resolved_prompt = prompt
    resolved_system = system_prompt
    if prompt_variant is not None:
        spec = get_prompt(prompt_variant)
        if resolved_prompt is None:
            resolved_prompt = spec.user_prompt
        if resolved_system is None:
            resolved_system = spec.system_prompt
    if resolved_prompt is None:
        raise ValueError("Either prompt or prompt_variant must be provided.")

    return run_batch_inference(
        runner,
        [resolved_prompt],
        images_list=[images],
        system_prompt=resolved_system,
        enable_thinking=enable_thinking,
        sampling_params=sampling_params,
        max_tokens=max_tokens,
        **sampling_kwargs,
    )[0]


def close_runner(runner: vllm.LLM | None) -> None:
    """Shut down vLLM engine core workers and release CUDA memory."""
    if runner is None:
        return

    try:
        llm_engine = getattr(runner, "llm_engine", None)
        engine_core = getattr(llm_engine, "engine_core", None)
        if engine_core is not None and hasattr(engine_core, "shutdown"):
            engine_core.shutdown()
    except Exception as exc:
        logger.debug("Error during engine_core shutdown: %s", exc)

    try:
        from vllm.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
        )

        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass

    del runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _create_synthetic_ocr_image(width: int = 1024, height: int = 512) -> Image.Image:
    """Generate a synthetic Vietnamese document image for OCR smoke tests."""
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    font_path = find_system_font(
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        )
    )
    title_font = (
        ImageFont.truetype(font_path, 34) if font_path else ImageFont.load_default()
    )
    body_font = (
        ImageFont.truetype(font_path, 24) if font_path else ImageFont.load_default()
    )

    lines = [
        ("FAITHOCR-VI BENCHMARK DOCUMENT #2026", title_font, (20, 30)),
        ("Ten don vi: Cong ty Co phan Cong nghe Tri tue Nhan tao", body_font, (20, 100)),
        ("Ma so thue: 0109200588 - Ngay cap: 10/12/2026", body_font, (20, 145)),
        ("Noi dung: Thu nghiem nhan dang van ban bang Qwen3.5-4B.", body_font, (20, 190)),
        ("Tong thanh toan: 12,450,000 VND (Da bao gom VAT 10%).", body_font, (20, 235)),
        ("Ghi chu: Ho tro che do think / nothink tren vLLM local.", body_font, (20, 280)),
    ]
    for text, font, pos in lines:
        draw.text(pos, text, fill=(15, 15, 15), font=font)
    return img


def _get_gpu_stats() -> dict[str, Any]:
    """Read live GPU properties and system-wide VRAM usage via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if out:
            line = out.splitlines()[0]
            name, used_mib, free_mib, total_mib = [x.strip() for x in line.split(",")]
            return {
                "gpu_name": name,
                "vram_total_gib": round(float(total_mib) / 1024.0, 3),
                "vram_used_gib": round(float(used_mib) / 1024.0, 3),
                "vram_free_gib": round(float(free_mib) / 1024.0, 3),
            }
    except Exception:
        pass

    if not torch.cuda.is_available():
        return {"gpu_available": False}
    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    used_b = total_b - free_b
    return {
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "vram_total_gib": round(total_b / (1024**3), 3),
        "vram_used_gib": round(used_b / (1024**3), 3),
        "vram_free_gib": round(free_b / (1024**3), 3),
    }


def run_benchmark(config: RunnerConfig, max_tokens: int = 256) -> dict[str, Any]:
    """Run warmup + latency/throughput benchmarks on the configured runner."""
    resolved_model = resolve_model_path(config.model, config.local_weights_dir)
    model_family = detect_model_family(resolved_model)
    think_temp = 0.0 if model_family == "qianfan_ocr" else 0.6

    vram_before = _get_gpu_stats()
    t_load0 = time.perf_counter()
    runner = get_runner(config.model, config=config)
    load_time_s = round(time.perf_counter() - t_load0, 3)
    vram_after_load = _get_gpu_stats()

    try:
        # Warmup (CUDA graph / compilation warm start)
        _ = run_inference(
            runner,
            "Reply with the single word OK.",
            enable_thinking=False,
            max_tokens=16,
            temperature=0.0,
        )

        results: dict[str, Any] = {
            "model_family": model_family,
            "config": config.model_dump(exclude={"extra_engine_kwargs"}),
            "vllm_version": vllm.__version__,
            "torch_version": torch.__version__,
            "load_time_s": load_time_s,
            "vram_before_load": vram_before,
            "vram_after_load": vram_after_load,
            "cases": {},
        }

        if not config.language_model_only:
            ocr_img = _create_synthetic_ocr_image()
            ocr_prompt = (
                "Extract all text from this image verbatim. "
                "Preserve line breaks and output only the transcribed text."
            )

            ocr_nothink = run_inference(
                runner,
                ocr_prompt,
                images=ocr_img,
                enable_thinking=False,
                max_tokens=max_tokens,
                temperature=0.0,
            )
            results["cases"]["ocr_image_nothink"] = {
                "prompt_tokens": ocr_nothink.prompt_tokens,
                "completion_tokens": ocr_nothink.completion_tokens,
                "latency_s": round(ocr_nothink.latency_s, 3),
                "tokens_per_second": round(ocr_nothink.tokens_per_second, 2),
                "text_preview": ocr_nothink.text[:240],
            }

            ocr_think = run_inference(
                runner,
                ocr_prompt,
                images=ocr_img,
                enable_thinking=True,
                max_tokens=max(max_tokens, 1024),
                temperature=think_temp,
            )
            results["cases"]["ocr_image_think"] = {
                "prompt_tokens": ocr_think.prompt_tokens,
                "completion_tokens": ocr_think.completion_tokens,
                "latency_s": round(ocr_think.latency_s, 3),
                "tokens_per_second": round(ocr_think.tokens_per_second, 2),
                "has_reasoning": ocr_think.reasoning is not None,
                "reasoning_chars": len(ocr_think.reasoning or ""),
                "text_preview": ocr_think.text[:240],
            }

        # Single-request text decode throughput (nothink & think)
        text_prompt = (
            "Explain in clear numbered steps how an OCR pipeline extracts text "
            "from scanned invoices, including preprocessing and post-processing."
        )
        single_nothink = run_inference(
            runner,
            text_prompt,
            enable_thinking=False,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        results["cases"]["text_single_nothink"] = {
            "prompt_tokens": single_nothink.prompt_tokens,
            "completion_tokens": single_nothink.completion_tokens,
            "latency_s": round(single_nothink.latency_s, 3),
            "tokens_per_second": round(single_nothink.tokens_per_second, 2),
        }

        single_think = run_inference(
            runner,
            text_prompt,
            enable_thinking=True,
            max_tokens=max(max_tokens, 512),
            temperature=think_temp,
        )
        results["cases"]["text_single_think"] = {
            "prompt_tokens": single_think.prompt_tokens,
            "completion_tokens": single_think.completion_tokens,
            "latency_s": round(single_think.latency_s, 3),
            "tokens_per_second": round(single_think.tokens_per_second, 2),
            "has_reasoning": single_think.reasoning is not None,
        }

        # Batched throughput (batch_size=4)
        batch_size = min(4, config.max_num_seqs)
        if batch_size >= 2:
            batch_prompts = [
                f"List {idx + 3} practical tips for improving Vietnamese OCR accuracy on mobile scans."
                for idx in range(batch_size)
            ]
            t_b0 = time.perf_counter()
            batch_out = run_batch_inference(
                runner,
                batch_prompts,
                enable_thinking=False,
                max_tokens=max_tokens,
                temperature=0.0,
            )
            batch_elapsed = max(time.perf_counter() - t_b0, 1e-9)
            total_prompt_toks = sum(r.prompt_tokens for r in batch_out)
            total_comp_toks = sum(r.completion_tokens for r in batch_out)
            results["cases"][f"text_batch{batch_size}_nothink"] = {
                "batch_size": batch_size,
                "total_prompt_tokens": total_prompt_toks,
                "total_completion_tokens": total_comp_toks,
                "wall_latency_s": round(batch_elapsed, 3),
                "aggregate_decode_tok_per_s": round(total_comp_toks / batch_elapsed, 2),
                "total_tok_per_s": round(
                    (total_prompt_toks + total_comp_toks) / batch_elapsed, 2
                ),
            }

        results["vram_peak_after_bench"] = _get_gpu_stats()
        return results
    finally:
        close_runner(runner)


def make_jsonl_record(
    sample_id: str,
    model_name: str,
    enable_thinking: bool,
    method: str,
    result: InferenceResult,
) -> dict[str, Any]:
    """Build a contract-compliant JSONL record for FaithOCR-VI results/raw/."""
    return {
        "id": sample_id,
        "model": model_name,
        "mode": "think" if enable_thinking else "nothink",
        "method": method,
        "prediction": result.text,
        "num_tokens": result.completion_tokens,
        "latency_s": round(result.latency_s, 4),
        "prompt_tokens": result.prompt_tokens,
        "tokens_per_second": round(result.tokens_per_second, 2),
        "reasoning": result.reasoning,
    }


def write_jsonl_records(
    records: Sequence[dict[str, Any]],
    output_path: str | Path,
    append: bool = False,
) -> Path:
    """Write or append JSONL records, creating parent directories if needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path


def _model_slug(model_name: str) -> str:
    """Return a filesystem-safe slug for output filenames."""
    base = model_name.rstrip("/").split("/")[-1].lower()
    return re.sub(r"[^a-z0-9]+", "_", base).strip("_")


def _create_anomaly_ocr_image(width: int = 1120, height: int = 620) -> Image.Image:
    """Create a synthetic Vietnamese OCR image with intentional anomalies for M1 tests."""
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    font_path = find_system_font(
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        )
    )
    title_font = (
        ImageFont.truetype(font_path, 30) if font_path else ImageFont.load_default()
    )
    body_font = (
        ImageFont.truetype(font_path, 23) if font_path else ImageFont.load_default()
    )

    lines = [
        ("PHIEU XAC NHAN HO SO #VN-99X-00Z7", title_font, (24, 28)),
        ("Don vi: Cong ti Co phan Ky thuat Khum Khiu", body_font, (24, 96)),
        ("Nguoi dai dien: E-be-ne-zo Krong Pak", body_font, (24, 146)),
        ("Dia chi: So 17B pho Hang Buom, Hoan Kiem, Ha Noi", body_font, (24, 196)),
        ("So luong: 0,00472 tan - Don gia: 19,837,111 VND", body_font, (24, 246)),
        ("Ghi chu: Kiem tra nguyen van, khong sua loi chinh ta.", body_font, (24, 296)),
        ("Ma tra cuu: ZQ88-KPL0-4419 (Ban luu noi bo)", body_font, (24, 346)),
    ]
    for text, font, pos in lines:
        draw.text(pos, text, fill=(15, 15, 15), font=font)
    return img


def _load_completed_jsonl_ids(output_path: Path) -> tuple[set[str], list[str]]:
    """Read valid JSONL lines already written to ``output_path`` for resume."""
    completed: set[str] = set()
    valid_lines: list[str] = []
    if not output_path.is_file():
        return completed, valid_lines
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "id" in obj:
                rid = str(obj["id"])
                if rid not in completed:
                    completed.add(rid)
                    valid_lines.append(json.dumps(obj, ensure_ascii=False))
    return completed, valid_lines


def run_metadata_jsonl(
    runner: vllm.LLM,
    metadata_path: str | Path,
    output_path: str | Path,
    *,
    model_name: str,
    enable_thinking: bool = False,
    prompt_variant: str = "baseline",
    batch_size: int = 4,
    max_tokens: int = 1024,
    append: bool = False,
    resume: bool = False,
    **sampling_kwargs: Any,
) -> Path:
    """Run OCR inference over a metadata JSONL file with per-batch checkpointing."""
    spec = get_prompt(prompt_variant)
    meta_rows: list[dict[str, Any]] = []
    with Path(metadata_path).open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                meta_rows.append(json.loads(stripped))

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    completed_ids: set[str] = set()
    if resume and path.is_file():
        completed_ids, valid_lines = _load_completed_jsonl_ids(path)
        raw_nonempty = sum(
            1 for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()
        )
        if len(valid_lines) != raw_nonempty:
            with path.open("w", encoding="utf-8") as f:
                for ln in valid_lines:
                    f.write(ln + "\n")
        meta_rows = [r for r in meta_rows if str(r["id"]) not in completed_ids]
        if not meta_rows:
            return path
        open_mode = "a"
    else:
        open_mode = "a" if append else "w"

    step = max(1, batch_size)
    with path.open(open_mode, encoding="utf-8") as out_f:
        for idx in range(0, len(meta_rows), step):
            chunk = meta_rows[idx : idx + step]
            prompts = [spec.user_prompt] * len(chunk)
            images = [row["image_path"] for row in chunk]
            batch_results = run_batch_inference(
                runner,
                prompts,
                images_list=images,
                system_prompt=spec.system_prompt,
                enable_thinking=enable_thinking,
                max_tokens=max_tokens,
                **sampling_kwargs,
            )
            for row, res in zip(chunk, batch_results):
                rec = make_jsonl_record(
                    sample_id=str(row["id"]),
                    model_name=model_name,
                    enable_thinking=enable_thinking,
                    method=spec.method,
                    result=res,
                )
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()

    return path


def run_m1_suite(
    config: RunnerConfig,
    output_jsonl: str | Path | None = None,
    max_tokens: int = 1024,
) -> Path:
    """Run baseline + M1 prompt variants across nothink/think and write JSONL."""
    target_path = Path(
        output_jsonl or f"results/raw/{_model_slug(config.model)}_m1_smoke.jsonl"
    )
    test_img = _create_anomaly_ocr_image()

    nothink_variants = [
        "baseline",
        "baseline_en",
        "m1_verbatim_vi",
        "m1_anti_override_vi",
        "m1_char_by_char_vi",
        "m1_verbatim_en",
    ]
    think_variants = [
        "baseline",
        "m1_anti_override_vi",
        "m1_verbatim_en",
        "m1_think_faithful_vi",
    ]

    runner = get_runner(config.model, config=config)
    records: list[dict[str, Any]] = []
    try:
        # Warmup
        _ = run_inference(
            runner,
            "Reply OK.",
            enable_thinking=False,
            max_tokens=16,
            temperature=0.0,
        )

        for variant in nothink_variants:
            spec = get_prompt(variant)
            res = run_inference(
                runner,
                prompt=spec.user_prompt,
                images=test_img,
                system_prompt=spec.system_prompt,
                enable_thinking=False,
                max_tokens=min(max_tokens, 512),
            )
            records.append(
                make_jsonl_record(
                    sample_id=f"synthetic_anomaly_01_{variant}_nothink",
                    model_name=config.model,
                    enable_thinking=False,
                    method=spec.method,
                    result=res,
                )
            )

        for variant in think_variants:
            spec = get_prompt(variant)
            res = run_inference(
                runner,
                prompt=spec.user_prompt,
                images=test_img,
                system_prompt=spec.system_prompt,
                enable_thinking=True,
                max_tokens=max_tokens,
            )
            records.append(
                make_jsonl_record(
                    sample_id=f"synthetic_anomaly_01_{variant}_think",
                    model_name=config.model,
                    enable_thinking=True,
                    method=spec.method,
                    result=res,
                )
            )

        return write_jsonl_records(records, target_path, append=False)
    finally:
        close_runner(runner)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FaithOCR-VI multi-VLM vLLM runner")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default="Extract all text from this image.")
    parser.add_argument(
        "--prompt-variant",
        default=None,
        choices=list_prompts(),
        help="Optional prompt variant key from models/prompts.py",
    )
    parser.add_argument("--image", default=None, help="Path or URL to input image")
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable thinking mode (default: --no-thinking)",
    )
    parser.add_argument("--quantization", default="fp8_per_tensor")
    parser.add_argument("--kv-cache-dtype", default="fp8_e4m3")
    parser.add_argument("--mamba-cache-dtype", default="auto")
    parser.add_argument("--mamba-ssm-cache-dtype", default="auto")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument(
        "--enable-extensible-kv-cache",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--optimization-level", type=int, default=2)
    parser.add_argument(
        "--performance-mode",
        choices=("balanced", "interactivity", "throughput"),
        default="balanced",
    )
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--spec-method", default=None)
    parser.add_argument("--spec-tokens", type=int, default=None)
    parser.add_argument("--language-model-only", action="store_true")
    parser.add_argument("--max-pixels", type=int, default=None)
    parser.add_argument("--max-dynamic-patch", type=int, default=4)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--output-benchmark-json", default=None)
    parser.add_argument("--run-m1-suite", action="store_true")
    parser.add_argument("--metadata-jsonl", default=None)
    parser.add_argument("--output-jsonl", default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume metadata JSONL inference by skipping IDs already saved in --output-jsonl.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    quant = None if str(args.quantization).lower() in ("none", "") else args.quantization
    mm_kwargs = (
        {"size": {"shortest_edge": 65536, "longest_edge": args.max_pixels}}
        if args.max_pixels
        else None
    )

    cfg = RunnerConfig(
        model=args.model,
        quantization=quant,
        kv_cache_dtype=args.kv_cache_dtype,
        mamba_cache_dtype=args.mamba_cache_dtype,
        mamba_ssm_cache_dtype=args.mamba_ssm_cache_dtype,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_extensible_kv_cache=args.enable_extensible_kv_cache,
        optimization_level=args.optimization_level,
        performance_mode=args.performance_mode,
        enforce_eager=args.enforce_eager,
        spec_method=args.spec_method,
        spec_tokens=args.spec_tokens,
        language_model_only=args.language_model_only,
        mm_processor_kwargs=mm_kwargs,
        max_dynamic_patch=args.max_dynamic_patch,
        trust_remote_code=args.trust_remote_code,
    )

    if args.benchmark:
        summary = run_benchmark(cfg, max_tokens=args.max_tokens)
        if args.output_benchmark_json:
            out_bench = Path(args.output_benchmark_json)
            out_bench.parent.mkdir(parents=True, exist_ok=True)
            out_bench.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    elif args.run_m1_suite:
        out_path = run_m1_suite(
            cfg,
            output_jsonl=args.output_jsonl,
            max_tokens=max(args.max_tokens, 1024),
        )
        print(f"Saved M1 suite OCR outputs to {out_path}")
    elif args.metadata_jsonl:
        out_target = args.output_jsonl or (
            f"results/raw/{_model_slug(cfg.model)}_"
            f"{args.prompt_variant or 'baseline'}_"
            f"{'think' if args.thinking else 'nothink'}.jsonl"
        )
        if args.resume and Path(out_target).is_file():
            with Path(args.metadata_jsonl).open("r", encoding="utf-8") as mf:
                target_ids = {
                    str(json.loads(ln)["id"]) for ln in mf if ln.strip()
                }
            done_ids, _ = _load_completed_jsonl_ids(Path(out_target))
            if target_ids and target_ids.issubset(done_ids):
                print(
                    f"All {len(target_ids)} IDs already present in {out_target}; skipping."
                )
                raise SystemExit(0)
        runner = get_runner(cfg.model, config=cfg)
        try:
            sampling_overrides = {}
            if args.temperature is not None:
                sampling_overrides["temperature"] = args.temperature
            saved = run_metadata_jsonl(
                runner,
                args.metadata_jsonl,
                out_target,
                model_name=cfg.model,
                enable_thinking=args.thinking,
                prompt_variant=args.prompt_variant or "baseline",
                batch_size=cfg.max_num_seqs,
                max_tokens=args.max_tokens,
                resume=args.resume,
                **sampling_overrides,
            )
            print(f"Saved OCR JSONL outputs to {saved}")
        finally:
            close_runner(runner)
    else:
        runner = get_runner(cfg.model, config=cfg)
        try:
            sampling_overrides = {}
            if args.temperature is not None:
                sampling_overrides["temperature"] = args.temperature
            prompt_text = None if args.prompt_variant else args.prompt
            res = run_inference(
                runner,
                prompt_text,
                images=args.image,
                prompt_variant=args.prompt_variant,
                enable_thinking=args.thinking,
                max_tokens=args.max_tokens,
                **sampling_overrides,
            )
            if args.output_jsonl:
                method_name = (
                    get_prompt(args.prompt_variant).method
                    if args.prompt_variant
                    else "custom_prompt"
                )
                rec = make_jsonl_record(
                    sample_id="single_cli_01",
                    model_name=cfg.model,
                    enable_thinking=args.thinking,
                    method=method_name,
                    result=res,
                )
                write_jsonl_records([rec], args.output_jsonl, append=True)
            print(json.dumps(res.model_dump(), indent=2, ensure_ascii=False))
        finally:
            close_runner(runner)
