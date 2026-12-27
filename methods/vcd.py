"""Phương pháp M3 — Giải mã tương phản theo ảnh (Visual Contrastive Decoding - VCD) (Task D).

Tham chiếu lý thuyết:
    Leng et al., "Mitigating Object Hallucinations in Large Vision-Language Models
    through Visual Contrastive Decoding", CVPR 2024 (arXiv:2311.16922).

Ý tưởng áp dụng cho bài toán OCR tiếng Việt (FaithOCR-VI):
- Khi đọc văn bản có bất thường (sai chính tả cố ý `"Phổ thôn"`, từ bịa `"quý khếp"`,
  tên riêng hiếm `"Ngô Thị Hòe"`), nhánh chuẩn nhận ảnh gốc `v` chịu tác động đồng thời
  của bằng chứng thị giác và tiên nghiệm ngôn ngữ (language prior).
- Ta tạo một ảnh đối chứng suy giảm `v'` (`perturb_image_for_vcd`) làm triệt tiêu thông tin
  nét chữ nhưng giữ bố cục/nền để cô lập phân phối thuần tiên nghiệm ngôn ngữ `p(y_t | v', x, y_<t)`.
- Tại mỗi bước sinh token, kết hợp log-xác suất hai nhánh kèm ràng buộc hợp lý thích ứng
  (Adaptive Plausibility Constraint - APC):
      V_head = { y in V : p(y | v) >= beta * max_w p(w | v) }
      log_p_vcd(y) = (1 + alpha) * log_p(y | v) - alpha * log_p(y | v')   với y thuộc V_head
                   = -inf                                                 với y không thuộc V_head
- Nhờ đó các token chỉ có xác suất cao do thói quen ngôn ngữ (cả `v` và `v'` đều cao) bị phạt,
  trong khi token bám sát nét chữ thực tế trong ảnh `v` (cao ở `v`, thấp ở `v'`) được khuếch đại.

Lưu ý hạ tầng:
- Do cần truy cập phân phối logits từng bước, M3 chạy trực tiếp qua HuggingFace `transformers`
  (hỗ trợ KV-cache song song cho 2 nhánh và lượng tử hóa 4-bit/8-bit trên GPU 8 GB VRAM),
  không dùng API đóng.
- Các hàm toán học cốt lõi và biến đổi nhiễu ảnh được viết trên `numpy` + `Pillow` (và wrapper
  `torch` khi nạp model) để kiểm thử độc lập không cần GPU.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from PIL import Image, ImageFilter

from methods.crosscheck import clean_prediction, load_jsonl, recover_think_prediction
from models.runtime_env import (
    detect_hardware_profile,
    ensure_runtime_env,
    recommend_hf_load_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

PerturbationMode = Literal[
    "diffusion_noise",
    "glyph_blur",
    "blank",
]

VALID_PERTURBATIONS: tuple[PerturbationMode, ...] = (
    "diffusion_noise",
    "glyph_blur",
    "blank",
)

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_LAYOUT_TAG_RE = re.compile(r"</?(?:box|label|brief)>|<COORD_\d+>", re.IGNORECASE)


# ==========================================================================
# 1. Tạo ảnh đối chứng triệt tiêu nét chữ (Visual Perturbation v -> v')
# ==========================================================================


def compute_diffusion_alpha_bar(
    noise_step: int = 500,
    num_steps: int = 1000,
    beta_start: float = 1e-4,
    beta_end: float = 2e-2,
) -> float:
    """Tính hệ số tích lũy `alpha_bar_t = prod_{s=1..t} (1 - beta_s)` theo lịch tuyến tính chuẩn VCD."""
    if num_steps <= 0:
        raise ValueError(f"num_steps phải dương, nhận {num_steps}")
    if not (0 <= noise_step <= num_steps):
        raise ValueError(f"noise_step phải nằm trong [0, {num_steps}], nhận {noise_step}")
    if noise_step == 0:
        return 1.0

    betas = np.linspace(beta_start, beta_end, num_steps, dtype=np.float64)
    alphas = 1.0 - betas
    alpha_bar = float(np.prod(alphas[:noise_step]))
    return max(0.0, min(1.0, alpha_bar))


def perturb_image_for_vcd(
    image: Image.Image | str | Path,
    *,
    mode: PerturbationMode = "diffusion_noise",
    noise_step: int = 500,
    blur_radius: float = 14.0,
    downsample_factor: int = 8,
    seed: int = 2026,
) -> Image.Image:
    """Sinh ảnh đối chứng `v'` làm mờ/nhiễu nét chữ để bóc tách tiên nghiệm ngôn ngữ.

    Hỗ trợ 3 chế độ cho nghiên cứu ablation M3:
    - `diffusion_noise`: Chuẩn VCD (Leng et al., CVPR 2024) — trộn nhiễu Gauss theo bước khuếch tán
      `v' = sqrt(alpha_bar_t) * v + sqrt(1 - alpha_bar_t) * eps` trên miền chuẩn hóa `[-1, 1]`.
    - `glyph_blur`: Đặc thù OCR — giảm độ phân giải cục bộ kết hợp Gaussian blur bán kính lớn để
      xóa hoàn toàn cấu trúc nét/dấu tiếng Việt nhưng bảo toàn bố cục dòng và màu nền.
    - `blank`: Ảnh đồng màu bằng trung bình cộng độ sáng của ảnh gốc (tiên nghiệm không điểm tựa chữ).
    """
    if mode not in VALID_PERTURBATIONS:
        raise ValueError(f"Chế độ nhiễu VCD không hợp lệ: {mode!r}. Chọn trong {VALID_PERTURBATIONS}.")

    if isinstance(image, (str, Path)):
        with Image.open(image) as raw_img:
            rgb_img = raw_img.convert("RGB")
    else:
        rgb_img = image.convert("RGB")

    width, height = rgb_img.size

    if mode == "diffusion_noise":
        alpha_bar = compute_diffusion_alpha_bar(noise_step=noise_step)
        arr = np.asarray(rgb_img, dtype=np.float32) / 127.5 - 1.0  # chuẩn hóa [-1, 1]
        rng = np.random.default_rng(seed)
        eps = rng.standard_normal(size=arr.shape).astype(np.float32)
        noisy = math.sqrt(alpha_bar) * arr + math.sqrt(1.0 - alpha_bar) * eps
        noisy_u8 = np.clip((noisy + 1.0) * 127.5, 0.0, 255.0).round().astype(np.uint8)
        return Image.fromarray(noisy_u8, mode="RGB")

    if mode == "glyph_blur":
        if blur_radius <= 0:
            raise ValueError(f"blur_radius phải dương, nhận {blur_radius}")
        factor = max(1, int(downsample_factor))
        small_w = max(1, width // factor)
        small_h = max(1, height // factor)
        degraded = rgb_img.resize((small_w, small_h), resample=Image.Resampling.BILINEAR)
        degraded = degraded.resize((width, height), resample=Image.Resampling.BILINEAR)
        return degraded.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # mode == "blank"
    arr = np.asarray(rgb_img, dtype=np.float32)
    mean_rgb = tuple(int(round(float(c))) for c in arr.mean(axis=(0, 1)))
    return Image.new("RGB", (width, height), color=mean_rgb)


# ==========================================================================
# 2. Toán học VCD trên Logits (NumPy & PyTorch)
# ==========================================================================


@dataclass(frozen=True)
class VCDConfig:
    """Tham số cấu hình cho giải mã tương phản theo ảnh (M3)."""

    alpha: float = 1.0
    beta: float = 0.1
    perturbation: PerturbationMode = "diffusion_noise"
    noise_step: int = 500
    blur_radius: float = 14.0
    temperature: float = 0.0
    max_new_tokens: int = 512
    seed: int = 2026

    def __post_init__(self) -> None:
        if self.alpha < 0.0:
            raise ValueError(f"alpha phải >= 0, nhận {self.alpha}")
        if not (0.0 < self.beta <= 1.0):
            raise ValueError(f"beta (APC) phải thuộc (0, 1], nhận {self.beta}")
        if self.perturbation not in VALID_PERTURBATIONS:
            raise ValueError(f"perturbation không hợp lệ: {self.perturbation!r}")


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    """Tính `log_softmax` ổn định số học dọc trục cuối cùng trên mảng NumPy."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def compute_vcd_logits_numpy(
    logits_orig: np.ndarray,
    logits_noisy: np.ndarray,
    *,
    alpha: float = 1.0,
    beta: float = 0.1,
) -> np.ndarray:
    """Tính phân phối log-xác suất tương phản VCD kèm mặt nạ APC trên NumPy.

    Tham số:
        `logits_orig`: Mảng shape `(..., vocab_size)` từ ảnh gốc `v`.
        `logits_noisy`: Mảng cùng shape từ ảnh đối chứng làm nhiễu `v'`.
        `alpha`: Hệ số khuếch đại tương phản (`alpha = 0` quay về phân phối gốc trên tập APC).
        `beta`: Ngưỡng hợp lý thích ứng `p(y | v) >= beta * max_w p(w | v)` (`beta in (0, 1]`).
    """
    if logits_orig.shape != logits_noisy.shape:
        raise ValueError(
            f"Shape logits không khớp: orig={logits_orig.shape} vs noisy={logits_noisy.shape}"
        )
    if alpha < 0.0:
        raise ValueError(f"alpha phải >= 0, nhận {alpha}")
    if not (0.0 < beta <= 1.0):
        raise ValueError(f"beta phải thuộc (0, 1], nhận {beta}")

    orig_f64 = np.asarray(logits_orig, dtype=np.float64)
    noisy_f64 = np.asarray(logits_noisy, dtype=np.float64)

    log_p_orig = _log_softmax_np(orig_f64)
    log_p_noisy = _log_softmax_np(noisy_f64)

    # Ngưỡng APC trong không gian log: log p(y|v) >= log(beta) + max_w log p(w|v)
    max_log_p = np.max(log_p_orig, axis=-1, keepdims=True)
    cutoff = math.log(beta) + max_log_p
    plausible_mask = log_p_orig >= (cutoff - 1e-12)

    cd_scores = (1.0 + alpha) * log_p_orig - alpha * log_p_noisy
    return np.where(plausible_mask, cd_scores, -np.inf)


def compute_vcd_logits_torch(
    logits_orig: Any,
    logits_noisy: Any,
    *,
    alpha: float = 1.0,
    beta: float = 0.1,
) -> Any:
    """Phiên bản PyTorch trên GPU/CPU của `compute_vcd_logits_numpy`."""
    ensure_runtime_env()
    import torch
    import torch.nn.functional as F

    if logits_orig.shape != logits_noisy.shape:
        raise ValueError(
            f"Shape tensor logits không khớp: orig={logits_orig.shape} vs noisy={logits_noisy.shape}"
        )
    if alpha < 0.0:
        raise ValueError(f"alpha phải >= 0, nhận {alpha}")
    if not (0.0 < beta <= 1.0):
        raise ValueError(f"beta phải thuộc (0, 1], nhận {beta}")

    log_p_orig = F.log_softmax(logits_orig.float(), dim=-1)
    log_p_noisy = F.log_softmax(logits_noisy.float(), dim=-1)

    max_log_p = log_p_orig.max(dim=-1, keepdim=True).values
    cutoff = math.log(beta) + max_log_p
    plausible_mask = log_p_orig >= (cutoff - 1e-6)

    cd_scores = (1.0 + alpha) * log_p_orig - alpha * log_p_noisy
    neg_inf = torch.full_like(cd_scores, float("-inf"))
    return torch.where(plausible_mask, cd_scores, neg_inf)


def select_next_token_numpy(
    vcd_logits: np.ndarray,
    *,
    temperature: float = 0.0,
    rng: np.random.Generator | None = None,
) -> int:
    """Chọn token kế tiếp từ điểm số VCD (greedy khi `temperature <= 0`, lấy mẫu khi `temperature > 0`)."""
    if vcd_logits.ndim != 1:
        raise ValueError(f"select_next_token_numpy yêu cầu vector 1D, nhận shape={vcd_logits.shape}")
    if temperature <= 0.0:
        return int(np.argmax(vcd_logits))

    scaled = vcd_logits / float(temperature)
    finite_mask = np.isfinite(scaled)
    if not np.any(finite_mask):
        return int(np.argmax(vcd_logits))
    max_val = np.max(scaled[finite_mask])
    probs = np.zeros_like(scaled, dtype=np.float64)
    probs[finite_mask] = np.exp(scaled[finite_mask] - max_val)
    probs /= np.sum(probs)
    gen = rng if rng is not None else np.random.default_rng()
    return int(gen.choice(len(probs), p=probs))


def _detect_model_family_light(model_path_or_name: str) -> Literal["qianfan_ocr", "qwen3_5", "generic"]:
    """Phát hiện họ mô hình từ config.json local hoặc tên repo mà không import torch/vllm."""
    cfg_path = Path(model_path_or_name) / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            model_type = str(cfg.get("model_type", "")).lower()
            archs = [str(a).lower() for a in cfg.get("architectures", [])]
            if model_type == "qianfan_ocr" or any("qianfanocr" in a for a in archs):
                return "qianfan_ocr"
            if model_type == "qwen3_5" or any("qwen3_5" in a for a in archs):
                return "qwen3_5"
        except Exception:
            pass
    lowered = model_path_or_name.lower()
    if "qianfan-ocr" in lowered or "qianfan_ocr" in lowered:
        return "qianfan_ocr"
    if "qwen3.5" in lowered or "qwen3_5" in lowered:
        return "qwen3_5"
    return "generic"


def split_thinking_output(
    raw_text: str,
    *,
    enable_thinking: bool = True,
    model_family: str = "generic",
) -> tuple[str, str | None]:
    """Tách văn bản đầu ra của VLM thành `(prediction, reasoning)` theo họ mô hình."""
    norm = unicodedata.normalize("NFC", raw_text).replace("\r\n", "\n").replace("\r", "\n")

    match = _THINK_BLOCK_RE.search(norm)
    if match:
        reasoning = match.group(1).strip()
        remainder = (norm[: match.start()] + norm[match.end() :]).strip()
        pred, _ = recover_think_prediction(remainder, reasoning)
        return pred, (reasoning or None)

    close_match = re.search(r"</think>", norm, re.IGNORECASE)
    if close_match:
        reasoning = re.sub(r"<think>", "", norm[: close_match.start()], flags=re.IGNORECASE).strip()
        remainder = norm[close_match.end() :].strip()
        pred, _ = recover_think_prediction(remainder, reasoning)
        return pred, (reasoning or None)

    if "<think>" in norm.lower():
        idx = norm.lower().find("<think>")
        reasoning = norm[idx + len("<think>") :].strip()
        prefix = norm[:idx].strip()
        pred, _ = recover_think_prediction(prefix, reasoning)
        return pred, (reasoning or None)

    if not enable_thinking:
        return clean_prediction(norm), None

    if model_family == "qwen3_5":
        cleaned = clean_prediction(norm)
        return "", (cleaned or None)

    if model_family == "qianfan_ocr" and _LAYOUT_TAG_RE.search(norm):
        cleaned = clean_prediction(norm)
        pred, _ = recover_think_prediction("", cleaned)
        return pred, (cleaned or None)

    return clean_prediction(norm), None


def _resolve_image_path(image_path: str | Path) -> Path:
    """Ưu tiên đường dẫn tương đối theo CWD; nếu không thấy thì tìm theo gốc repo."""
    p = Path(image_path)
    if p.is_absolute() or p.exists():
        return p
    candidate = REPO_ROOT / p
    return candidate if candidate.exists() else p


def _cap_processor_vision_budget(processor: Any, model_family: str) -> None:
    """Giới hạn số patch/pixel ảnh để tránh OOM trên GPU 8 GB khi chạy ảnh độ phân giải cao."""
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is None:
        return
    if model_family == "qwen3_5":
        size = getattr(img_proc, "size", None)
        if isinstance(size, dict) and "longest_edge" in size:
            size["shortest_edge"] = min(int(size.get("shortest_edge", 65536)), 65536)
            size["longest_edge"] = min(int(size.get("longest_edge", 1003520)), 1003520)
        if hasattr(img_proc, "max_pixels"):
            img_proc.max_pixels = min(int(getattr(img_proc, "max_pixels", 1003520)), 1003520)
    elif model_family == "qianfan_ocr":
        for attr in ("max_dynamic_patch", "max_num"):
            if hasattr(img_proc, attr):
                setattr(img_proc, attr, min(int(getattr(img_proc, attr, 4) or 4), 4))
            if hasattr(processor, attr):
                setattr(processor, attr, min(int(getattr(processor, attr, 4) or 4), 4))


# ==========================================================================
# 3. Bộ chạy HuggingFace Transformers với KV-Cache 2 nhánh cho M3
# ==========================================================================


def resolve_local_or_hub_model_path(model_name: str, weights_dir: str | Path = "./models_weights") -> str:
    """Ưu tiên nạp trọng số đã tải sẵn trong `./models_weights/<model_name>` nếu tồn tại."""
    candidate = Path(weights_dir) / model_name
    if candidate.is_dir() and (candidate / "config.json").exists():
        return str(candidate)
    return model_name


def _build_chat_messages(image: Image.Image, prompt_variant: str) -> list[dict[str, Any]]:
    """Dựng cấu trúc hội thoại đa phương thức theo `models.prompts`."""
    from models.prompts import get_prompt

    spec = get_prompt(prompt_variant)
    messages: list[dict[str, Any]] = []
    if spec.system_prompt:
        messages.append({"role": "system", "content": spec.system_prompt})
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": spec.user_prompt},
            ],
        }
    )
    return messages


def _load_completed_vcd_ids(out_path: Path) -> tuple[set[str], list[str]]:
    """Đọc các dòng JSONL hợp lệ đã hoàn thành trong `out_path` để chạy tiếp."""
    completed: set[str] = set()
    valid_lines: list[str] = []
    if not out_path.is_file():
        return completed, valid_lines
    with out_path.open("r", encoding="utf-8") as f:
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


def run_vcd_hf_dataset(
    metadata_jsonl: str | Path,
    output_jsonl: str | Path,
    *,
    model_name: str = "Qwen/Qwen3.5-4B",
    weights_dir: str | Path = "./models_weights",
    prompt_variant: str = "baseline",
    enable_thinking: bool = False,
    vcd_config: VCDConfig | None = None,
    load_in_4bit: bool | None = None,
    method_name: str | None = None,
    resume: bool = False,
) -> Path:
    """Chạy giải mã VCD (M3) qua HuggingFace `transformers` trên tập `metadata.jsonl`.

    Tự động nhận diện hệ điều hành (Windows / Linux / WSL) và phần cứng (CUDA / MPS / CPU)
    qua `models.runtime_env`, tự bật 4-bit bitsandbytes trên GPU < 14 GiB VRAM nếu đã cài.
    Sử dụng KV-cache song song (`past_key_values`) kèm `cache_position` và cô lập
    `rope_deltas` theo từng nhánh (`v`, `v'`) cho các mô hình lai / M-RoPE.
    """
    ensure_runtime_env()
    hw = detect_hardware_profile()
    load_cfg = recommend_hf_load_config(hw, load_in_4bit=load_in_4bit)

    meta_rows = load_jsonl(metadata_jsonl)
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    open_mode = "w"
    if resume and out_path.is_file():
        completed_ids, valid_lines = _load_completed_vcd_ids(out_path)
        raw_nonempty = sum(
            1 for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        )
        if len(valid_lines) != raw_nonempty:
            with out_path.open("w", encoding="utf-8") as f:
                for ln in valid_lines:
                    f.write(ln + "\n")
        meta_rows = [m for m in meta_rows if str(m["id"]) not in completed_ids]
        if not meta_rows:
            return out_path
        open_mode = "a"

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cfg = vcd_config or VCDConfig()
    resolved_path = resolve_local_or_hub_model_path(model_name, weights_dir=weights_dir)
    model_family = _detect_model_family_light(resolved_path)
    mode_str = "think" if enable_thinking else "nothink"
    resolved_method = method_name or f"m3_vcd_{cfg.perturbation}"
    compute_dtype = getattr(torch, load_cfg["dtype_name"])

    print(
        f"[M3 VCD Env] os={hw['os_env']} | device={load_cfg['device']} | "
        f"gpu={hw.get('gpu_name') or 'none'} | vram={hw.get('vram_total_gib')} GiB | "
        f"dtype={load_cfg['dtype_name']} | 4bit={load_cfg['use_4bit']} | "
        f"device_map={load_cfg['device_map']} | family={model_family}",
        flush=True,
    )

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
    }
    if load_cfg["device_map"] is not None:
        model_kwargs["device_map"] = load_cfg["device_map"]

    if load_cfg["use_4bit"]:
        from transformers import BitsAndBytesConfig

        skip_modules = (
            ["vision_model", "mlp1", "lm_head"]
            if model_family == "qianfan_ocr"
            else ["visual", "lm_head", "mtp"]
        )
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=skip_modules,
        )
        model_kwargs["dtype"] = compute_dtype
    else:
        model_kwargs["dtype"] = compute_dtype

    processor = AutoProcessor.from_pretrained(resolved_path, trust_remote_code=True)
    _cap_processor_vision_budget(processor, model_family)

    try:
        model = AutoModelForImageTextToText.from_pretrained(resolved_path, **model_kwargs)
    except TypeError:
        dtype_val = model_kwargs.pop("dtype", compute_dtype)
        model_kwargs["torch_dtype"] = dtype_val
        model = AutoModelForImageTextToText.from_pretrained(resolved_path, **model_kwargs)

    if load_cfg["device_map"] is None:
        model = model.to(load_cfg["device"])

    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
        if getattr(model.config, "text_config", None) is not None:
            model.config.text_config.use_cache = True

    fwd_params = set(inspect.signature(model.forward).parameters.keys())
    supports_logits_to_keep = "logits_to_keep" in fwd_params
    supports_cache_position = "cache_position" in fwd_params

    tokenizer = getattr(processor, "tokenizer", processor)
    eos_ids: set[int] = set()
    for raw_eos in (
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
        getattr(getattr(getattr(model, "config", None), "text_config", None), "eos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
    ):
        if isinstance(raw_eos, int):
            eos_ids.add(raw_eos)
        elif isinstance(raw_eos, (list, tuple, set)):
            eos_ids.update(int(x) for x in raw_eos)

    device = next(model.parameters()).device

    def _get_rope_deltas() -> Any:
        inner = getattr(model, "model", None)
        val = getattr(inner, "rope_deltas", None) if inner is not None else None
        return val.clone() if val is not None and hasattr(val, "clone") else None

    def _set_rope_deltas(val: Any) -> None:
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "rope_deltas"):
            inner.rope_deltas = val

    def _build_decode_position_ids(attn_mask: Any, rope_deltas: Any) -> Any:
        if attn_mask is None or rope_deltas is None:
            return None
        batch_size = attn_mask.shape[0]
        pos_1d = attn_mask.long().cumsum(-1) - 1
        pos_1d = pos_1d.masked_fill(attn_mask == 0, 0)[:, -1:]
        pos_3d = pos_1d.view(1, batch_size, 1).repeat(3, 1, 1).to(device)
        delta = rope_deltas.repeat_interleave(
            batch_size // rope_deltas.shape[0], dim=0
        ).to(device=device)
        return pos_3d + delta

    def _prepare_branch_inputs(image: Image.Image, prompt_text: str) -> dict[str, Any]:
        batch = processor(text=[prompt_text], images=[image], return_tensors="pt")
        moved: dict[str, Any] = {}
        for k, v in batch.items():
            if hasattr(v, "to"):
                if getattr(v, "is_floating_point", lambda: False)():
                    moved[k] = v.to(device=device, dtype=compute_dtype)
                else:
                    moved[k] = v.to(device=device)
            else:
                moved[k] = v
        return moved

    try:
        with out_path.open(open_mode, encoding="utf-8") as out_f:
            for meta in meta_rows:
                sample_id = str(meta["id"])
                img_path = _resolve_image_path(str(meta["image_path"]))
                sample_seed = int(meta.get("seed", cfg.seed))

                with Image.open(img_path) as raw_im:
                    clean_im = raw_im.convert("RGB")
                noisy_im = perturb_image_for_vcd(
                    clean_im,
                    mode=cfg.perturbation,
                    noise_step=cfg.noise_step,
                    blur_radius=cfg.blur_radius,
                    seed=sample_seed,
                )

                msgs_clean = _build_chat_messages(clean_im, prompt_variant)
                tpl_kwargs: dict[str, Any] = {
                    "tokenize": False,
                    "add_generation_prompt": True,
                }
                try:
                    prompt_text = processor.apply_chat_template(
                        msgs_clean, enable_thinking=enable_thinking, **tpl_kwargs
                    )
                except TypeError:
                    prompt_text = processor.apply_chat_template(msgs_clean, **tpl_kwargs)

                inputs_clean = _prepare_branch_inputs(clean_im, prompt_text)
                inputs_noisy = _prepare_branch_inputs(noisy_im, prompt_text)

                seq_len_c = int(inputs_clean["input_ids"].shape[1])
                seq_len_n = int(inputs_noisy["input_ids"].shape[1])

                if supports_logits_to_keep:
                    inputs_clean["logits_to_keep"] = 1
                    inputs_noisy["logits_to_keep"] = 1
                if supports_cache_position:
                    inputs_clean["cache_position"] = torch.arange(seq_len_c, device=device, dtype=torch.long)
                    inputs_noisy["cache_position"] = torch.arange(seq_len_n, device=device, dtype=torch.long)

                generated_ids: list[int] = []
                t0 = time.perf_counter()

                with torch.inference_mode():
                    _set_rope_deltas(None)
                    out_c = model(**inputs_clean, use_cache=True)
                    rope_c = _get_rope_deltas()
                    past_c = out_c.past_key_values
                    next_logits_c = out_c.logits[:, -1, :]

                    _set_rope_deltas(None)
                    out_n = model(**inputs_noisy, use_cache=True)
                    rope_n = _get_rope_deltas()
                    past_n = out_n.past_key_values
                    next_logits_n = out_n.logits[:, -1, :]

                    attn_c = inputs_clean.get("attention_mask")
                    attn_n = inputs_noisy.get("attention_mask")

                    for step in range(cfg.max_new_tokens):
                        vcd_scores = compute_vcd_logits_torch(
                            next_logits_c,
                            next_logits_n,
                            alpha=cfg.alpha,
                            beta=cfg.beta,
                        )
                        if cfg.temperature <= 0.0:
                            next_token = torch.argmax(vcd_scores, dim=-1, keepdim=True)
                        else:
                            probs = torch.softmax(vcd_scores / cfg.temperature, dim=-1)
                            next_token = torch.multinomial(probs, num_samples=1)

                        tok_id = int(next_token.item())
                        if tok_id in eos_ids:
                            break
                        generated_ids.append(tok_id)

                        step_kwargs_c: dict[str, Any] = {
                            "input_ids": next_token,
                            "past_key_values": past_c,
                            "use_cache": True,
                        }
                        step_kwargs_n: dict[str, Any] = {
                            "input_ids": next_token,
                            "past_key_values": past_n,
                            "use_cache": True,
                        }
                        if supports_logits_to_keep:
                            step_kwargs_c["logits_to_keep"] = 1
                            step_kwargs_n["logits_to_keep"] = 1
                        if supports_cache_position:
                            step_kwargs_c["cache_position"] = torch.tensor(
                                [seq_len_c + step], device=device, dtype=torch.long
                            )
                            step_kwargs_n["cache_position"] = torch.tensor(
                                [seq_len_n + step], device=device, dtype=torch.long
                            )
                        if attn_c is not None:
                            ones_c = torch.ones((attn_c.shape[0], 1), dtype=attn_c.dtype, device=device)
                            attn_c = torch.cat([attn_c, ones_c], dim=-1)
                            step_kwargs_c["attention_mask"] = attn_c
                        if attn_n is not None:
                            ones_n = torch.ones((attn_n.shape[0], 1), dtype=attn_n.dtype, device=device)
                            attn_n = torch.cat([attn_n, ones_n], dim=-1)
                            step_kwargs_n["attention_mask"] = attn_n

                        pos_c = _build_decode_position_ids(attn_c, rope_c)
                        if pos_c is not None:
                            step_kwargs_c["position_ids"] = pos_c
                        pos_n = _build_decode_position_ids(attn_n, rope_n)
                        if pos_n is not None:
                            step_kwargs_n["position_ids"] = pos_n

                        _set_rope_deltas(rope_c)
                        out_c = model(**step_kwargs_c)
                        rope_c = _get_rope_deltas()
                        past_c = out_c.past_key_values
                        next_logits_c = out_c.logits[:, -1, :]

                        _set_rope_deltas(rope_n)
                        out_n = model(**step_kwargs_n)
                        rope_n = _get_rope_deltas()
                        past_n = out_n.past_key_values
                        next_logits_n = out_n.logits[:, -1, :]

                latency_s = time.perf_counter() - t0
                raw_decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
                pred_text, reasoning_text = split_thinking_output(
                    raw_decoded,
                    enable_thinking=enable_thinking,
                    model_family=model_family,
                )

                record = {
                    "id": sample_id,
                    "model": model_name,
                    "mode": mode_str,
                    "method": resolved_method,
                    "prediction": pred_text,
                    "num_tokens": len(generated_ids),
                    "latency_s": round(latency_s, 6),
                    "vcd_alpha": cfg.alpha,
                    "vcd_beta": cfg.beta,
                    "vcd_perturbation": cfg.perturbation,
                    "reasoning": reasoning_text,
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_f.flush()

        return out_path
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ==========================================================================
# 4. Giao diện dòng lệnh (CLI)
# ==========================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Phương pháp M3 (Visual Contrastive Decoding) trên logits cho FaithOCR-VI."
    )
    ap.add_argument(
        "--metadata-jsonl",
        help="File metadata.jsonl đầu vào từ Task A.",
    )
    ap.add_argument(
        "--output-jsonl",
        help="Đường dẫn file JSONL xuất kết quả dự đoán M3.",
    )
    ap.add_argument(
        "--model",
        default="Qwen/Qwen3.5-4B",
        help="Tên repo hoặc đường dẫn model (mặc định: Qwen/Qwen3.5-4B).",
    )
    ap.add_argument(
        "--weights-dir",
        default="./models_weights",
        help="Thư mục chứa trọng số local (mặc định: ./models_weights).",
    )
    ap.add_argument(
        "--prompt-variant",
        default="baseline",
        help="Tên biến thể prompt trong models.prompts (mặc định: baseline).",
    )
    think_group = ap.add_mutually_exclusive_group()
    think_group.add_argument("--thinking", action="store_true", help="Bật chế độ suy luận (think).")
    think_group.add_argument("--no-thinking", action="store_true", help="Tắt chế độ suy luận (nothink, mặc định).")

    ap.add_argument("--alpha", type=float, default=1.0, help="Hệ số khuếch đại tương phản VCD alpha (mặc định: 1.0).")
    ap.add_argument("--beta", type=float, default=0.1, help="Ngưỡng hợp lý thích ứng APC beta (mặc định: 0.1).")
    ap.add_argument(
        "--perturbation",
        choices=VALID_PERTURBATIONS,
        default="diffusion_noise",
        help="Phương pháp tạo ảnh nhiễu đối chứng v' (mặc định: diffusion_noise).",
    )
    ap.add_argument("--noise-step", type=int, default=500, help="Bước nhiễu khuếch tán T/1000 (mặc định: 500).")
    ap.add_argument("--blur-radius", type=float, default=14.0, help="Bán kính làm mờ cho glyph_blur (mặc định: 14.0).")
    ap.add_argument("--temperature", type=float, default=0.0, help="Nhiệt độ lấy mẫu (0 = greedy, mặc định: 0.0).")
    ap.add_argument("--max-tokens", type=int, default=512, help="Số token sinh tối đa (mặc định: 512).")
    quant_group = ap.add_mutually_exclusive_group()
    quant_group.add_argument(
        "--4bit",
        dest="force_4bit",
        action="store_true",
        default=None,
        help="Bắt buộc bật lượng tử hóa 4-bit bitsandbytes.",
    )
    quant_group.add_argument(
        "--no-4bit",
        dest="force_4bit",
        action="store_false",
        help="Tắt lượng tử hóa 4-bit bitsandbytes, nạp BF16/FP16/FP32.",
    )
    ap.add_argument("--method-name", default=None, help="Ghi đè nhãn trường `method` trong JSONL.")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Chạy tiếp từ các dòng JSONL hợp lệ đã lưu trong --output-jsonl.",
    )

    # Tiện ích xuất riêng ảnh nhiễu v' để minh họa trong báo cáo / slide mà không cần GPU
    ap.add_argument(
        "--preview-image",
        default=None,
        help="Đường dẫn một ảnh mẫu để xuất thử ảnh nhiễu v' (không cần nạp model GPU).",
    )
    ap.add_argument(
        "--preview-out",
        default=None,
        help="Đường dẫn lưu ảnh nhiễu v' khi dùng --preview-image.",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    cfg = VCDConfig(
        alpha=args.alpha,
        beta=args.beta,
        perturbation=args.perturbation,
        noise_step=args.noise_step,
        blur_radius=args.blur_radius,
        temperature=args.temperature,
        max_new_tokens=args.max_tokens,
    )

    if args.preview_image:
        if not args.preview_out:
            ap.error("Cần truyền --preview-out khi dùng --preview-image.")
        noisy = perturb_image_for_vcd(
            args.preview_image,
            mode=cfg.perturbation,
            noise_step=cfg.noise_step,
            blur_radius=cfg.blur_radius,
            seed=cfg.seed,
        )
        out_img_path = Path(args.preview_out)
        out_img_path.parent.mkdir(parents=True, exist_ok=True)
        noisy.save(out_img_path)
        print(f"[M3 VCD Preview | mode={cfg.perturbation}] Đã lưu ảnh đối chứng v' tại: {out_img_path}")
        return 0

    if not args.metadata_jsonl or not args.output_jsonl:
        ap.error("Cần truyền --metadata-jsonl và --output-jsonl để chạy suy luận VCD.")

    ensure_runtime_env()
    out_path = run_vcd_hf_dataset(
        args.metadata_jsonl,
        args.output_jsonl,
        model_name=args.model,
        weights_dir=args.weights_dir,
        prompt_variant=args.prompt_variant,
        enable_thinking=bool(args.thinking),
        vcd_config=cfg,
        load_in_4bit=args.force_4bit,
        method_name=args.method_name,
        resume=bool(args.resume),
    )
    print(f"[M3 VCD | alpha={cfg.alpha} beta={cfg.beta} mode={cfg.perturbation}] Hoàn tất -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
