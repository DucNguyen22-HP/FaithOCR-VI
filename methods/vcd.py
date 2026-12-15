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


def split_thinking_output(raw_text: str) -> tuple[str, str | None]:
    """Tách văn bản đầu ra của VLM thành `(prediction, reasoning)` và khôi phục nếu thiếu `</think>`."""
    norm = unicodedata.normalize("NFC", raw_text).replace("\r\n", "\n").replace("\r", "\n")

    match = _THINK_BLOCK_RE.search(norm)
    if match:
        reasoning = match.group(1).strip()
        remainder = (norm[: match.start()] + norm[match.end() :]).strip()
        pred, _ = recover_think_prediction(remainder, reasoning)
        return pred, (reasoning or None)

    if "<think>" in norm.lower():
        idx = norm.lower().find("<think>")
        reasoning = norm[idx + len("<think>") :].strip()
        prefix = norm[:idx].strip()
        pred, _ = recover_think_prediction(prefix, reasoning)
        return pred, (reasoning or None)

    return clean_prediction(norm), None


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


def run_vcd_hf_dataset(
    metadata_jsonl: str | Path,
    output_jsonl: str | Path,
    *,
    model_name: str = "Qwen/Qwen3.5-4B",
    weights_dir: str | Path = "./models_weights",
    prompt_variant: str = "baseline",
    enable_thinking: bool = False,
    vcd_config: VCDConfig | None = None,
    load_in_4bit: bool = True,
    method_name: str | None = None,
) -> Path:
    """Chạy giải mã VCD (M3) qua HuggingFace `transformers` trên tập `metadata.jsonl`.

    Sử dụng KV-cache song song (`past_key_values`) cho nhánh ảnh gốc `v` và nhánh ảnh nhiễu `v'`
    để mỗi bước sinh token chỉ tốn 1 bước forward incremental O(1) thay vì mã hóa lại ảnh.
    """
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cfg = vcd_config or VCDConfig()
    resolved_path = resolve_local_or_hub_model_path(model_name, weights_dir=weights_dir)
    mode_str = "think" if enable_thinking else "nothink"
    resolved_method = method_name or f"m3_vcd_{cfg.perturbation}"

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": "auto",
    }
    if load_in_4bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    processor = AutoProcessor.from_pretrained(resolved_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(resolved_path, **model_kwargs)
    model.eval()

    tokenizer = getattr(processor, "tokenizer", processor)
    eos_ids: set[int] = set()
    raw_eos = getattr(model.generation_config, "eos_token_id", None) or getattr(
        tokenizer, "eos_token_id", None
    )
    if isinstance(raw_eos, int):
        eos_ids.add(raw_eos)
    elif isinstance(raw_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in raw_eos)

    meta_rows = load_jsonl(metadata_jsonl)
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = next(model.parameters()).device

    with out_path.open("w", encoding="utf-8") as out_f:
        for meta in meta_rows:
            sample_id = str(meta["id"])
            img_path = Path(str(meta["image_path"]))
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
            msgs_noisy = _build_chat_messages(noisy_im, prompt_variant)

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

            inputs_clean = processor(text=[prompt_text], images=[clean_im], return_tensors="pt").to(device)
            inputs_noisy = processor(text=[prompt_text], images=[noisy_im], return_tensors="pt").to(device)
            _ = msgs_noisy  # cùng cấu trúc prompt, khác tensor pixel ảnh

            generated_ids: list[int] = []
            t0 = time.perf_counter()

            with torch.inference_mode():
                out_c = model(**inputs_clean, use_cache=True)
                out_n = model(**inputs_noisy, use_cache=True)
                past_c = out_c.past_key_values
                past_n = out_n.past_key_values
                next_logits_c = out_c.logits[:, -1, :]
                next_logits_n = out_n.logits[:, -1, :]

                attn_c = inputs_clean.get("attention_mask")
                attn_n = inputs_noisy.get("attention_mask")

                for _step in range(cfg.max_new_tokens):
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
                    if attn_c is not None:
                        ones_c = torch.ones((attn_c.shape[0], 1), dtype=attn_c.dtype, device=device)
                        attn_c = torch.cat([attn_c, ones_c], dim=-1)
                        step_kwargs_c["attention_mask"] = attn_c
                    if attn_n is not None:
                        ones_n = torch.ones((attn_n.shape[0], 1), dtype=attn_n.dtype, device=device)
                        attn_n = torch.cat([attn_n, ones_n], dim=-1)
                        step_kwargs_n["attention_mask"] = attn_n

                    out_c = model(**step_kwargs_c)
                    out_n = model(**step_kwargs_n)
                    past_c = out_c.past_key_values
                    past_n = out_n.past_key_values
                    next_logits_c = out_c.logits[:, -1, :]
                    next_logits_n = out_n.logits[:, -1, :]

            latency_s = time.perf_counter() - t0
            raw_decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
            pred_text, reasoning_text = split_thinking_output(raw_decoded)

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
    ap.add_argument("--no-4bit", action="store_true", help="Tắt lượng tử hóa 4-bit bitsandbytes, nạp BF16/FP32.")
    ap.add_argument("--method-name", default=None, help="Ghi đè nhãn trường `method` trong JSONL.")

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

    out_path = run_vcd_hf_dataset(
        args.metadata_jsonl,
        args.output_jsonl,
        model_name=args.model,
        weights_dir=args.weights_dir,
        prompt_variant=args.prompt_variant,
        enable_thinking=bool(args.thinking),
        vcd_config=cfg,
        load_in_4bit=not args.no_4bit,
        method_name=args.method_name,
    )
    print(f"[M3 VCD | alpha={cfg.alpha} beta={cfg.beta} mode={cfg.perturbation}] Hoàn tất -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
