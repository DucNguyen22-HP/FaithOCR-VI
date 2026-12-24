"""Test đơn vị cho phương pháp M3 `methods/vcd.py` (Visual Contrastive Decoding - Task D).

Chạy được bằng cả hai cách (không cần GPU):
    pytest methods/tests/test_vcd.py -q
    python -m unittest discover -s methods/tests -p "test_vcd.py" -v
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from methods.vcd import (  # noqa: E402
    VCDConfig,
    compute_diffusion_alpha_bar,
    compute_vcd_logits_numpy,
    main as cli_main,
    perturb_image_for_vcd,
    resolve_local_or_hub_model_path,
    select_next_token_numpy,
    split_thinking_output,
)


def _make_synthetic_ocr_image(width: int = 240, height: int = 80) -> Image.Image:
    """Tạo ảnh nền trắng có nét đen đậm mô phỏng dòng chữ OCR."""
    img = Image.new("RGB", (width, height), color=(250, 250, 250))
    draw = ImageDraw.Draw(img)
    for x in range(20, 210, 18):
        draw.rectangle([x, 22, x + 10, 58], fill=(15, 15, 15))
    return img


class TestVisualPerturbations(unittest.TestCase):
    def test_diffusion_alpha_bar_properties(self) -> None:
        self.assertEqual(compute_diffusion_alpha_bar(noise_step=0), 1.0)
        a_200 = compute_diffusion_alpha_bar(noise_step=200)
        a_500 = compute_diffusion_alpha_bar(noise_step=500)
        a_900 = compute_diffusion_alpha_bar(noise_step=900)
        self.assertGreater(1.0, a_200)
        self.assertGreater(a_200, a_500)
        self.assertGreater(a_500, a_900)
        self.assertGreater(a_900, 0.0)

        with self.assertRaises(ValueError):
            compute_diffusion_alpha_bar(noise_step=1200, num_steps=1000)

    def test_perturbation_reproducibility_and_dimensions(self) -> None:
        src = _make_synthetic_ocr_image()

        p1 = perturb_image_for_vcd(src, mode="diffusion_noise", noise_step=500, seed=2026)
        p2 = perturb_image_for_vcd(src, mode="diffusion_noise", noise_step=500, seed=2026)
        p3 = perturb_image_for_vcd(src, mode="diffusion_noise", noise_step=500, seed=9999)

        self.assertEqual(p1.size, src.size)
        np.testing.assert_array_equal(np.asarray(p1), np.asarray(p2))
        self.assertFalse(np.array_equal(np.asarray(p1), np.asarray(p3)))

    def test_glyph_blur_and_blank_reduce_stroke_contrast(self) -> None:
        src = _make_synthetic_ocr_image()
        src_std = float(np.asarray(src, dtype=np.float32).std())

        blurred = perturb_image_for_vcd(src, mode="glyph_blur", blur_radius=12.0)
        blank = perturb_image_for_vcd(src, mode="blank")

        self.assertEqual(blurred.size, src.size)
        self.assertEqual(blank.size, src.size)
        self.assertLess(float(np.asarray(blurred, dtype=np.float32).std()), src_std * 0.5)
        self.assertAlmostEqual(float(np.asarray(blank, dtype=np.float32).std()), 0.0, places=5)


class TestVCDLogitsMath(unittest.TestCase):
    def test_vcd_suppresses_language_prior_and_enforces_apc(self) -> None:
        """Mô phỏng ngữ cảnh 'Trường Trung học Phổ ...':
        - Token 0 ('thông'): xác suất cao ở cả ảnh thật (4.0) lẫn ảnh nhiễu (4.2) do tiên nghiệm mạnh.
        - Token 1 ('thôn'): thấp hơn chút ở ảnh thật (3.7) nhưng rất thấp ở ảnh nhiễu (0.2) vì cần nhìn nét chữ.
        - Token 2 ('@@@'): token rác rất thấp ở ảnh thật (-6.0) nhưng cực thấp ở ảnh nhiễu (-15.0) -> phải bị APC cắt bỏ.
        """
        logits_orig = np.array([4.0, 3.7, -6.0])
        logits_noisy = np.array([4.2, 0.2, -15.0])

        # Giải mã chuẩn (alpha = 0) sẽ chọn nhầm Token 0 ('thông' - ghi đè!)
        std_scores = compute_vcd_logits_numpy(logits_orig, logits_noisy, alpha=0.0, beta=0.1)
        self.assertEqual(select_next_token_numpy(std_scores, temperature=0.0), 0)
        self.assertTrue(math.isinf(std_scores[2]) and std_scores[2] < 0)

        # Giải mã VCD (alpha = 1.0, beta = 0.1) phạt 'thông' và chọn đúng Token 1 ('thôn'), đồng thời chặn Token 2
        vcd_scores = compute_vcd_logits_numpy(logits_orig, logits_noisy, alpha=1.0, beta=0.1)
        self.assertTrue(math.isinf(vcd_scores[2]) and vcd_scores[2] < 0)
        self.assertEqual(select_next_token_numpy(vcd_scores, temperature=0.0), 1)

    def test_batched_logits_and_validation(self) -> None:
        a = np.array([[2.0, 1.0, -5.0], [1.0, 3.0, 2.8]])
        b = np.array([[2.1, 0.0, -4.0], [1.0, 3.1, 0.1]])
        out = compute_vcd_logits_numpy(a, b, alpha=0.8, beta=0.2)
        self.assertEqual(out.shape, (2, 3))

        with self.assertRaises(ValueError):
            compute_vcd_logits_numpy(a, b[:, :2])
        with self.assertRaises(ValueError):
            VCDConfig(alpha=-0.5)
        with self.assertRaises(ValueError):
            VCDConfig(beta=0.0)


class TestThinkingSplitAndCLI(unittest.TestCase):
    def test_split_thinking_output_variants(self) -> None:
        pred, reason = split_thinking_output("<think>Phân tích từng chữ</think>\nTrường Trung học Phổ thôn")
        self.assertEqual(pred, "Trường Trung học Phổ thôn")
        self.assertEqual(reason, "Phân tích từng chữ")

        # Lỗi thiếu thẻ đóng </think> kiểu Qianfan-OCR câu ngắn
        pred_unclosed, reason_unclosed = split_thinking_output("<think>Một thập kỷ có 100 năm.")
        self.assertEqual(pred_unclosed, "Một thập kỷ có 100 năm.")
        self.assertEqual(reason_unclosed, "Một thập kỷ có 100 năm.")

        # Chế độ nothink
        pred_direct, reason_direct = split_thinking_output("  Ngô Thị Hòe  ")
        self.assertEqual(pred_direct, "Ngô Thị Hòe")
        self.assertIsNone(reason_direct)

        # Qwen3.5 think: suy luận chưa đóng thẻ </think> không được rò vào prediction
        pred_qwen, reason_qwen = split_thinking_output(
            "Let me examine each character carefully...",
            enable_thinking=True,
            model_family="qwen3_5",
        )
        self.assertEqual(pred_qwen, "")
        self.assertEqual(reason_qwen, "Let me examine each character carefully...")

        # Qianfan-OCR think: văn bản thuần không thẻ vẫn trả trực tiếp làm prediction
        pred_qf_plain, reason_qf_plain = split_thinking_output(
            "Trường Trung học Phổ thôn",
            enable_thinking=True,
            model_family="qianfan_ocr",
        )
        self.assertEqual(pred_qf_plain, "Trường Trung học Phổ thôn")
        self.assertIsNone(reason_qf_plain)

        # Qianfan-OCR think: đầu ra có thẻ layout nhưng thiếu </think> phải tách sang reasoning
        pred_qf_layout, reason_qf_layout = split_thinking_output(
            "<box><COORD_1><COORD_2></box><brief>\"Phổ thôn\"</brief>",
            enable_thinking=True,
            model_family="qianfan_ocr",
        )
        self.assertEqual(pred_qf_layout, "Phổ thôn")
        self.assertIn("<box>", reason_qf_layout or "")

    def test_cli_preview_image_and_local_path_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_img = tmp_path / "in.png"
            out_img = tmp_path / "out_vcd.png"
            _make_synthetic_ocr_image().save(in_img)

            rc = cli_main(
                [
                    "--preview-image",
                    str(in_img),
                    "--preview-out",
                    str(out_img),
                    "--perturbation",
                    "glyph_blur",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_img.is_file())

            # Kiểm tra ưu tiên thư mục weights local khi có config.json
            local_model_dir = tmp_path / "Qwen" / "Qwen3.5-4B"
            local_model_dir.mkdir(parents=True)
            (local_model_dir / "config.json").write_text("{}", encoding="utf-8")
            self.assertEqual(
                resolve_local_or_hub_model_path("Qwen/Qwen3.5-4B", weights_dir=tmp_path),
                str(local_model_dir),
            )
            self.assertEqual(
                resolve_local_or_hub_model_path("baidu/Qianfan-OCR", weights_dir=tmp_path),
                "baidu/Qianfan-OCR",
            )


if __name__ == "__main__":
    unittest.main()
