"""Unit tests (CPU-only) cho wrapper live GPU `demo/live_inference.py`."""

from __future__ import annotations

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from demo import live_inference


class TestLiveInference(unittest.TestCase):
    def tearDown(self) -> None:
        live_inference._RUNNER_STATE.update(
            {"model": None, "backend": None, "runner": None, "quantization": None}
        )

    def test_invalid_model_raises_value_error(self) -> None:
        img = Image.new("RGB", (64, 32), color=(255, 255, 255))
        with self.assertRaises(ValueError):
            live_inference.run_live_single_image(img, model="unknown/model-99B")

    def test_is_live_gpu_available_uses_device_key(self) -> None:
        with patch.object(
            live_inference,
            "detect_hardware_profile",
            return_value={
                "device": "cuda",
                "gpu_name": "NVIDIA GeForce RTX 4060 Laptop GPU",
                "vram_total_gib": 7.996,
            },
        ), patch("importlib.util.find_spec", return_value=object()):
            ok, msg = live_inference.is_live_gpu_available()
        self.assertTrue(ok)
        self.assertIn("RTX 4060", msg)

        with patch.object(
            live_inference,
            "detect_hardware_profile",
            return_value={"device": "cpu", "gpu_name": None, "vram_total_gib": None},
        ):
            ok_cpu, msg_cpu = live_inference.is_live_gpu_available()
        self.assertFalse(ok_cpu)
        self.assertIn("không có GPU", msg_cpu)

    def test_fallback_when_no_gpu_available(self) -> None:
        img = Image.new("RGB", (64, 32), color=(255, 255, 255))
        with patch.object(
            live_inference,
            "is_live_gpu_available",
            return_value=(False, "Máy hiện tại không có GPU CUDA khả dụng."),
        ):
            res = live_inference.run_live_single_image(
                img,
                model="Qwen/Qwen3.5-4B",
                reference_text="Trường Trung học Phổ thôn",
            )
        self.assertEqual(res["status"], "fallback_no_gpu")
        self.assertFalse(res["gpu_available"])
        self.assertIn("không có GPU", res["reason"])
        self.assertIsNotNone(res["oov_risk"])

    def test_select_live_backend_respects_vram_and_packages(self) -> None:
        with (
            patch.object(live_inference, "_has_vllm", return_value=True),
            patch.object(live_inference, "_has_hf_4bit", return_value=True),
            patch.object(
                live_inference,
                "_query_nvidia_smi",
                return_value={"vram_free_gib": 5.85, "vram_total_gib": 7.996},
            ),
        ):
            self.assertEqual(live_inference._select_live_backend("auto"), "hf_4bit")

        with (
            patch.object(live_inference, "_has_vllm", return_value=True),
            patch.object(live_inference, "_has_hf_4bit", return_value=True),
            patch.object(
                live_inference,
                "_query_nvidia_smi",
                return_value={"vram_free_gib": 6.80, "vram_total_gib": 7.996},
            ),
        ):
            self.assertEqual(live_inference._select_live_backend("auto"), "vllm")

        with (
            patch.object(live_inference, "_has_vllm", return_value=False),
            patch.object(live_inference, "_has_hf_4bit", return_value=True),
            patch.object(
                live_inference,
                "_query_nvidia_smi",
                return_value={"vram_free_gib": 7.50, "vram_total_gib": 7.996},
            ),
        ):
            self.assertEqual(live_inference._select_live_backend("auto"), "hf_4bit")

        with (
            patch.object(live_inference, "_has_vllm", return_value=False),
            patch.object(live_inference, "_has_hf_4bit", return_value=False),
        ):
            self.assertIsNone(live_inference._select_live_backend("auto"))

    def test_parse_thinking_light_parity(self) -> None:
        # Qwen3.5: thiếu </think> xem như suy luận cắt ngang -> answer rỗng
        r_qwen, a_qwen = live_inference._parse_thinking_light(
            "Step 1: inspect word...", True, model_family="qwen3_5"
        )
        self.assertEqual(r_qwen, "Step 1: inspect word...")
        self.assertEqual(a_qwen, "")

        # Qianfan-OCR: đầu ra không thẻ <think>/layout hợp lệ -> trả trực tiếp
        r_qf, a_qf = live_inference._parse_thinking_light(
            "Đỗ Thị Huyên", True, model_family="qianfan_ocr"
        )
        self.assertIsNone(r_qf)
        self.assertEqual(a_qf, "Đỗ Thị Huyên")

        # Qianfan-OCR có thẻ layout nhưng thiếu </think> -> đưa vào reasoning
        r_qf2, a_qf2 = live_inference._parse_thinking_light(
            "<box><COORD_1></box> Đỗ Thị Huyên", True, model_family="qianfan_ocr"
        )
        self.assertIsNotNone(r_qf2)
        self.assertEqual(a_qf2, "")

        # Đóng </think> bình thường
        r_ok, a_ok = live_inference._parse_thinking_light(
            "<think>check diacritic</think>Phiếu báo điễm", True, model_family="qwen3_5"
        )
        self.assertEqual(r_ok, "check diacritic")
        self.assertEqual(a_ok, "Phiếu báo điễm")

    def test_mocked_gpu_pipeline_and_dual_fast_gate(self) -> None:
        img = Image.new("RGB", (128, 48), color=(255, 255, 255))

        fake_responses = {
            ("baseline", False): SimpleNamespace(
                text="Trường Trung học Phổ thông",
                reasoning=None,
                prompt_tokens=80,
                completion_tokens=6,
                latency_s=0.45,
                tokens_per_second=13.3,
            ),
            ("m1_verbatim_vi", False): SimpleNamespace(
                text="Trường Trung học Phổ thôn",
                reasoning=None,
                prompt_tokens=110,
                completion_tokens=6,
                latency_s=0.42,
                tokens_per_second=14.2,
            ),
            ("baseline", True): SimpleNamespace(
                text="Trường Trung học Phổ thôn",
                reasoning='Sixth word: "thôn" clearly has no g at the end.',
                prompt_tokens=80,
                completion_tokens=48,
                latency_s=2.85,
                tokens_per_second=16.8,
            ),
        }

        def fake_run_inference(_runner, *, images, prompt_variant, enable_thinking, max_tokens):
            del images, max_tokens
            return fake_responses[(prompt_variant, enable_thinking)]

        fake_runners_mod = types.ModuleType("models.runners")
        fake_runners_mod.run_inference = fake_run_inference  # type: ignore[attr-defined]
        fake_runners_mod.close_runner = lambda _r: None  # type: ignore[attr-defined]

        with (
            patch.object(
                live_inference,
                "is_live_gpu_available",
                return_value=(True, "NVIDIA GeForce RTX 4060 Laptop GPU (8.00 GiB VRAM)"),
            ),
            patch.object(live_inference, "_select_live_backend", return_value="vllm"),
            patch.object(
                live_inference, "get_or_load_runner", return_value=("vllm", object())
            ),
            patch.dict(sys.modules, {"models.runners": fake_runners_mod}),
        ):
            live_inference._RUNNER_STATE["quantization"] = "fp8_per_tensor"
            res = live_inference.run_live_single_image(
                img,
                model="Qwen/Qwen3.5-4B",
                reference_text="Trường Trung học Phổ thôn",
            )

        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["backend"], "vllm")
        self.assertTrue(res["gpu_available"])
        self.assertEqual(res["baseline_nothink"]["prediction"], "Trường Trung học Phổ thông")
        self.assertEqual(res["m1_verbatim_vi"]["prediction"], "Trường Trung học Phổ thôn")
        self.assertEqual(res["baseline_think"]["prediction"], "Trường Trung học Phổ thôn")
        self.assertEqual(res["m2_anti_override"]["prediction"], "Trường Trung học Phổ thôn")
        self.assertTrue(res["m2_selective"]["think_called"])
        self.assertEqual(res["m2_selective"]["prediction"], "Trường Trung học Phổ thôn")
        self.assertGreater(res["baseline_nothink"]["cer"], 0.0)
        self.assertEqual(res["m1_verbatim_vi"]["cer"], 0.0)
        self.assertEqual(res["m2_selective"]["cer"], 0.0)

        # Kiểm tra release_live_runner xóa sạch cache
        live_inference._RUNNER_STATE["model"] = "Qwen/Qwen3.5-4B"
        live_inference._RUNNER_STATE["backend"] = "vllm"
        live_inference._RUNNER_STATE["runner"] = object()
        with patch.dict(sys.modules, {"models.runners": fake_runners_mod}):
            live_inference.release_live_runner()
        self.assertIsNone(live_inference._RUNNER_STATE["runner"])
        self.assertIsNone(live_inference._RUNNER_STATE["model"])
        self.assertIsNone(live_inference._RUNNER_STATE["backend"])

    def test_get_or_load_runner_reuses_warm_vllm_when_auto_even_with_low_free_vram(
        self,
    ) -> None:
        sentinel_runner = object()
        live_inference._RUNNER_STATE.update(
            {
                "model": "Qwen/Qwen3.5-4B",
                "backend": "vllm",
                "runner": sentinel_runner,
                "quantization": "fp8_per_tensor",
            }
        )
        with (
            patch.object(
                live_inference,
                "_query_nvidia_smi",
                return_value={"vram_free_gib": 1.5, "vram_total_gib": 8.0},
            ),
            patch.object(live_inference, "release_live_runner") as mock_release,
            patch.object(live_inference, "_select_live_backend") as mock_select,
        ):
            backend_used, runner = live_inference.get_or_load_runner(
                "Qwen/Qwen3.5-4B", backend="auto"
            )
        self.assertEqual(backend_used, "vllm")
        self.assertIs(runner, sentinel_runner)
        mock_release.assert_not_called()
        mock_select.assert_not_called()

    def test_get_or_load_runner_releases_before_selecting_backend_on_model_switch(
        self,
    ) -> None:
        events: list[str] = []
        vram_state = {"free": 1.5}
        new_runner = object()

        live_inference._RUNNER_STATE.update(
            {
                "model": "Qwen/Qwen3.5-4B",
                "backend": "vllm",
                "runner": object(),
                "quantization": "fp8_per_tensor",
            }
        )

        def fake_release(*, wait_for_vram: bool = True, max_wait_s: float = 6.0) -> None:
            del max_wait_s
            self.assertTrue(wait_for_vram)
            events.append("release")
            vram_state["free"] = 6.9
            live_inference._RUNNER_STATE.update(
                {"model": None, "backend": None, "runner": None, "quantization": None}
            )

        def fake_select(requested: str = "auto") -> str:
            events.append(f"select:{requested}:free={vram_state['free']}")
            return "vllm" if vram_state["free"] >= live_inference.VLLM_MIN_FREE_VRAM_GIB else "hf_4bit"

        fake_runners_mod = types.ModuleType("models.runners")
        fake_runners_mod.get_runner = lambda _m, config=None: new_runner  # type: ignore[attr-defined]
        fake_cfg = SimpleNamespace(quantization="mxfp4_w4a16")

        with (
            patch.object(live_inference, "release_live_runner", side_effect=fake_release),
            patch.object(live_inference, "_select_live_backend", side_effect=fake_select),
            patch.object(live_inference, "_build_single_image_config", return_value=fake_cfg),
            patch.object(live_inference, "ensure_runtime_env"),
            patch.dict(sys.modules, {"models.runners": fake_runners_mod}),
        ):
            backend_used, runner = live_inference.get_or_load_runner(
                "baidu/Qianfan-OCR", backend="auto"
            )

        self.assertEqual(events, ["release", "select:auto:free=6.9"])
        self.assertEqual(backend_used, "vllm")
        self.assertIs(runner, new_runner)
        self.assertEqual(live_inference._RUNNER_STATE["model"], "baidu/Qianfan-OCR")
        self.assertEqual(live_inference._RUNNER_STATE["backend"], "vllm")
        self.assertEqual(live_inference._RUNNER_STATE["quantization"], "mxfp4_w4a16")

    def test_release_live_runner_waits_for_vllm_vram_reclaim(self) -> None:
        old_runner = object()
        closed: list[object] = []
        live_inference._RUNNER_STATE.update(
            {
                "model": "Qwen/Qwen3.5-4B",
                "backend": "vllm",
                "runner": old_runner,
                "quantization": "fp8_per_tensor",
            }
        )

        fake_runners_mod = types.ModuleType("models.runners")
        fake_runners_mod.close_runner = lambda r: closed.append(r)  # type: ignore[attr-defined]
        smi_seq = iter(
            [
                {"vram_free_gib": 1.5, "vram_total_gib": 8.0},
                {"vram_free_gib": 1.6, "vram_total_gib": 8.0},
                {"vram_free_gib": 6.8, "vram_total_gib": 8.0},
            ]
        )

        with (
            patch.dict(sys.modules, {"models.runners": fake_runners_mod}),
            patch.object(
                live_inference,
                "_query_nvidia_smi",
                side_effect=lambda: next(smi_seq),
            ),
            patch.object(live_inference.time, "sleep") as mock_sleep,
        ):
            live_inference.release_live_runner()

        self.assertEqual(closed, [old_runner])
        self.assertIsNone(live_inference._RUNNER_STATE["runner"])
        mock_sleep.assert_called_once()


if __name__ == "__main__":
    unittest.main()
