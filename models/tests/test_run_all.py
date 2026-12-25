"""Unit tests for run_all.py pipeline isolation, M3 multi-perturbation, and strict eval flags."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import run_all  # noqa: E402


class TestRunAllPipeline(unittest.TestCase):
    def test_profile_paths_isolate_full1000_from_pilot200(self) -> None:
        base = REPO / "data" / "generated"
        pilot_meta = run_all.resolve_metadata_path(run_all.PROFILES["pilot200"], base)
        full_meta = run_all.resolve_metadata_path(run_all.PROFILES["full1000"], base)
        smoke_meta = run_all.resolve_metadata_path(run_all.PROFILES["smoke20"], base)
        real_meta = run_all.resolve_metadata_path(run_all.PROFILES["real40"], base)

        self.assertEqual(pilot_meta, base / "metadata.jsonl")
        self.assertEqual(full_meta, base / "full1000" / "metadata.jsonl")
        self.assertEqual(smoke_meta, base / "metadata_smoke20.jsonl")
        self.assertEqual(real_meta, REPO / "data" / "real" / "labels.jsonl")
        self.assertNotEqual(pilot_meta, full_meta)
        self.assertEqual(
            run_all.resolve_data_dir(run_all.PROFILES["full1000"], base),
            base / "full1000",
        )

    def test_step_data_regenerates_on_row_count_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            full_dir = base / "full1000"
            full_dir.mkdir(parents=True)
            meta = full_dir / "metadata.jsonl"
            meta.write_text('{"id": "1"}\n{"id": "2"}\n', encoding="utf-8")

            recorded: list[list[str]] = []

            def fake_run(cmd, *, dry_run, label):
                recorded.append([label, *[str(x) for x in cmd]])

            with patch.object(run_all, "_run_step_cmd", side_effect=fake_run):
                run_all.step_data(
                    "python",
                    run_all.PROFILES["full1000"],
                    base,
                    seed=2026,
                    skip_fetch_assets=True,
                    force_regenerate=False,
                    dry_run=False,
                )

            labels = [entry[0] for entry in recorded]
            self.assertIn("data:generate", labels)
            self.assertIn("data:validate", labels)
            gen_cmd = next(entry for entry in recorded if entry[0] == "data:generate")
            self.assertIn(str(full_dir), gen_cmd)
            self.assertIn("200", gen_cmd)

    def test_step_m3_skip_existing_and_multiple_perturbations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            existing = run_all.m3_output_path(
                raw_dir, "qianfan", "baseline", "diffusion_noise", "nothink", "smoke20"
            )
            existing.write_text('{"id": "x"}\n', encoding="utf-8")

            recorded: list[str] = []

            def fake_run(cmd, *, dry_run, label):
                recorded.append(label)

            with patch.object(run_all, "_run_step_cmd", side_effect=fake_run):
                produced = run_all.step_m3(
                    "python",
                    [run_all.MODEL_BY_SLUG["qianfan"]],
                    raw_dir / "meta.jsonl",
                    raw_dir,
                    tag="smoke20",
                    perturbations=("diffusion_noise", "glyph_blur", "blank"),
                    alpha=1.0,
                    beta=0.1,
                    max_tokens=512,
                    skip_existing=True,
                    dry_run=False,
                )

            self.assertEqual(len(produced), 3)
            self.assertEqual(
                recorded,
                ["m3:qianfan:glyph_blur", "m3:qianfan:blank"],
            )

    def test_defaults_and_strict_ids_in_eval(self) -> None:
        args = run_all.build_arg_parser().parse_args([])
        self.assertEqual(
            args.m2_strategies,
            "prefer_direct,anti_override,char_guard,prefer_think",
        )
        self.assertEqual(args.m2_prompts, "baseline")

        recorded: list[tuple[str, list[str]]] = []

        def fake_run(cmd, *, dry_run, label):
            recorded.append((label, [str(x) for x in cmd]))

        with patch.object(run_all, "_run_step_cmd", side_effect=fake_run):
            run_all.step_eval(
                "python",
                Path("data/generated/metadata_smoke20.jsonl"),
                [Path("results/raw/qianfan_baseline_nothink_smoke20.jsonl")],
                Path("results/tables"),
                Path("results/figures"),
                tag="smoke20",
                dry_run=True,
            )

        metrics_cmds = [cmd for label, cmd in recorded if label.startswith("eval:metrics") or label.startswith("eval:by_")]
        self.assertEqual(len(metrics_cmds), 3)
        for cmd in metrics_cmds:
            self.assertIn("--strict-ids", cmd)
        labels = [label for label, _cmd in recorded]
        self.assertIn("eval:taxonomy:smoke20", labels)

    def test_step_infer_and_m3_resume_partial_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            partial_inf = run_all.raw_output_path(
                raw_dir, "qwen35", "baseline", "nothink", "full1000"
            )
            partial_inf.write_text('{"id": "1"}\n', encoding="utf-8")

            partial_m3 = run_all.m3_output_path(
                raw_dir, "qwen35", "baseline", "diffusion_noise", "nothink", "real40"
            )
            partial_m3.write_text('{"id": "1"}\n{"id": "2"}\n', encoding="utf-8")

            recorded: list[tuple[str, list[str]]] = []

            def fake_run(cmd, *, dry_run, label):
                recorded.append((label, [str(x) for x in cmd]))

            with patch.object(run_all, "_run_step_cmd", side_effect=fake_run):
                run_all.step_infer(
                    "python",
                    [run_all.MODEL_BY_SLUG["qwen35"]],
                    ["baseline"],
                    raw_dir / "meta.jsonl",
                    raw_dir,
                    tag="full1000",
                    max_tokens_direct=512,
                    max_tokens_think=1024,
                    expected_rows=10,
                    skip_existing=True,
                    dry_run=False,
                )
                run_all.step_m3(
                    "python",
                    [run_all.MODEL_BY_SLUG["qwen35"]],
                    raw_dir / "meta.jsonl",
                    raw_dir,
                    tag="real40",
                    perturbations=("diffusion_noise",),
                    alpha=1.0,
                    beta=0.1,
                    max_tokens=512,
                    expected_rows=10,
                    skip_existing=True,
                    dry_run=False,
                )

            by_label = dict(recorded)
            self.assertIn("--resume", by_label["infer:qwen35:baseline:nothink"])
            self.assertNotIn("--resume", by_label["infer:qwen35:baseline:think"])
            self.assertIn("--resume", by_label["m3:qwen35:diffusion_noise"])


if __name__ == "__main__":
    unittest.main()
