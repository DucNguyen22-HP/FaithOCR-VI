"""Kiểm tra phân loại lỗi và thống kê trên dữ liệu nhỏ có kết quả biết trước."""

import csv
import json
import tempfile
import unittest
import unicodedata
from pathlib import Path

from eval import plots, stats
from eval.metrics import (
    aggregate_evaluations, diacritic_errors, evaluate_sample, extract_aligned_span, write_summary_csv,
)
from eval.stats import analyze, analyze_rq2, bootstrap, index_samples, paired_tests


def sample(i, *, base=None, override=False, control=False, mode="think",
           method="baseline", distance=0, length=10):
    return dict(id=str(i), base_id=base, model="test", method=method, mode=mode,
                is_control=control, is_override=override, gt="x" * length,
                char_distance=distance, char_ref_len=length, cer=distance / length,
                word_distance=int(distance > 0), word_ref_len=1)


class TestDiacritics(unittest.TestCase):
    def test_nfd_and_case(self):
        self.assertEqual(diacritic_errors("Đường", unicodedata.normalize("NFD", "đường")), (0, 0))

    def test_tone_modifier_and_both(self):
        self.assertEqual(diacritic_errors("giử", "giữ"), (1, 0))
        self.assertEqual(diacritic_errors("khếp", "khép"), (0, 1))
        self.assertEqual(diacritic_errors("đậm", "dám"), (1, 2))
        self.assertEqual(diacritic_errors("tôi", "toi"), (0, 1))

    def test_unrelated_edits(self):
        self.assertEqual(diacritic_errors("ô", "a"), (0, 0))
        self.assertEqual(diacritic_errors("ếch", ""), (0, 0))
        self.assertEqual(diacritic_errors("thế", "A thế!"), (0, 0))


class TestStatistics(unittest.TestCase):
    def test_cluster_resampling_and_exclusion(self):
        rows = [sample(1, base="a", override=True), sample(2, base="a"),
                sample(3, base="b", override=True), sample(4, control=True)]
        result = bootstrap(rows, "override_rate")
        self.assertEqual(result, (2/3, .5, 1., 2))
        self.assertEqual(bootstrap(list(reversed(rows)), "override_rate"), result)
        self.assertEqual(bootstrap(rows, "cer_control"), (0., None, None, 1))

    def test_micro_not_macro(self):
        rows = [sample(1, distance=1, length=1), sample(2, length=9)]
        self.assertEqual(bootstrap(rows, "cer_micro")[0], .1)
        self.assertEqual(bootstrap(rows, "cer_control"), (None, None, None, 0))

    def test_mcnemar_id_intersection_and_direction(self):
        a = {i: sample(i) for i in range(7)}
        b = {i: sample(i, override=True, distance=1) for i in reversed(range(1, 8))}
        result = paired_tests(a, b)
        self.assertEqual((result["n_pairs"], result["n_left_only"], result["n_right_only"]), (6, 1, 1))
        self.assertEqual(result["override_added"], 6)
        self.assertEqual(result["mcnemar_p"], 2/64)
        self.assertAlmostEqual(result["wilcoxon_cer_p"], 2/64)
        self.assertEqual(result["delta_override_rate"], 1)
        self.assertEqual(result["lo_override_rate"], 1)
        self.assertEqual(result["hi_override_rate"], 1)
        self.assertEqual(result["cluster_override_improved"], 0)
        self.assertEqual(result["cluster_override_worsened"], 6)
        self.assertAlmostEqual(result["cluster_sign_p"], 2 / 64)

    def test_cluster_sign_test_groups_same_base_id(self):
        # 5 ảnh thuộc cùng base_id 'b1' chỉ tính là 1 cụm xấu đi, tránh nhân cỡ mẫu
        a = {i: sample(i, base="b1", override=False) for i in range(5)}
        b = {i: sample(i, base="b1", override=True, distance=1) for i in range(5)}
        res = paired_tests(a, b)
        self.assertEqual(res["override_added"], 5)
        self.assertAlmostEqual(res["mcnemar_p"], 2 / 32)
        self.assertEqual(res["cluster_override_improved"], 0)
        self.assertEqual(res["cluster_override_worsened"], 1)
        self.assertEqual(res["cluster_sign_p"], 1.0)

    def test_control_only_and_no_pairs(self):
        a = {1: sample(1, control=True)}
        self.assertIsNone(paired_tests(a, a)["mcnemar_p"])
        self.assertEqual(paired_tests(a, a)["wilcoxon_cer_p"], 1.)
        self.assertIsNone(paired_tests(a, {})["wilcoxon_cer_p"])

    def test_duplicate_and_different_labels(self):
        with self.assertRaises(ValueError):
            index_samples([sample(1), sample(1)])
        with self.assertRaises(ValueError):
            paired_tests({1: sample(1)}, {1: sample(1, control=True)})

    def test_method_comparisons(self):
        rows = [sample(1), sample(1, mode="nothink"), sample(1, method="m1_verbatim_vi"),
                sample(1, method="m2", mode="crosscheck"), sample(1, method="m3", mode="nothink")]
        intervals, tests = analyze(rows)
        self.assertEqual(len(intervals), 25)
        self.assertEqual({(t["mode_a"], t["method_b"]) for t in tests},
                         {("nothink", "baseline"), ("think", "m1_verbatim_vi"),
                          ("nothink", "m2"), ("think", "m2"), ("nothink", "m3")})

    def test_rq2_subgroup_bootstrap_intervals(self):
        rows = [
            dict(sample(1, base="m1", override=True), anomaly_type="misspelling", difficulty="clean"),
            dict(sample(2, base="m1", override=True), anomaly_type="misspelling", difficulty="blur"),
            dict(sample(3, base="m2", override=False), anomaly_type="misspelling", difficulty="clean"),
            dict(sample(4, base="m2", override=False), anomaly_type="misspelling", difficulty="blur"),
            dict(sample(5, base="c1", override=False), anomaly_type="code", difficulty="clean"),
            dict(sample(6, base="ctrl1", control=True), anomaly_type="misspelling", difficulty="clean"),
        ]
        rq2 = analyze_rq2(rows, repeats=200, seed=2026)
        by_key = {(r["group_by"], r["group_value"], r["metric"]): r for r in rq2}

        mis_ov = by_key[("anomaly_type", "misspelling", "override_rate")]
        self.assertEqual(mis_ov["n_anomaly"], 4)
        self.assertEqual(mis_ov["n_control"], 1)
        self.assertEqual(mis_ov["n_override"], 2)
        self.assertEqual(mis_ov["n_base"], 2)
        self.assertAlmostEqual(mis_ov["estimate"], 0.5)
        self.assertEqual((mis_ov["ci_low"], mis_ov["ci_high"]), (0.0, 1.0))

        clean_ov = by_key[("difficulty", "clean", "override_rate")]
        self.assertEqual(clean_ov["n_anomaly"], 3)
        self.assertEqual(clean_ov["n_override"], 1)
        self.assertEqual(clean_ov["n_base"], 3)
        self.assertAlmostEqual(clean_ov["estimate"], 1 / 3)


class TestAnalysisPipeline(unittest.TestCase):
    def test_truncated_receipt_retains_first_amount(self):
        ref = "Nước suối: 4 x 10.000 = 60.000 đ\nPhở bò: 3 x 45.000 = 135.000 đ\nTổng cộng: 175.000 đ"
        hyp = "Nước suối: 4 x 10.000 = 60.000 ₫"
        start = ref.index("60.000")
        self.assertEqual(extract_aligned_span(ref, hyp, start, start + 6), "60.000")

    def test_stats_and_plots_cli(self):
        rows = []
        for i, gt in enumerate(["khếp", "giử", "x"]):
            meta = dict(id=str(i), image_path="test.png", gt=gt, plausible=["khách", "giữ", "x"][i],
                        anomaly_type="nonword", difficulty="clean", is_control=i == 2, seed=1)
            for mode in ("think", "nothink"):
                pred = dict(id=str(i), model="test", method="baseline", mode=mode,
                            prediction=["khép", "giữ", ""][i] if mode == "think" else gt,
                            num_tokens=3, latency_s=.5, reasoning=gt)
                rows.append(evaluate_sample(meta, pred))
        summary = aggregate_evaluations(rows)
        self.assertEqual(summary[1]["tone_errors"], 1)
        self.assertEqual(summary[1]["modifier_errors"], 1)
        self.assertEqual(summary[1]["n_empty"], 1)
        self.assertEqual(summary[1]["n_empty_reasoning_exact"], 1)
        self.assertEqual(summary[1]["cer_control"], 1)
        self.assertAlmostEqual(summary[1]["tone_error_rate"], 1/8)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            path = out / "tiny_all_methods_per_sample.jsonl"
            path.write_text("".join(json.dumps(r.to_dict()) + "\n" for r in rows), encoding="utf8")
            csv_path = write_summary_csv(summary, out / "tiny_all_methods_summary.csv")
            args = ["--per-sample", str(path), "--out-dir", folder]
            stats.main(args + ["--repeats", "50"])
            with (out / "tiny_paired_tests.csv").open(encoding="utf8") as f:
                test, = csv.DictReader(f)
            self.assertEqual(test["delta_override_rate"], "0.5")
            self.assertTrue((out / "tiny_bootstrap.csv").is_file())
            self.assertTrue((out / "tiny_rq2_bootstrap.csv").is_file())
            plots.main(args + ["--summary-csv", str(csv_path)])
            for name in ("anomaly_outcomes", "override_breakdown", "method_comparison"):
                self.assertTrue((out / f"tiny_{name}.png").read_bytes().startswith(b"\x89PNG"))
