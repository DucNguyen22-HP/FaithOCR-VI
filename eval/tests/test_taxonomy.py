"""Kiểm thử phân loại lỗi chi tiết (eval.taxonomy) và tương thích notebook."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from eval import taxonomy


def _row(
    idx: int,
    *,
    gt: str,
    pred: str,
    outcome: str = "other_error",
    is_override: bool = False,
    exact_match: bool = False,
    method: str = "baseline",
    anomaly_gt: str = "x",
    anomaly_plausible: str = "y",
    pred_focal: str = "z",
    tone_errors: int = 0,
    modifier_errors: int = 0,
) -> dict:
    return {
        "id": f"s-{idx:03d}",
        "model": "test/model",
        "mode": "nothink",
        "method": method,
        "gt": gt,
        "prediction": pred,
        "outcome": outcome,
        "is_override": is_override,
        "exact_match": exact_match,
        "anomaly_gt": anomaly_gt,
        "anomaly_plausible": anomaly_plausible,
        "pred_focal": pred_focal,
        "tone_errors": tone_errors,
        "modifier_errors": modifier_errors,
    }


class TestErrorTaxonomy(unittest.TestCase):
    def test_all_eight_categories_mutually_exclusive(self) -> None:
        cases = [
            (_row(1, gt="Xin chào", pred="Xin chào", outcome="faithful", exact_match=True), "exact_match"),
            (_row(2, gt="Xin chào", pred=""), "empty_truncated"),
            (_row(3, gt="Phổ thôn", pred="Phổ thông", outcome="override", is_override=True), "override"),
            (_row(4, gt="Mã đơn: DH-123", pred="Mã đơn:\nDH-123"), "soft_linewrap_only"),
            (_row(5, gt="Cơm: 40.000 đ", pred="Cơm: 40.000 ₫"), "formatting_only"),
            (_row(6, gt="Tàu bỏ khếp", pred="Tàu bỏ khép", modifier_errors=1), "diacritic_only"),
            (_row(7, gt="Bỏ sóp", pred="Bỏ sоп"), "foreign_or_hallucination"),
            (_row(8, gt="Dòng 1\nDòng 2\nDòng 3\nTổng 100", pred="Dòng 1"), "foreign_or_hallucination"),
            (_row(9, gt="Nhà cửa", pred="Nà cưa"), "visual_glyph"),
        ]
        for r, expected in cases:
            self.assertEqual(taxonomy.classify_error_category(r), expected, r["id"])

    def test_summarize_and_notebook_one_to_one_review_merge(self) -> None:
        rows = [
            _row(1, gt="Xin chào", pred="Xin chào", outcome="faithful", exact_match=True),
            _row(2, gt="Cơm: 40.000 đ", pred="Cơm: 40.000 ₫"),
            _row(3, gt="Phổ thôn", pred="Phổ thông", outcome="override", is_override=True),
            _row(4, gt="Tàu bỏ khếp", pred="Tàu bỏ khép", modifier_errors=1),
        ]
        summary = taxonomy.summarize_taxonomy(rows)
        self.assertEqual(len(summary), 1)
        s = summary[0]
        self.assertEqual(s["n_total"], 4)
        self.assertEqual(s["n_exact_match"], 1)
        self.assertEqual(s["n_errors"], 3)
        self.assertEqual(s["dong_to_symbol_chars"], 1)
        self.assertEqual(
            sum(s[f"n_{cat}"] for cat in taxonomy.NON_EXACT_CATEGORIES),
            s["n_errors"],
        )

        review = taxonomy.build_error_review_rows(rows)
        errors = [r for r in rows if not r["exact_match"]]
        self.assertEqual(len(review), len(errors))
        err_keys = {(r["model"], r["mode"], r["method"], r["id"], r["outcome"]) for r in errors}
        rev_keys = {(r["model"], r["mode"], r["method"], r["id"], r["outcome"]) for r in review}
        self.assertEqual(err_keys, rev_keys)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ps = tmp_dir / "demo_all_methods_per_sample.jsonl"
            ps.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
            rc = taxonomy.main(["--per-sample", str(ps), "--out-dir", tmp])
            self.assertEqual(rc, 0)
            with (tmp_dir / "demo_error_taxonomy.csv").open(encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1)
            with (tmp_dir / "demo_error_review.csv").open(encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 3)

    def test_manual_error_review_100_integrity(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        manual_csv = repo_root / "results" / "tables" / "manual_error_review_100.csv"
        self.assertTrue(manual_csv.is_file(), f"Missing {manual_csv}")

        with manual_csv.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        self.assertGreaterEqual(len(rows), 100)
        required_cols = {
            "review_no",
            "dataset",
            "id",
            "model",
            "mode",
            "method",
            "gt",
            "prediction",
            "auto_error_category",
            "loai_loi_xac_nhan",
            "ket_qua_xac_nhan",
            "nhan_xet",
            "nguoi_ra_soat",
        }
        self.assertTrue(required_cols.issubset(rows[0].keys()))

        full1000_ids = {r["id"] for r in rows if r["dataset"] == "full1000"}
        self.assertGreaterEqual(len(full1000_ids), 100)
        self.assertEqual(len({(r["dataset"], r["id"]) for r in rows}), len(rows))
        self.assertEqual(len({r["nhan_xet"].strip() for r in rows}), len(rows))

        per_sample_by_ds: dict[str, dict[tuple[str, str, str, str], dict]] = {}
        auto_notes_by_ds: dict[str, dict[tuple[str, str, str, str], str]] = {}
        for ds in {r["dataset"] for r in rows}:
            ps_path = repo_root / "results" / "tables" / f"{ds}_all_methods_per_sample.jsonl"
            recs = [
                json.loads(line)
                for line in ps_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            per_sample_by_ds[ds] = {
                (rec["id"], rec["model"], rec["mode"], rec["method"]): rec for rec in recs
            }
            auto_notes_by_ds[ds] = {
                (rev["id"], rev["model"], rev["mode"], rev["method"]): rev["nhan_xet"]
                for rev in taxonomy.build_error_review_rows(recs)
            }

        valid_verdicts = {
            "xac_nhan_dung",
            "xac_nhan_khac_biet_bo_cuc",
            "xac_nhan_chuan_hoa_ky_hieu",
            "hieu_chinh_phan_loai",
        }
        for r in rows:
            ds = r["dataset"]
            key = (r["id"], r["model"], r["mode"], r["method"])
            self.assertIn(key, per_sample_by_ds[ds], f"Missing in {ds} per_sample: {key}")
            rec = per_sample_by_ds[ds][key]
            self.assertFalse(rec["exact_match"])
            self.assertEqual(r["gt"], rec["gt"])
            self.assertEqual(r["prediction"], rec["prediction"])
            self.assertEqual(r["auto_error_category"], taxonomy.classify_error_category(rec))
            self.assertIn(r["ket_qua_xac_nhan"], valid_verdicts)
            self.assertGreaterEqual(len(r["nhan_xet"].strip()), 40)
            self.assertNotEqual(r["nhan_xet"].strip(), auto_notes_by_ds[ds][key].strip())


if __name__ == "__main__":
    unittest.main()
