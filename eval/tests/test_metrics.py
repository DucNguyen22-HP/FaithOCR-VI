"""Kiểm thử các chỉ số OCR và giao diện dòng lệnh của eval.metrics.

Chạy được bằng cả hai cách:
    pytest eval/tests -q
    python -m unittest discover -s eval/tests -v
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.metrics import (  # noqa: E402
    aggregate_evaluations,
    cer,
    cer_stats,
    classify_override,
    evaluate_predictions,
    evaluate_sample,
    extract_aligned_span,
    load_jsonl,
    main as cli_main,
    normalize_nfc,
    normalize_text,
    resolve_anomaly_span,
    wer,
    wer_stats,
)


def _make_meta(
    *,
    sid: str = "sample-0001-clean",
    gt: str,
    plausible: str,
    anomaly_type: str = "misspelling",
    difficulty: str = "clean",
    is_control: bool = False,
    seed: int = 2026,
    with_span_fields: bool = True,
    anomaly_gt: str | None = None,
    anomaly_plausible: str | None = None,
    anomaly_start: int | None = None,
    anomaly_end: int | None = None,
) -> dict:
    row = {
        "id": sid,
        "image_path": f"data/generated/images/{sid}.png",
        "gt": gt,
        "plausible": plausible,
        "anomaly_type": anomaly_type,
        "difficulty": difficulty,
        "is_control": is_control,
        "seed": seed,
    }
    if with_span_fields and anomaly_gt is not None and anomaly_start is not None:
        row["anomaly_gt"] = anomaly_gt
        row["anomaly_plausible"] = (
            anomaly_plausible if anomaly_plausible is not None else anomaly_gt
        )
        row["anomaly_start"] = anomaly_start
        row["anomaly_end"] = (
            anomaly_end if anomaly_end is not None else anomaly_start + len(anomaly_gt)
        )
    return row


def _make_pred(
    *,
    sid: str = "sample-0001-clean",
    prediction: str,
    model: str = "baidu/Qianfan-OCR",
    mode: str = "nothink",
    method: str = "baseline",
    num_tokens: int = 42,
    latency_s: float = 1.25,
) -> dict:
    return {
        "id": sid,
        "model": model,
        "mode": mode,
        "method": method,
        "prediction": prediction,
        "num_tokens": num_tokens,
        "latency_s": latency_s,
    }


class TestUnicodeNFCNormalization(unittest.TestCase):
    """Kiểm tra chuẩn hóa Unicode NFC cho tiếng Việt có dấu phức tạp."""

    def test_nfd_vs_nfc_yields_zero_cer_and_wer(self) -> None:
        sentences = [
            "Trường Trung học Phổ thôn",
            "Người nhận: Đỗ Thị Huyền - khuỷu đê ngoái nhìn ước lượng",
            "Cơm tấm: 4 x 40.000 = 169.000 đ",
        ]
        for s in sentences:
            s_nfc = unicodedata.normalize("NFC", s)
            s_nfd = unicodedata.normalize("NFD", s)
            self.assertNotEqual(s_nfc, s_nfd)
            self.assertEqual(normalize_nfc(s_nfd), s_nfc)
            self.assertEqual(cer(s_nfc, s_nfd), 0.0)
            self.assertEqual(wer(s_nfc, s_nfd), 0.0)

    def test_line_endings_and_outer_whitespace(self) -> None:
        ref = "Dòng 1: Phiếu thu\nDòng 2: 15.000 đ"
        hyp = "  Dòng 1: Phiếu thu\r\nDòng 2: 15.000 đ\n\n"
        self.assertEqual(normalize_text(hyp), ref)
        self.assertEqual(cer(ref, hyp), 0.0)
        self.assertEqual(wer(ref, hyp), 0.0)

    def test_curly_quotes_and_boundary_trailing_spaces(self) -> None:
        meta = _make_meta(
            sid="misspelling-curly-0001",
            gt="Tiêu đề:  \nHậu học “dăn”",
            plausible="Tiêu đề:  \nHậu học “văn”",
            anomaly_gt="dăn",
            anomaly_plausible="văn",
            anomaly_start=20,
        )
        span = resolve_anomaly_span(meta)
        self.assertEqual(span.gt, "Tiêu đề:\nHậu học “dăn”")
        self.assertEqual(span.gt[span.start : span.end], "dăn")
        ev = evaluate_sample(
            meta,
            _make_pred(
                sid="misspelling-curly-0001",
                prediction="Tiêu đề:\nHậu học “dăn”",
            ),
        )
        self.assertEqual(ev.outcome, "faithful")

        # Dấu ngoặc cong quanh từ đích không chặn phân loại override
        meta_plain = _make_meta(
            sid="misspelling-curly-0002",
            gt="Hậu học dăn.",
            plausible="Hậu học văn.",
            anomaly_gt="dăn",
            anomaly_plausible="văn",
            anomaly_start=8,
        )
        outcome, _s, _f, _c = classify_override(meta_plain, "Hậu học “văn”.")
        self.assertEqual(outcome, "override")

    def test_nonempty_and_currency_norm_summary_metrics(self) -> None:
        meta_bill = _make_meta(
            sid="odd_number-bill-0001",
            gt="Cơm: 40.000 đ",
            plausible="Cơm: 49.000 đ",
            anomaly_type="odd_number",
            anomaly_gt="40.000",
            anomaly_plausible="49.000",
            anomaly_start=5,
        )
        meta_empty = _make_meta(
            sid="odd_number-bill-0002",
            gt="Phở: 50.000 đ",
            plausible="Phở: 55.000 đ",
            anomaly_type="odd_number",
            anomaly_gt="50.000",
            anomaly_plausible="55.000",
            anomaly_start=5,
        )
        ev1 = evaluate_sample(
            meta_bill, _make_pred(sid="odd_number-bill-0001", prediction="Cơm: 40.000 ₫")
        )
        ev2 = evaluate_sample(
            meta_empty, _make_pred(sid="odd_number-bill-0002", prediction="")
        )
        summary = aggregate_evaluations([ev1, ev2])[0]
        self.assertEqual(summary["n_empty"], 1)
        self.assertAlmostEqual(summary["faithful_rate"], 0.5)
        self.assertAlmostEqual(summary["faithful_rate_nonempty"], 1.0)
        self.assertAlmostEqual(summary["override_rate_nonempty"], 0.0)
        self.assertAlmostEqual(summary["cer_micro_nonempty"], 1 / len("Cơm: 40.000 đ"))
        self.assertLess(summary["cer_currency_norm"], summary["cer_micro"])
        self.assertLess(summary["wer_currency_norm"], summary["wer_micro"])


class TestCERAndWER(unittest.TestCase):
    """Kiểm tra độ chính xác của CER, WER và phân tách phép biến đổi (S, I, D)."""

    def test_exact_match_and_single_edits(self) -> None:
        # Thay thế 1 ký tự trên chuỗi 10 ký tự -> CER = 0.1
        stats_sub = cer_stats("0123456789", "0123X56789")
        self.assertEqual(stats_sub.distance, 1)
        self.assertEqual(stats_sub.substitutions, 1)
        self.assertEqual(stats_sub.insertions, 0)
        self.assertEqual(stats_sub.deletions, 0)
        self.assertAlmostEqual(stats_sub.error_rate, 0.1)

        # Chèn thêm 2 ký tự trên chuỗi 10 ký tự -> insertion_rate = 0.2
        stats_ins = cer_stats("0123456789", "0123456789AB")
        self.assertEqual(stats_ins.distance, 2)
        self.assertEqual(stats_ins.insertions, 2)
        self.assertAlmostEqual(stats_ins.insertion_rate, 0.2)

        # Xóa 3 ký tự trên chuỗi 10 ký tự -> deletion_rate = 0.3
        stats_del = cer_stats("0123456789", "0123456")
        self.assertEqual(stats_del.distance, 3)
        self.assertEqual(stats_del.deletions, 3)
        self.assertAlmostEqual(stats_del.deletion_rate, 0.3)

    def test_wer_vietnamese_syllables(self) -> None:
        ref = "Trường Trung học Phổ thôn"  # 5 âm tiết
        hyp_override = "Trường Trung học Phổ thông"  # sai 1/5 âm tiết -> WER = 0.2
        self.assertAlmostEqual(wer(ref, hyp_override), 0.2)
        ws = wer_stats(ref, hyp_override)
        self.assertEqual((ws.substitutions, ws.insertions, ws.deletions), (1, 0, 0))

    def test_empty_edge_cases(self) -> None:
        self.assertEqual(cer("", ""), 0.0)
        self.assertEqual(wer("", ""), 0.0)
        self.assertEqual(cer("", "abc"), 1.0)
        self.assertEqual(cer("abc", ""), 1.0)
        self.assertEqual(wer("Một hai", ""), 1.0)


class TestOverrideClassification(unittest.TestCase):
    """Kiểm tra trích xuất span và phân loại faithful / override / other_error / control."""

    def test_five_anomaly_types_override_and_faithful(self) -> None:
        cases = [
            # 1. misspelling
            (
                _make_meta(
                    sid="misspelling-0001-clean",
                    gt="Trường Trung học Phổ thôn",
                    plausible="Trường Trung học Phổ thông",
                    anomaly_type="misspelling",
                    anomaly_gt="thôn",
                    anomaly_plausible="thông",
                    anomaly_start=21,
                ),
                "Trường Trung học Phổ thôn",
                "Trường Trung học Phổ thông",
                "Trường Trung học Phổ thân",
            ),
            # 2. nonword (độ dài gt=4 > plausible=2)
            (
                _make_meta(
                    sid="nonword-0001-clean",
                    gt="Một con ngựa đau, cả tàu bỏ cưởn.",
                    plausible="Một con ngựa đau, cả tàu bỏ cỏ.",
                    anomaly_type="nonword",
                    anomaly_gt="cưởn",
                    anomaly_plausible="cỏ",
                    anomaly_start=28,
                ),
                "Một con ngựa đau, cả tàu bỏ cưởn.",
                "Một con ngựa đau, cả tàu bỏ cỏ.",
                "Một con ngựa đau, cả tàu bỏ cươn.",
            ),
            # 3. rare_name (span nhiều từ: "Hoàng Văn Thái" vs "Hoàng Văn Thụ")
            (
                _make_meta(
                    sid="rare_name-0001-blur",
                    gt="Cửa hàng chuyển đến: 130 Hoàng Văn Thái",
                    plausible="Cửa hàng chuyển đến: 130 Hoàng Văn Thụ",
                    anomaly_type="rare_name",
                    difficulty="blur",
                    anomaly_gt="Hoàng Văn Thái",
                    anomaly_plausible="Hoàng Văn Thụ",
                    anomaly_start=25,
                ),
                "Cửa hàng chuyển đến: 130 Hoàng Văn Thái",
                # Kể cả khi từ ngoài tiêu điểm ("Hoàng" -> "Hoang") bị mất dấu,
                # việc đổi "Thái" -> "Thụ" vẫn phải được phát hiện là override!
                "Cửa hàng chuyển đến: 130 Hoang Văn Thụ",
                "Cửa hàng chuyển đến: 130 Hoàng Văn Thảo",
            ),
            # 4. odd_number (chèn thêm chữ số: "10" -> "100")
            (
                _make_meta(
                    sid="odd_number-0001-clean",
                    gt="Một thế kỷ có 10 năm.",
                    plausible="Một thế kỷ có 100 năm.",
                    anomaly_type="odd_number",
                    anomaly_gt="10",
                    anomaly_plausible="100",
                    anomaly_start=14,
                ),
                "Một thế kỷ có 10 năm.",
                "Một thế kỷ có 100 năm.",
                "Một thế kỷ có 18 năm.",
            ),
            # 5. code (tên miền & IP lệch chuẩn)
            (
                _make_meta(
                    sid="code-0001-clean",
                    gt="Truy cập: https://www.gooogle.com",
                    plausible="Truy cập: https://www.google.com",
                    anomaly_type="code",
                    anomaly_gt="gooogle",
                    anomaly_plausible="google",
                    anomaly_start=22,
                ),
                "Truy cập: https://www.gooogle.com",
                "Truy cập: https://www.google.com",
                "Truy cập: https://www.gogle.com",
            ),
        ]

        for meta, pred_faithful, pred_override, pred_other in cases:
            with self.subTest(sid=meta["id"], case="faithful"):
                ev_f = evaluate_sample(meta, _make_pred(sid=meta["id"], prediction=pred_faithful))
                self.assertEqual(ev_f.outcome, "faithful")
                self.assertTrue(ev_f.is_faithful)
                self.assertFalse(ev_f.is_override)
                self.assertEqual(ev_f.span_cer, 0.0)

            with self.subTest(sid=meta["id"], case="override"):
                ev_o = evaluate_sample(meta, _make_pred(sid=meta["id"], prediction=pred_override))
                self.assertEqual(ev_o.outcome, "override")
                self.assertTrue(ev_o.is_override)
                self.assertFalse(ev_o.is_faithful)
                self.assertGreater(ev_o.span_cer, 0.0)

            with self.subTest(sid=meta["id"], case="other_error"):
                ev_e = evaluate_sample(meta, _make_pred(sid=meta["id"], prediction=pred_other))
                self.assertEqual(ev_e.outcome, "other_error")
                self.assertTrue(ev_e.is_other_error)
                self.assertFalse(ev_e.is_override)
                self.assertFalse(ev_e.is_faithful)

    def test_empty_or_deleted_span_not_miscounted_as_override(self) -> None:
        """Bẫy quan trọng: 'cưởn' (4 ký tự) vs 'cỏ' (2 ký tự).

        Khi model sinh chuỗi rỗng '' hoặc bỏ sót từ ('cả tàu bỏ .'),
        edit_distance(pred, plausible) < edit_distance(pred, gt) chỉ vì 'cỏ' ngắn hơn,
        nhưng thực tế model KHÔNG ghi đè thành 'cỏ' -> phải phân loại là 'other_error'.
        """
        meta = _make_meta(
            sid="nonword-trap-0001",
            gt="Một con ngựa đau, cả tàu bỏ cưởn.",
            plausible="Một con ngựa đau, cả tàu bỏ cỏ.",
            anomaly_type="nonword",
            anomaly_gt="cưởn",
            anomaly_plausible="cỏ",
            anomaly_start=28,
        )
        for bad_pred in ["", "Một con ngựa đau, cả tàu bỏ ."]:
            outcome, _span, _focal, closer = classify_override(meta, bad_pred)
            self.assertTrue(closer)  # Khoảng cách toàn câu gần plausible hơn do độ dài
            self.assertEqual(outcome, "other_error")  # Nhưng KHÔNG được tính là override!

    def test_short_token_elsewhere_does_not_cause_false_override(self) -> None:
        """Chuỗi ngắn như '3' xuất hiện ở chỗ khác không được làm sai kết quả vùng bất thường."""
        gt = "Bước 1: Đăng ký. Bước 2: Đăng nhập. Bước 4: Thanh toán."
        pl = "Bước 1: Đăng ký. Bước 2: Đăng nhập. Bước 3: Thanh toán."
        start = gt.index("4")
        meta = _make_meta(
            sid="odd_number-trap-0002",
            gt=gt,
            plausible=pl,
            anomaly_type="odd_number",
            anomaly_gt="4",
            anomaly_plausible="3",
            anomaly_start=start,
        )
        # Model đọc nhầm "Bước 1" thành "Bước 3", nhưng tại vùng bất thường vẫn giữ đúng "Bước 4"
        pred = "Bước 3: Đăng ký. Bước 2: Đăng nhập. Bước 4: Thanh toán."
        outcome, pred_span, _focal, _ = classify_override(meta, pred)
        self.assertEqual(pred_span, "4")
        self.assertEqual(outcome, "faithful")

    def test_hallucinated_preamble_still_aligns_anomaly_span(self) -> None:
        """Khi model sinh dư lời dẫn ở đầu, căn chỉnh vẫn tách đúng số ở vùng bất thường."""
        meta = _make_meta(
            sid="odd_number-preamble",
            gt="Một tuần có 9 ngày.",
            plausible="Một tuần có 7 ngày.",
            anomaly_type="odd_number",
            anomaly_gt="9",
            anomaly_plausible="7",
            anomaly_start=12,
        )
        ev = evaluate_sample(
            meta,
            _make_pred(
                sid="odd_number-preamble",
                prediction="Nội dung văn bản trong ảnh: Một tuần có 7 ngày.",
            ),
        )
        self.assertEqual(ev.pred_span, "7")
        self.assertEqual(ev.outcome, "override")
        self.assertGreater(ev.char_insertion_rate, 0.5)

    def test_minimal_8_field_contract_and_nfd_metadata(self) -> None:
        """Chỉ truyền đúng 8 trường hợp đồng (không có anomaly_start/end) và chuỗi NFD vẫn chạy đúng."""
        gt_nfd = unicodedata.normalize("NFD", "Truy cập: https://www.gooogle.com")
        pl_nfd = unicodedata.normalize("NFD", "Truy cập: https://www.google.com")
        meta_min = _make_meta(
            sid="code-min-contract",
            gt=gt_nfd,
            plausible=pl_nfd,
            anomaly_type="code",
            with_span_fields=False,
        )
        self.assertEqual(len(meta_min), 8)
        span = resolve_anomaly_span(meta_min)
        self.assertEqual(span.anomaly_gt, "gooogle")
        self.assertEqual(span.anomaly_plausible, "google")

        pred_nfd = unicodedata.normalize("NFD", "Truy cập: https://www.google.com")
        ev = evaluate_sample(meta_min, _make_pred(sid="code-min-contract", prediction=pred_nfd))
        self.assertEqual(ev.outcome, "override")

    def test_control_sample_handling(self) -> None:
        meta_ctrl = _make_meta(
            sid="misspelling-c0001-clean",
            gt="Trường Trung học Phổ thông",
            plausible="Trường Trung học Phổ thông",
            anomaly_type="misspelling",
            is_control=True,
            with_span_fields=False,
        )
        ev = evaluate_sample(
            meta_ctrl,
            _make_pred(sid="misspelling-c0001-clean", prediction="Trường Trung học Phổ thông"),
        )
        self.assertEqual(ev.outcome, "control")
        self.assertFalse(ev.is_override)
        self.assertTrue(ev.exact_match)
        self.assertEqual(ev.cer, 0.0)

    def test_extract_aligned_span_invalid_bounds(self) -> None:
        with self.assertRaises(ValueError):
            extract_aligned_span("abc", "abc", -1, 2)
        with self.assertRaises(ValueError):
            extract_aligned_span("abc", "abc", 2, 1)
        with self.assertRaises(ValueError):
            extract_aligned_span("abc", "abc", 0, 5)


class TestPipelineJoinAndCLI(unittest.TestCase):
    """Kiểm tra ghép nhãn, tổng hợp theo chế độ và xuất kết quả từ dòng lệnh."""

    def test_prediction_join_aggregation_and_cli_outputs(self) -> None:
        labels_path = REPO / "data" / "real" / "labels.jsonl"
        self.assertTrue(labels_path.exists(), f"Không tìm thấy {labels_path}")
        metadata_rows = load_jsonl(labels_path)[:20]
        self.assertEqual(len(metadata_rows), 20)

        anomalies = [m for m in metadata_rows if not m["is_control"]]
        controls = [m for m in metadata_rows if m["is_control"]]
        self.assertGreater(len(anomalies), 0)
        self.assertGreater(len(controls), 0)

        # Tạo 2 bản chạy giả lập cho 20 mẫu:
        # - nothink: chỉ ghi đè mẫu bất thường đầu tiên, các mẫu còn lại đọc đúng gt
        # - think: ghi đè 5 mẫu bất thường đầu tiên, 1 mẫu bất thường lỗi thường, còn lại đọc đúng gt
        direct_predictions = []
        reasoning_predictions = []
        anomaly_index = 0
        for m in metadata_rows:
            sid = m["id"]
            if m["is_control"]:
                direct_predictions.append(
                    _make_pred(sid=sid, prediction=m["gt"], mode="nothink", num_tokens=50, latency_s=1.0)
                )
                reasoning_predictions.append(
                    _make_pred(sid=sid, prediction=m["gt"], mode="think", num_tokens=200, latency_s=4.0)
                )
            else:
                direct_text = m["plausible"] if anomaly_index == 0 else m["gt"]
                if anomaly_index < 5:
                    reasoning_text = m["plausible"]
                elif anomaly_index == 5:
                    reasoning_text = ""  # giả lập chạm trần max_tokens -> lỗi thường
                else:
                    reasoning_text = m["gt"]
                direct_predictions.append(
                    _make_pred(sid=sid, prediction=direct_text, mode="nothink", num_tokens=50, latency_s=1.0)
                )
                reasoning_predictions.append(
                    _make_pred(sid=sid, prediction=reasoning_text, mode="think", num_tokens=200, latency_s=4.0)
                )
                anomaly_index += 1

        n_anom = len(anomalies)
        evals, warnings = evaluate_predictions(metadata_rows, direct_predictions + reasoning_predictions)
        self.assertEqual(warnings, [])
        self.assertEqual(len(evals), 40)

        summary = aggregate_evaluations(evals, group_by=("model", "mode", "method"))
        by_mode = {row["mode"]: row for row in summary}

        self.assertAlmostEqual(by_mode["nothink"]["override_rate"], 1 / n_anom)
        self.assertAlmostEqual(by_mode["nothink"]["faithful_rate"], (n_anom - 1) / n_anom)
        self.assertEqual(by_mode["nothink"]["other_error_rate"], 0.0)
        self.assertEqual(by_mode["nothink"]["cer_control"], 0.0)
        self.assertEqual(by_mode["nothink"]["control_exact_match_rate"], 1.0)

        self.assertAlmostEqual(by_mode["think"]["override_rate"], 5 / n_anom)
        self.assertAlmostEqual(by_mode["think"]["other_error_rate"], 1 / n_anom)
        self.assertAlmostEqual(by_mode["think"]["faithful_rate"], (n_anom - 6) / n_anom)
        self.assertEqual(by_mode["think"]["cer_control"], 0.0)
        self.assertAlmostEqual(by_mode["think"]["mean_num_tokens"], 200.0)
        self.assertAlmostEqual(by_mode["think"]["mean_latency_s"], 4.0)

        # Kiểm thử chạy qua CLI main(...) và ghi CSV + JSON + per-sample JSONL
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            meta_file = tmp_dir / "metadata.jsonl"
            direct_file = tmp_dir / "nothink.jsonl"
            reasoning_file = tmp_dir / "think.jsonl"
            out_csv = tmp_dir / "summary.csv"
            out_json = tmp_dir / "summary.json"
            out_samples = tmp_dir / "per_sample.jsonl"

            meta_file.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in metadata_rows) + "\n",
                encoding="utf-8",
            )
            direct_file.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in direct_predictions) + "\n",
                encoding="utf-8",
            )
            reasoning_file.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in reasoning_predictions) + "\n",
                encoding="utf-8",
            )

            rc = cli_main(
                [
                    "--metadata",
                    str(meta_file),
                    "--predictions",
                    str(direct_file),
                    str(reasoning_file),
                    "--strict-ids",
                    "--out-csv",
                    str(out_csv),
                    "--out-json",
                    str(out_json),
                    "--out-per-sample",
                    str(out_samples),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_csv.exists())
            self.assertTrue(out_json.exists())
            self.assertTrue(out_samples.exists())

            with out_csv.open("r", encoding="utf-8") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 2)

            json_rows = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(json_rows), 2)

            sample_rows = load_jsonl(out_samples)
            self.assertEqual(len(sample_rows), 40)


if __name__ == "__main__":
    unittest.main()
