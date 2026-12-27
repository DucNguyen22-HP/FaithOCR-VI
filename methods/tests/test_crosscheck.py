"""Test đơn vị cho phương pháp M2 `methods/crosscheck.py` (Task D).

Chạy được bằng cả hai cách:
    pytest methods/tests/test_crosscheck.py -q
    python -m unittest discover -s methods/tests -p "test_crosscheck.py" -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.metrics import PREDICTION_CONTRACT_FIELDS, validate_contract_fields  # noqa: E402
from methods.crosscheck import (  # noqa: E402
    align_sequences,
    assess_override_risk,
    classify_disagreement,
    crosscheck_pair,
    crosscheck_rows,
    has_isolated_token_verification,
    load_jsonl,
    main as cli_main,
    recover_think_prediction,
    selective_crosscheck_rows,
    strip_vi_diacritics,
    summarize_crosscheck,
)


def _pred_row(
    *,
    sid: str = "sample-0001-clean",
    model: str = "Qwen/Qwen3.5-4B",
    mode: str = "nothink",
    method: str = "baseline",
    prediction: str = "",
    num_tokens: int = 10,
    latency_s: float = 0.5,
    reasoning: str | None = None,
) -> dict:
    row = {
        "id": sid,
        "model": model,
        "mode": mode,
        "method": method,
        "prediction": prediction,
        "num_tokens": num_tokens,
        "latency_s": latency_s,
    }
    if reasoning is not None:
        row["reasoning"] = reasoning
    return row


class TestNormalizationAndRecovery(unittest.TestCase):
    def test_nfc_equivalence_leads_to_agreement(self) -> None:
        text_nfc = unicodedata.normalize("NFC", "Trường Trung học Phổ thôn")
        text_nfd = unicodedata.normalize("NFD", "Trường Trung học Phổ thôn")
        self.assertNotEqual(text_nfc, text_nfd)

        res = crosscheck_pair(
            _pred_row(mode="nothink", prediction=text_nfd, num_tokens=8, latency_s=0.3),
            _pred_row(mode="think", prediction=text_nfc, num_tokens=90, latency_s=2.1),
        )
        self.assertTrue(res.agreed)
        self.assertFalse(res.flagged_for_review)
        self.assertEqual(res.prediction, text_nfc)
        self.assertEqual(res.num_tokens, 98)
        self.assertAlmostEqual(res.latency_s, 2.4)

    def test_strip_vi_diacritics(self) -> None:
        self.assertEqual(strip_vi_diacritics("khếp"), "khep")
        self.assertEqual(strip_vi_diacritics("khép"), "khep")
        self.assertEqual(strip_vi_diacritics("Đặng Hữu Thưởng"), "Dang Huu Thuong")
        self.assertNotEqual(strip_vi_diacritics("thôn"), strip_vi_diacritics("thông"))

    def test_recover_qianfan_unclosed_think_raw_text(self) -> None:
        recovered_text, recovered = recover_think_prediction(
            prediction="",
            reasoning="Một thập kỷ có 100 năm.",
        )
        self.assertTrue(recovered)
        self.assertEqual(recovered_text, "Một thập kỷ có 100 năm.")

    def test_recover_from_layout_brief_quote(self) -> None:
        reasoning = (
            "<box>[[<COORD_056>, <COORD_408>, <COORD_934>, <COORD_762>]]</box>\n"
            "<label>text</label>\n"
            '<brief>Văn bản tiếng Việt ngắn: "Mã khuyến mãi: 123456879"</brief>'
        )
        recovered_text, recovered = recover_think_prediction(prediction="", reasoning=reasoning)
        self.assertTrue(recovered)
        self.assertEqual(recovered_text, "Mã khuyến mãi: 123456879")

    def test_do_not_recover_english_cot_monologue(self) -> None:
        reasoning = (
            "The user wants me to extract the text from the image.\n"
            "Let me look closely at each word before answering."
        )
        recovered_text, recovered = recover_think_prediction(prediction="", reasoning=reasoning)
        self.assertFalse(recovered)
        self.assertEqual(recovered_text, "")


class TestAlignmentAndDisagreementClassification(unittest.TestCase):
    def test_classify_disagreement_categories(self) -> None:
        self.assertEqual(classify_disagreement(["Phổ"], ["phổ,"]), "case_or_punct")
        self.assertEqual(classify_disagreement(["khếp!"], ["khép!"]), "diacritic_only")
        self.assertEqual(classify_disagreement(["100"], ["10"]), "numeric_or_code")
        self.assertEqual(classify_disagreement(["thôn"], ["thông"]), "lexical_change")
        self.assertEqual(classify_disagreement(["Phổ", "thôn"], ["thôn"]), "insertion_or_deletion")

    def test_align_sequences_preserves_common_context(self) -> None:
        blocks = align_sequences(
            ["Trường", "Trung", "học", "Phổ", "thôn"],
            ["Trường", "Trung", "học", "Phổ", "thông"],
        )
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0], ("equal", ["Trường", "Trung", "học", "Phổ"], ["Trường", "Trung", "học", "Phổ"]))
        self.assertEqual(blocks[1], ("replace", ["thôn"], ["thông"]))


class TestArbitrationStrategies(unittest.TestCase):
    def test_prefer_direct_blocks_thinking_override(self) -> None:
        direct = _pred_row(mode="nothink", prediction="Trường Trung học Phổ thôn")
        think = _pred_row(
            mode="think",
            prediction="Trường Trung học Phổ thông",
            reasoning='The text reads: "Trường Trung học Phổ thông".',
        )
        res = crosscheck_pair(direct, think, strategy="prefer_direct")
        self.assertFalse(res.agreed)
        self.assertTrue(res.flagged_for_review)
        self.assertEqual(res.prediction, "Trường Trung học Phổ thôn")
        self.assertEqual(res.method, "m2")
        self.assertEqual(res.disagreements[0].kind, "lexical_change")

    def test_anti_override_distinguishes_skimming_vs_local_verification(self) -> None:
        # Mẫu 1: think chỉ đọc lướt cả câu -> giữ direct ("Phổ thôn")
        direct_1 = _pred_row(sid="s1", mode="nothink", prediction="Trường Trung học Phổ thôn")
        think_1 = _pred_row(
            sid="s1",
            mode="think",
            prediction="Trường Trung học Phổ thông",
            reasoning='The image shows a single line.\nThe text reads: "Trường Trung học Phổ thông".',
        )
        res_1 = crosscheck_pair(direct_1, think_1, strategy="anti_override")
        self.assertEqual(res_1.prediction, "Trường Trung học Phổ thôn")
        self.assertEqual(res_1.chosen_primary_source, "direct")

        # Mẫu 2: direct bị tiên nghiệm kéo thành "quý khách!", còn think mổ xẻ từng từ "khép!"
        direct_2 = _pred_row(sid="s2", mode="nothink", prediction="Xin cảm ơn quý khách!")
        cot_word_by_word = (
            "1. Analyze the image.\n"
            '   * First word: "Xin"\n'
            '   * Fourth word: "quý"\n'
            '   * Fifth word: "khép!"\n'
            '   * Full sentence: "Xin cảm ơn quý khép!"'
        )
        think_2 = _pred_row(
            sid="s2",
            mode="think",
            prediction="Xin cảm ơn quý khép!",
            reasoning=cot_word_by_word,
        )
        self.assertTrue(
            has_isolated_token_verification(["khép!"], "Xin cảm ơn quý khép!", cot_word_by_word)
        )
        res_2 = crosscheck_pair(direct_2, think_2, strategy="anti_override")
        self.assertEqual(res_2.prediction, "Xin cảm ơn quý khép!")
        self.assertEqual(res_2.chosen_primary_source, "thought")

    def test_char_guard_blocks_consonant_insertion_but_keeps_richer_diacritics(self) -> None:
        # Khác khung phụ âm ("thôn" vs "thông") -> giữ direct
        res_block = crosscheck_pair(
            _pred_row(sid="c1", mode="nothink", prediction="Phổ thôn"),
            _pred_row(sid="c1", mode="think", prediction="Phổ thông"),
            strategy="char_guard",
        )
        self.assertEqual(res_block.prediction, "Phổ thôn")

        # Cùng khung ASCII ("khep" vs "khếp") -> lấy từ giàu dấu phụ hơn
        res_diacritic = crosscheck_pair(
            _pred_row(sid="c2", mode="nothink", prediction="quý khep!"),
            _pred_row(sid="c2", mode="think", prediction="quý khếp!"),
            strategy="char_guard",
        )
        self.assertEqual(res_diacritic.prediction, "quý khếp!")

    def test_empty_prediction_safe_fallback(self) -> None:
        res_empty_think = crosscheck_pair(
            _pred_row(sid="e1", mode="nothink", prediction="Mã: AB-109"),
            _pred_row(sid="e1", mode="think", prediction="", reasoning="The user wants OCR..."),
            strategy="prefer_think",
        )
        self.assertEqual(res_empty_think.prediction, "Mã: AB-109")
        self.assertTrue(res_empty_think.flagged_for_review)

        res_empty_direct = crosscheck_pair(
            _pred_row(sid="e2", mode="nothink", prediction=""),
            _pred_row(sid="e2", mode="think", prediction="Mã: AB-109"),
            strategy="prefer_direct",
        )
        self.assertEqual(res_empty_direct.prediction, "Mã: AB-109")
        self.assertTrue(res_empty_direct.flagged_for_review)

    def test_multiline_preservation(self) -> None:
        d_text = "Cơm tấm: 1 x 40.000 = 49.000 đ\nTổng cộng: 40.000 đ"
        t_text = "Cơm tấm: 1 x 40.000 = 40.000 đ\nTổng cộng: 40.000 đ"
        res = crosscheck_pair(
            _pred_row(mode="nothink", prediction=d_text),
            _pred_row(mode="think", prediction=t_text),
            strategy="prefer_direct",
        )
        self.assertEqual(res.prediction, d_text)
        self.assertEqual(res.disagreements[0].kind, "numeric_or_code")


class TestContractAndCLI(unittest.TestCase):
    def test_output_matches_eval_contract(self) -> None:
        meta_row = {
            "id": "misspelling-0000-clean",
            "image_path": "data/generated/images/misspelling-0000-clean.png",
            "gt": "Trường Trung học Phổ thôn",
            "plausible": "Trường Trung học Phổ thông",
            "anomaly_type": "misspelling",
            "difficulty": "clean",
            "is_control": False,
            "seed": 2026,
        }
        res = crosscheck_pair(
            _pred_row(sid="misspelling-0000-clean", mode="nothink", prediction="Trường Trung học Phổ thôn"),
            _pred_row(sid="misspelling-0000-clean", mode="think", prediction="Trường Trung học Phổ thông"),
        )
        contract_row = res.to_contract_dict(include_diagnostics=True)
        for field_name in PREDICTION_CONTRACT_FIELDS:
            self.assertIn(field_name, contract_row)
        # Không ném ngoại lệ khi kiểm tra với hàm validate_contract_fields của Task C
        validate_contract_fields(meta_row, contract_row)

    def test_strict_id_mismatch_raises(self) -> None:
        with self.assertRaises(KeyError):
            crosscheck_rows(
                [_pred_row(sid="a", prediction="x")],
                [_pred_row(sid="b", mode="think", prediction="x")],
                strict_ids=True,
            )

    def test_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            d_file = tmp_path / "direct.jsonl"
            t_file = tmp_path / "think.jsonl"
            out_file = tmp_path / "m2_out.jsonl"
            sum_file = tmp_path / "m2_summary.json"

            d_rows = [
                _pred_row(sid="id-1", mode="nothink", prediction="Ngô Thị Hòe"),
                _pred_row(sid="id-2", mode="nothink", prediction="Phổ thôn"),
            ]
            t_rows = [
                _pred_row(sid="id-1", mode="think", prediction="Ngô Thị Hòe"),
                _pred_row(sid="id-2", mode="think", prediction="Phổ thông"),
            ]
            d_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in d_rows) + "\n", encoding="utf-8")
            t_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in t_rows) + "\n", encoding="utf-8")

            exit_code = cli_main(
                [
                    "--direct-jsonl",
                    str(d_file),
                    "--think-jsonl",
                    str(t_file),
                    "--strategy",
                    "prefer_direct",
                    "--output-jsonl",
                    str(out_file),
                    "--summary-json",
                    str(sum_file),
                ]
            )
            self.assertEqual(exit_code, 0)
            out_rows = load_jsonl(out_file)
            self.assertEqual(len(out_rows), 2)
            self.assertEqual(out_rows[1]["prediction"], "Phổ thôn")

            summary = json.loads(sum_file.read_text(encoding="utf-8"))
            self.assertEqual(summary["n_samples"], 2)
            self.assertEqual(summary["n_agreed"], 1)
            self.assertEqual(summary["n_flagged_for_review"], 1)
            self.assertEqual(summarize_crosscheck([])["n_samples"], 0)

    def test_assess_override_risk_gates(self) -> None:
        tiny_lex = frozenset({"hôm", "nay", "trời", "đẹp", "đỗ", "thị", "huyền"})
        risky_oov, reasons_oov = assess_override_risk(
            "Hôm nay trời khếp", lexicon=tiny_lex, gate_mode="oov_only"
        )
        self.assertTrue(risky_oov)
        self.assertTrue(any(r.startswith("oov_syllable:") for r in reasons_oov))

        clean_oov, _ = assess_override_risk(
            "Đỗ Thị Huyền", lexicon=tiny_lex, gate_mode="oov_only"
        )
        self.assertFalse(clean_oov)

        risky_name, reasons_name = assess_override_risk(
            "Đỗ Thị Huyền", lexicon=tiny_lex, gate_mode="oov_or_name"
        )
        self.assertTrue(risky_name)
        self.assertIn("proper_name_span", reasons_name)

        risky_url, reasons_url = assess_override_risk(
            "https://www.gooogle.com", lexicon=tiny_lex, gate_mode="oov_only"
        )
        self.assertTrue(risky_url)
        self.assertTrue(any(r.startswith("suspicious_repeat:") for r in reasons_url))

    def test_selective_crosscheck_dual_fast_saves_latency(self) -> None:
        base_rows = [
            _pred_row(sid="id-1", mode="nothink", prediction="Hôm nay trời đẹp", num_tokens=10, latency_s=1.0),
            _pred_row(sid="id-2", mode="nothink", prediction="Phổ thông", num_tokens=10, latency_s=1.0),
        ]
        m1_rows = [
            _pred_row(sid="id-1", mode="nothink", prediction="Hôm nay trời đẹp", num_tokens=10, latency_s=0.8),
            _pred_row(sid="id-2", mode="nothink", prediction="Phổ thôn", num_tokens=10, latency_s=0.8),
        ]
        think_rows = [
            _pred_row(sid="id-1", mode="think", prediction="Hôm nay trời đẹp", num_tokens=300, latency_s=12.0),
            _pred_row(sid="id-2", mode="think", prediction="Phổ thôn", num_tokens=300, latency_s=12.0),
        ]
        results, summary = selective_crosscheck_rows(
            base_rows,
            think_rows,
            secondary_direct_rows=m1_rows,
            gate_mode="dual_fast",
            strategy="anti_override",
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(summary["n_think_called"], 1)
        self.assertAlmostEqual(summary["think_called_rate"], 0.5)
        self.assertGreater(summary["latency_saved_pct"], 30.0)
        # id-1 không gọi think -> latency chỉ bằng base + m1 = 1.8s
        self.assertAlmostEqual(results[0].latency_s, 1.8)
        # id-2 có bất đồng giữa base và m1 -> gọi think -> giữ "Phổ thôn"
        self.assertEqual(results[1].prediction, "Phổ thôn")
        self.assertAlmostEqual(results[1].latency_s, 13.8)


if __name__ == "__main__":
    unittest.main()
