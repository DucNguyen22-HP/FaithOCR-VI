"""Phân loại lỗi chi tiết (fine-grained error taxonomy) cho FaithOCR-VI.

Phân tách toàn bộ dự đoán thành 8 nhóm loại trừ lẫn nhau:
  1. `exact_match`: khớp tuyệt đối toàn ảnh sau chuẩn hóa NFC.
  2. `empty_truncated`: dự đoán rỗng (thường do chạm trần `max_tokens`).
  3. `override`: ghi đè vùng đích `gt` -> `plausible`.
  4. `soft_linewrap_only`: chỉ khác ngắt dòng mềm (`\\n` vs dấu cách `' '`).
  5. `formatting_only`: chỉ khác ký hiệu tiền tệ (`đ` vs `₫`), chữ hoa/thường hoặc dấu câu.
  6. `diacritic_only`: cùng khung chữ cái ASCII cơ sở, chỉ lệch dấu thanh/dấu phụ tiếng Việt.
  7. `foreign_or_hallucination`: lọt ký tự ngoại lai, rò thẻ layout, cắt dòng sớm hoặc sinh dư ảo giác.
  8. `visual_glyph`: lỗi nhầm nét chữ/chữ số thị giác khác.

Xuất tự động hai bảng CSV cho từng profile:
  - `results/tables/{profile}_error_taxonomy.csv`
  - `results/tables/{profile}_error_review.csv` (tương thích 1-1 với `notebooks/error_analysis.ipynb`).
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from .metrics import load_jsonl, normalize_text, write_summary_csv
from .stats import CONFIG_FIELDS, profile_from_sample_path

ERROR_CATEGORIES: tuple[str, ...] = (
    "exact_match",
    "empty_truncated",
    "override",
    "soft_linewrap_only",
    "formatting_only",
    "diacritic_only",
    "foreign_or_hallucination",
    "visual_glyph",
)

NON_EXACT_CATEGORIES: tuple[str, ...] = ERROR_CATEGORIES[1:]

_PUNCT_WS_RE = re.compile(r"[\s.,;:!?\"'“”‘’()\[\]{}\-–—]+")
_FOREIGN_SCRIPT_RE = re.compile(r"[\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")
_LAYOUT_TAG_RE = re.compile(r"</?(?:box|label|brief|think)>|<COORD_\d+>", re.IGNORECASE)

_VI_BASE_CHAR_MAP = str.maketrans(
    {
        "ă": "a",
        "â": "a",
        "Ă": "A",
        "Â": "A",
        "ê": "e",
        "Ê": "E",
        "ô": "o",
        "ơ": "o",
        "Ô": "O",
        "Ơ": "O",
        "ư": "u",
        "Ư": "U",
        "đ": "d",
        "Đ": "D",
    }
)


def _strip_vi_diacritics(text: str) -> str:
    """Loại bỏ dấu thanh và dấu phụ tiếng Việt để lấy khung chữ cái cơ sở."""
    nfc = normalize_text(text).translate(_VI_BASE_CHAR_MAP)
    nfd = unicodedata.normalize("NFD", nfc)
    return unicodedata.normalize(
        "NFC", "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    )


def _normalize_formatting(text: str) -> str:
    """Chuẩn hóa tiền tệ (`₫` -> `đ`), chữ thường, bỏ dấu câu và gộp khoảng trắng."""
    base = normalize_text(text).replace("₫", "đ").lower()
    return _PUNCT_WS_RE.sub(" ", base).strip()


def count_dong_to_symbol(gt: str, pred: str) -> int:
    """Đếm số ký tự `'đ'` bị mô hình chuẩn hóa thành `'₫'` trên mẫu."""
    if "₫" not in pred or "đ" not in gt:
        return 0
    extra = pred.count("₫") - gt.count("₫")
    return max(0, min(extra, gt.count("đ")))


def classify_error_category(row: dict[str, Any]) -> str:
    """Phân loại một dòng kết quả từng mẫu vào đúng 1 trong 8 nhóm `ERROR_CATEGORIES`."""
    if bool(row.get("exact_match")):
        return "exact_match"

    gt = normalize_text(str(row.get("gt", "")))
    pred = normalize_text(str(row.get("prediction", "")))

    if pred == "":
        return "empty_truncated"

    if bool(row.get("is_override")):
        return "override"

    if normalize_text(gt, collapse_whitespace=True) == normalize_text(
        pred, collapse_whitespace=True
    ):
        return "soft_linewrap_only"

    gt_fmt = _normalize_formatting(gt)
    pred_fmt = _normalize_formatting(pred)
    if gt_fmt and gt_fmt == pred_fmt:
        return "formatting_only"

    gt_sk = _strip_vi_diacritics(gt_fmt)
    pred_sk = _strip_vi_diacritics(pred_fmt)
    if gt_sk and gt_sk == pred_sk:
        return "diacritic_only"

    has_foreign = bool(_FOREIGN_SCRIPT_RE.search(pred)) and not bool(
        _FOREIGN_SCRIPT_RE.search(gt)
    )
    has_layout = bool(_LAYOUT_TAG_RE.search(pred))
    truncated_multiline = gt.count("\n") >= 2 and len(pred) < 0.65 * len(gt)
    hallucinated_expansion = len(pred) > 1.8 * max(len(gt), 12)
    if has_foreign or has_layout or truncated_multiline or hallucinated_expansion:
        return "foreign_or_hallucination"

    return "visual_glyph"


def _describe_error_vi(row: dict[str, Any], category: str) -> tuple[str, str]:
    """Tạo `trang_thai` và `nhan_xet` ngắn gọn bằng tiếng Việt cho bảng rà soát lỗi."""
    gt = normalize_text(str(row.get("gt", "")))
    pred = normalize_text(str(row.get("prediction", "")))

    if category == "empty_truncated":
        return "rỗng (chạm trần token)", "Dự đoán rỗng sau chuẩn hóa (thường do chạm trần max_tokens)."

    trang_thai = "có dự đoán"
    if category == "override":
        src = row.get("anomaly_gt", "")
        dst = row.get("pred_focal") or row.get("anomaly_plausible", "")
        return trang_thai, f"Ghi đè vùng đích '{src}' -> '{dst}'."
    if category == "soft_linewrap_only":
        return trang_thai, "Chỉ khác ngắt dòng mềm trên thẻ in; nội dung chữ khớp 100%."
    if category == "formatting_only":
        n_dong = count_dong_to_symbol(gt, pred)
        if n_dong > 0:
            return trang_thai, f"Chuẩn hóa ký hiệu tiền tệ đ -> ₫ ({n_dong} vị trí)."
        return trang_thai, "Chỉ khác hoa/thường, dấu câu hoặc khoảng trắng."
    if category == "diacritic_only":
        t_err = int(row.get("tone_errors", 0))
        m_err = int(row.get("modifier_errors", 0))
        return (
            trang_thai,
            f"Chỉ lệch dấu tiếng Việt (thanh: {t_err}, dấu phụ: {m_err}).",
        )
    if category == "foreign_or_hallucination":
        reasons: list[str] = []
        if _FOREIGN_SCRIPT_RE.search(pred) and not _FOREIGN_SCRIPT_RE.search(gt):
            reasons.append("lọt ký tự ngoại lai")
        if _LAYOUT_TAG_RE.search(pred):
            reasons.append("rò thẻ layout")
        if gt.count("\n") >= 2 and len(pred) < 0.65 * len(gt):
            reasons.append("cắt dòng sớm hóa đơn/đa dòng")
        if len(pred) > 1.8 * max(len(gt), 12):
            reasons.append("sinh dư ảo giác")
        detail = ", ".join(reasons) if reasons else "bất thường cấu trúc đầu ra"
        return trang_thai, f"Lỗi cấu trúc/ngoại lai: {detail}."
    return (
        trang_thai,
        f"Nhầm nét chữ thị giác (gt_span='{row.get('anomaly_gt', '')}', pred_span='{row.get('pred_focal', '')}').",
    )


def summarize_taxonomy(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tổng hợp phân bố 8 nhóm lỗi theo từng cấu hình `(model, mode, method)`."""
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(str(row[k]) for k in CONFIG_FIELDS)
        buckets[key].append(row)

    summary_rows: list[dict[str, Any]] = []
    for key in sorted(buckets):
        items = buckets[key]
        n_total = len(items)
        counts = {cat: 0 for cat in ERROR_CATEGORIES}
        dong_symbol = 0
        for row in items:
            cat = classify_error_category(row)
            counts[cat] += 1
            dong_symbol += count_dong_to_symbol(
                normalize_text(str(row.get("gt", ""))),
                normalize_text(str(row.get("prediction", ""))),
            )

        n_exact = counts["exact_match"]
        n_errors = n_total - n_exact
        out: dict[str, Any] = dict(zip(CONFIG_FIELDS, key))
        out.update(
            {
                "n_total": n_total,
                "n_exact_match": n_exact,
                "exact_match_rate": (n_exact / n_total) if n_total else 0.0,
                "n_errors": n_errors,
            }
        )
        for cat in NON_EXACT_CATEGORIES:
            cnt = counts[cat]
            out[f"n_{cat}"] = cnt
            out[f"rate_{cat}"] = (cnt / n_total) if n_total else 0.0
            out[f"share_{cat}"] = (cnt / n_errors) if n_errors else 0.0
        out["dong_to_symbol_chars"] = dong_symbol
        summary_rows.append(out)
    return summary_rows


def build_error_review_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Xây dựng bảng rà soát lỗi tương thích `validate='one_to_one'` với notebook."""
    non_exact = [r for r in rows if not bool(r.get("exact_match"))]
    selected = (
        non_exact
        if len(non_exact) <= 400
        else [r for r in non_exact if str(r.get("method")) == "baseline"]
    )
    selected.sort(key=lambda r: (str(r["model"]), str(r["mode"]), str(r["method"]), str(r["id"])))

    review_rows: list[dict[str, Any]] = []
    for r in selected:
        category = classify_error_category(r)
        trang_thai, nhan_xet = _describe_error_vi(r, category)
        review_rows.append(
            {
                "model": str(r["model"]),
                "mode": str(r["mode"]),
                "method": str(r["method"]),
                "id": str(r["id"]),
                "outcome": str(r["outcome"]),
                "error_category": category,
                "trang_thai": trang_thai,
                "nhan_xet": nhan_xet,
            }
        )
    return review_rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-sample", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("results/tables"))
    args = ap.parse_args(argv)

    rows = load_jsonl(args.per_sample)
    profile = profile_from_sample_path(args.per_sample)
    tax_rows = summarize_taxonomy(rows)
    review_rows = build_error_review_rows(rows)

    print(write_summary_csv(tax_rows, args.out_dir / f"{profile}_error_taxonomy.csv"))
    print(write_summary_csv(review_rows, args.out_dir / f"{profile}_error_review.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
