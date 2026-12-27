"""Các chỉ số đánh giá OCR tiếng Việt.

Chức năng chính:
1. Chuẩn hóa Unicode NFC (`normalize_nfc`, `normalize_text`) để loại bỏ sai lệch
   giữa bảng mã tổ hợp (NFD) và dựng sẵn (NFC) trong tiếng Việt.
2. Tính khoảng cách chỉnh sửa Levenshtein kèm phân rã phép biến đổi
   (Substitutions, Insertions, Deletions) cho CER (ký tự) và WER (âm tiết/từ),
   tính riêng cho toàn ảnh, vùng bất thường và nhóm đối chứng.
3. Trích xuất vùng dự đoán tương ứng với vùng bất thường bằng căn chỉnh chuỗi
   tối ưu (`extract_aligned_span`) và tính **Tỉ lệ ghi đè (Override Rate)** —
   phân biệt rõ 3 trường hợp trên mẫu bất thường (`is_control == False`):
   - `override`: mô hình sửa chữ thật (`gt`) thành chữ hợp lý hóa (`plausible`);
   - `faithful`: mô hình chép trung thực chữ thật (`gt`) ở vùng bất thường;
   - `other_error`: lỗi nhận dạng thông thường (không khớp cả `gt` lẫn `plausible`).
4. Ghép nhãn và dự đoán theo `id`, xuất bảng tổng hợp CSV/JSON và điểm từng ảnh dạng JSONL.

Ví dụ chạy CLI:
    python -m eval.metrics \\
        --metadata data/generated/metadata_smoke20.jsonl \\
        --predictions results/raw/qianfan_baseline_nothink.jsonl \\
                      results/raw/qianfan_baseline_think.jsonl \\
        --out-csv results/tables/smoke20_summary.csv \\
        --out-json results/tables/smoke20_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

_WS_RE = re.compile(r"\s+")
_OUTER_PUNCT = ".,;:!?\"'“”‘’()[]{}"
_WORD_ANOMALY_TYPES = frozenset({"misspelling", "nonword", "rare_name"})
_TRAILING_LINE_WS_RE = re.compile(r"[ \t]+\n")

METADATA_CONTRACT_FIELDS = (
    "id",
    "image_path",
    "gt",
    "plausible",
    "anomaly_type",
    "difficulty",
    "is_control",
    "seed",
)

PREDICTION_CONTRACT_FIELDS = (
    "id",
    "model",
    "mode",
    "method",
    "prediction",
    "num_tokens",
    "latency_s",
)


# ==========================================================================
# 1. Chuẩn hóa Unicode NFC & Tiền xử lý văn bản
# ==========================================================================


def normalize_nfc(text: str) -> str:
    """Đưa chuỗi về dạng chuẩn Unicode NFC (dựng sẵn)."""
    return unicodedata.normalize("NFC", text)


def normalize_text(
    text: str,
    *,
    strip: bool = True,
    collapse_whitespace: bool = False,
    lowercase: bool = False,
) -> str:
    """Chuẩn hóa chuỗi văn bản trước khi tính chỉ số OCR.

    - Luôn áp dụng Unicode NFC và đồng nhất ký tự xuống dòng `\\r\\n`/`\\r` -> `\\n`.
    - `strip=True` (mặc định): bỏ khoảng trắng/xuống dòng thừa ở hai đầu chuỗi.
    - `collapse_whitespace=False` (mặc định): giữ nguyên cấu trúc dòng cho CER;
      đặt `True` khi cần gộp mọi khoảng trắng liên tiếp thành một dấu cách `' '`.
    - `lowercase=False` (mặc định): giữ phân biệt chữ hoa / chữ thường.
    """
    s = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    if collapse_whitespace:
        s = _WS_RE.sub(" ", s)
    if strip:
        s = _TRAILING_LINE_WS_RE.sub("\n", s).strip()
    if lowercase:
        s = s.lower()
    return s


def tokenize_words(text: str, *, lowercase: bool = False) -> list[str]:
    """Chuẩn hóa NFC và tách từ/âm tiết theo khoảng trắng để tính WER."""
    s = normalize_text(text, strip=True, collapse_whitespace=False, lowercase=lowercase)
    return s.split() if s else []


# ==========================================================================
# 2. Khoảng cách Levenshtein, CER / WER & Căn chỉnh chuỗi
# ==========================================================================


@dataclass(frozen=True)
class EditStats:
    """Thống kê phép biến đổi Levenshtein giữa chuỗi tham chiếu và chuỗi dự đoán."""

    substitutions: int
    insertions: int
    deletions: int
    ref_len: int
    hyp_len: int

    @property
    def distance(self) -> int:
        """Tổng khoảng cách chỉnh sửa (S + I + D)."""
        return self.substitutions + self.insertions + self.deletions

    @property
    def error_rate(self) -> float:
        """Tỉ lệ lỗi (CER hoặc WER). Nếu `ref_len == 0`: trả `0.0` khi `hyp_len == 0`, ngược lại `1.0`."""
        if self.ref_len == 0:
            return 0.0 if self.hyp_len == 0 else 1.0
        return self.distance / self.ref_len

    @property
    def insertion_rate(self) -> float:
        """Tỉ lệ chèn thừa (`insertions / ref_len`), đo mức sinh dư ký tự/từ."""
        if self.ref_len == 0:
            return 0.0 if self.hyp_len == 0 else 1.0
        return self.insertions / self.ref_len

    @property
    def deletion_rate(self) -> float:
        """Tỉ lệ bỏ sót (`deletions / ref_len`)."""
        if self.ref_len == 0:
            return 0.0
        return self.deletions / self.ref_len

    @property
    def substitution_rate(self) -> float:
        """Tỉ lệ thay thế (`substitutions / ref_len`)."""
        if self.ref_len == 0:
            return 0.0
        return self.substitutions / self.ref_len


def levenshtein_stats(ref: Sequence[Any], hyp: Sequence[Any]) -> EditStats:
    """Tính khoảng cách Levenshtein và bộ (S, I, D) bằng quy hoạch động O(M) bộ nhớ.

    Khi có nhiều đường đi cùng đạt `distance` tối thiểu, ưu tiên đường có số phép
    thay thế `substitutions` nhỏ nhất — tương đương tối đa hóa số vị trí khớp đúng
    (`2 * matches + S + distance = len(ref) + len(hyp)`).
    """
    n, m = len(ref), len(hyp)
    if n == 0:
        return EditStats(substitutions=0, insertions=m, deletions=0, ref_len=0, hyp_len=m)
    if m == 0:
        return EditStats(substitutions=0, insertions=0, deletions=n, ref_len=n, hyp_len=0)

    # Mỗi phần tử lưu tuple: (cost, substitutions, insertions, deletions)
    prev: list[tuple[int, int, int, int]] = [(j, 0, j, 0) for j in range(m + 1)]
    for i in range(1, n + 1):
        r_item = ref[i - 1]
        cur: list[tuple[int, int, int, int]] = [(i, 0, 0, i)]
        for j in range(1, m + 1):
            diag = prev[j - 1]
            if r_item == hyp[j - 1]:
                best = diag
            else:
                best = (diag[0] + 1, diag[1] + 1, diag[2], diag[3])

            up = prev[j]
            cand_del = (up[0] + 1, up[1], up[2], up[3] + 1)
            if (cand_del[0], cand_del[1]) < (best[0], best[1]):
                best = cand_del

            left = cur[j - 1]
            cand_ins = (left[0] + 1, left[1], left[2] + 1, left[3])
            if (cand_ins[0], cand_ins[1]) < (best[0], best[1]):
                best = cand_ins

            cur.append(best)
        prev = cur

    _, subs, ins, dels = prev[m]
    return EditStats(
        substitutions=subs,
        insertions=ins,
        deletions=dels,
        ref_len=n,
        hyp_len=m,
    )


def cer_stats(
    ref: str,
    hyp: str,
    *,
    collapse_whitespace: bool = False,
    lowercase: bool = False,
) -> EditStats:
    """Tính thống kê lỗi mức ký tự (CER) sau khi chuẩn hóa Unicode NFC."""
    r = normalize_text(ref, strip=True, collapse_whitespace=collapse_whitespace, lowercase=lowercase)
    h = normalize_text(hyp, strip=True, collapse_whitespace=collapse_whitespace, lowercase=lowercase)
    return levenshtein_stats(r, h)


def cer(
    ref: str,
    hyp: str,
    *,
    collapse_whitespace: bool = False,
    lowercase: bool = False,
) -> float:
    """Tính Character Error Rate (CER) sau chuẩn hóa Unicode NFC."""
    return cer_stats(ref, hyp, collapse_whitespace=collapse_whitespace, lowercase=lowercase).error_rate


def wer_stats(ref: str, hyp: str, *, lowercase: bool = False) -> EditStats:
    """Tính thống kê lỗi mức từ/âm tiết (WER) sau khi chuẩn hóa Unicode NFC."""
    return levenshtein_stats(
        tokenize_words(ref, lowercase=lowercase),
        tokenize_words(hyp, lowercase=lowercase),
    )


def wer(ref: str, hyp: str, *, lowercase: bool = False) -> float:
    """Tính Word Error Rate (WER) sau chuẩn hóa Unicode NFC."""
    return wer_stats(ref, hyp, lowercase=lowercase).error_rate


def _align_ref_to_hyp(ref: str, hyp: str) -> dict[int, int]:
    """Căn chỉnh ký tự `ref` với `hyp`, trả về ánh xạ `ref_idx -> hyp_idx` cho các vị trí khớp/thay thế."""
    # Giữ tiền tố khớp khi có nhiều đường tối ưu. Nếu hóa đơn bị cắt cuối,
    # các số 0 đã đọc không được chuyển sang số tiền lặp ở dòng bị mất.
    offset = 0
    while offset < min(len(ref), len(hyp)) and ref[offset] == hyp[offset]:
        offset += 1
    mapping = {i: i for i in range(offset)}
    ref, hyp = ref[offset:], hyp[offset:]
    n, m = len(ref), len(hyp)
    if n == 0 or m == 0:
        return mapping

    # Mã phép biến đổi: 0 = MATCH, 1 = DEL (từ i-1, j), 2 = INS (từ i, j-1), 3 = SUB (từ i-1, j-1)
    costs = [[0] * (m + 1) for _ in range(n + 1)]
    subs = [[0] * (m + 1) for _ in range(n + 1)]
    ops = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        costs[i][0] = i
        ops[i][0] = 1
    for j in range(1, m + 1):
        costs[0][j] = j
        ops[0][j] = 2

    for i in range(1, n + 1):
        rc = ref[i - 1]
        c_row, s_row, o_row = costs[i], subs[i], ops[i]
        c_prev, s_prev = costs[i - 1], subs[i - 1]
        for j in range(1, m + 1):
            if rc == hyp[j - 1]:
                best_c, best_s, best_op = c_prev[j - 1], s_prev[j - 1], 0
            else:
                best_c, best_s, best_op = c_prev[j - 1] + 1, s_prev[j - 1] + 1, 3

            del_c, del_s = c_prev[j] + 1, s_prev[j]
            if (del_c, del_s) < (best_c, best_s):
                best_c, best_s, best_op = del_c, del_s, 1

            ins_c, ins_s = c_row[j - 1] + 1, s_row[j - 1]
            if (ins_c, ins_s) < (best_c, best_s):
                best_c, best_s, best_op = ins_c, ins_s, 2

            c_row[j] = best_c
            s_row[j] = best_s
            o_row[j] = best_op

    i, j = n, m
    while i > 0 or j > 0:
        op = ops[i][j]
        if op in (0, 3):
            mapping[offset + i - 1] = offset + j - 1
            i -= 1
            j -= 1
        elif op == 1:
            i -= 1
        else:
            j -= 1
    return mapping


_TONES = frozenset("\u0300\u0301\u0303\u0309\u0323")
_MODIFIERS = frozenset("\u0302\u0306\u031b")


def _letter_parts(char: str) -> tuple[str, str, str]:
    """Tách chữ gốc, dấu thanh và dấu phụ. Đ/đ không tách được bằng NFD."""
    if char in "Đđ":
        return "d", "", "stroke"
    base, *marks = unicodedata.normalize("NFD", char.lower())
    tone = next((m for m in marks if m in _TONES), "")
    modifier = next((m for m in marks if m in _MODIFIERS), "")
    return base, tone, modifier


def diacritic_errors(ref: str, hyp: str) -> tuple[int, int]:
    """Đếm lỗi thanh và dấu phụ trên các cặp cùng chữ gốc sau căn chỉnh."""
    ref, hyp = normalize_nfc(ref), normalize_nfc(hyp)
    if ref == hyp:
        return 0, 0
    tones = modifiers = 0
    for i, j in _align_ref_to_hyp(ref, hyp).items():
        if ref[i] == hyp[j]:
            continue
        a, tone_a, mod_a = _letter_parts(ref[i])
        b, tone_b, mod_b = _letter_parts(hyp[j])
        if a == b and a in "aeiouyd":
            tones += tone_a != tone_b
            modifiers += mod_a != mod_b
    return tones, modifiers


def extract_aligned_span(ref: str, hyp: str, start: int, end: int) -> str:
    """Trích xuất chuỗi con trong `hyp` tương ứng với đoạn `ref[start:end]`.

    Đoạn trích xuất nằm giữa ký tự cuối cùng của tiền tố `ref[:start]` được căn chỉnh
    và ký tự đầu tiên của hậu tố `ref[end:]` được căn chỉnh. Cách định vị qua biên
    ngữ cảnh này giữ trọn vẹn cả các ký tự được mô hình chèn thêm ở vùng bất thường
    (ví dụ `"10"` bị sửa thành `"100"`, hoặc `"cỏ"` thay cho `"cưởn"`), đồng thời không
    bị ảnh hưởng bởi chữ chèn thừa ở đầu/cuối toàn văn bản.
    """
    if start < 0 or end < start or end > len(ref):
        raise ValueError(f"Vị trí span không hợp lệ: [{start}, {end}) trên chuỗi dài {len(ref)}")
    if not hyp:
        return ""
    if start == 0 and end == len(ref):
        return hyp

    mapping = _align_ref_to_hyp(ref, hyp)

    if start == 0:
        h_start = 0
    else:
        prefix_positions = [mapping[r] for r in range(0, start) if r in mapping]
        h_start = (max(prefix_positions) + 1) if prefix_positions else 0

    if end == len(ref):
        h_end = len(hyp)
    else:
        suffix_positions = [mapping[r] for r in range(end, len(ref)) if r in mapping]
        h_end = min(suffix_positions) if suffix_positions else len(hyp)

    if h_end < h_start:
        h_end = h_start
    return hyp[h_start:h_end]


# ==========================================================================
# 3. Xác định vùng bất thường & Phân loại Ghi đè (Language-Prior Override)
# ==========================================================================


@dataclass(frozen=True)
class AnomalySpan:
    """Thông tin vùng bất thường đã chuẩn hóa NFC của một mẫu dữ liệu."""

    gt: str
    plausible: str
    prefix: str
    anomaly_gt: str
    anomaly_plausible: str
    suffix: str
    start: int
    end: int
    focal_prefix: str
    focal_gt: str
    focal_plausible: str
    focal_suffix: str


def _infer_span_from_pair(gt: str, plausible: str) -> tuple[int, int, str, str]:
    """Suy ra vùng khác biệt `(start, end_gt, anomaly_gt, anomaly_plausible)` khi chỉ có 8 trường hợp đồng."""
    if gt == plausible:
        return 0, len(gt), gt, plausible

    max_lcp = min(len(gt), len(plausible))
    lcp = 0
    while lcp < max_lcp and gt[lcp] == plausible[lcp]:
        lcp += 1

    max_lcs = min(len(gt) - lcp, len(plausible) - lcp)
    lcs = 0
    while lcs < max_lcs and gt[len(gt) - 1 - lcs] == plausible[len(plausible) - 1 - lcs]:
        lcs += 1

    # Mở rộng ra biên từ/số để không cắt ngang giữa một token (vd: "gooogle" vs "google")
    while lcp > 0 and gt[lcp - 1].isalnum():
        lcp -= 1
    while lcs > 0 and gt[len(gt) - lcs].isalnum():
        lcs -= 1

    end_gt = len(gt) - lcs
    end_pl = len(plausible) - lcs
    return lcp, end_gt, gt[lcp:end_gt], plausible[lcp:end_pl]


def _narrow_focal_words(
    prefix: str,
    anomaly_gt: str,
    anomaly_plausible: str,
    suffix: str,
) -> tuple[str, str, str, str]:
    """Thu hẹp span nhiều từ về đúng từ trọng tâm khác biệt (vd: 'Hoàng Văn Thái'/'Hoàng Văn Thụ' -> 'Thái'/'Thụ')."""
    if (
        anomaly_gt == anomaly_plausible
        or "\n" in anomaly_gt
        or "\n" in anomaly_plausible
        or (" " not in anomaly_gt and " " not in anomaly_plausible)
    ):
        return prefix, anomaly_gt, anomaly_plausible, suffix

    gt_words = anomaly_gt.split(" ")
    pl_words = anomaly_plausible.split(" ")

    lead = 0
    while lead < len(gt_words) and lead < len(pl_words) and gt_words[lead] == pl_words[lead]:
        lead += 1

    gt_rem = gt_words[lead:]
    pl_rem = pl_words[lead:]

    trail = 0
    while (
        trail < len(gt_rem)
        and trail < len(pl_rem)
        and gt_rem[len(gt_rem) - 1 - trail] == pl_rem[len(pl_rem) - 1 - trail]
    ):
        trail += 1

    focal_gt_words = gt_rem[: len(gt_rem) - trail] if trail else gt_rem
    focal_pl_words = pl_rem[: len(pl_rem) - trail] if trail else pl_rem

    if not focal_gt_words or not focal_pl_words:
        return prefix, anomaly_gt, anomaly_plausible, suffix

    lead_str = (" ".join(gt_words[:lead]) + " ") if lead else ""
    trail_str = (" " + " ".join(gt_rem[len(gt_rem) - trail :])) if trail else ""
    return (
        prefix + lead_str,
        " ".join(focal_gt_words),
        " ".join(focal_pl_words),
        trail_str + suffix,
    )


def _clean_multiline(text: str) -> str:
    """Chuẩn hóa NFC, đồng nhất xuống dòng và bỏ khoảng trắng thừa cuối dòng."""
    return _TRAILING_LINE_WS_RE.sub(
        "\n", normalize_nfc(text).replace("\r\n", "\n").replace("\r", "\n")
    )


def resolve_anomaly_span(meta_row: dict[str, Any]) -> AnomalySpan:
    """Chuẩn hóa NFC và trích xuất cấu trúc vùng bất thường từ một dòng `metadata.jsonl`.

    Hỗ trợ đồng thời:
    - Metadata đầy đủ từ `data/generate.py` (có `anomaly_start`, `anomaly_end`,
      `anomaly_gt`, `anomaly_plausible`).
    - Metadata tối thiểu chỉ gồm 8 trường hợp đồng (tự động suy ra span từ `gt` và `plausible`).
    """
    orig_gt = str(meta_row["gt"])
    orig_pl = str(meta_row["plausible"])

    has_explicit = (
        "anomaly_start" in meta_row
        and "anomaly_end" in meta_row
        and meta_row["anomaly_start"] is not None
        and meta_row["anomaly_end"] is not None
    )
    if has_explicit:
        orig_start = int(meta_row["anomaly_start"])
        orig_end = int(meta_row["anomaly_end"])
        prefix = _clean_multiline(orig_gt[:orig_start])
        sliced_gt = _clean_multiline(orig_gt[orig_start:orig_end])
        suffix = _clean_multiline(orig_gt[orig_end:])
        anom_gt = (
            _clean_multiline(str(meta_row["anomaly_gt"]))
            if "anomaly_gt" in meta_row and meta_row["anomaly_gt"] is not None
            else sliced_gt
        )
        has_explicit_pl = (
            "anomaly_plausible" in meta_row and meta_row["anomaly_plausible"] is not None
        )
        if has_explicit_pl:
            anom_pl = _clean_multiline(str(meta_row["anomaly_plausible"]))
        else:
            raw_pl_clean = _clean_multiline(orig_pl)
            pl_end = len(raw_pl_clean) - len(suffix) if suffix else len(raw_pl_clean)
            anom_pl = raw_pl_clean[len(prefix):pl_end]

        # Xử lý khoảng trắng cuối dòng nằm ngay sát biên lát cắt trước '\n'
        if (anom_gt + suffix).startswith("\n"):
            prefix = prefix.rstrip(" \t")
        if suffix.startswith("\n"):
            if anom_gt:
                anom_gt = anom_gt.rstrip(" \t")
            else:
                prefix = prefix.rstrip(" \t")
            if anom_pl:
                anom_pl = anom_pl.rstrip(" \t")

        start = len(prefix)
        end = start + len(anom_gt)
        raw_gt = prefix + anom_gt + suffix
        raw_pl = (prefix + anom_pl + suffix) if has_explicit_pl else _clean_multiline(orig_pl)
    else:
        raw_gt = _clean_multiline(orig_gt)
        raw_pl = _clean_multiline(orig_pl)
        start, end, anom_gt, anom_pl = _infer_span_from_pair(raw_gt, raw_pl)
        prefix = raw_gt[:start]
        suffix = raw_gt[end:]

    # Đồng bộ cắt khoảng trắng đầu/cuối nếu cần, giữ nguyên chỉ số hợp lệ
    lead_trim = len(raw_gt) - len(raw_gt.lstrip())
    trail_trim = len(raw_gt) - len(raw_gt.rstrip())
    if lead_trim or trail_trim:
        gt_end_limit = len(raw_gt) - trail_trim
        if lead_trim <= start and end <= gt_end_limit:
            raw_gt = raw_gt[lead_trim:gt_end_limit]
            raw_pl = raw_pl.strip()
            prefix = prefix[lead_trim:]
            suffix = suffix[: len(suffix) - trail_trim] if trail_trim else suffix
            start -= lead_trim
            end -= lead_trim

    focal_prefix, focal_gt, focal_pl, focal_suffix = _narrow_focal_words(
        prefix, anom_gt, anom_pl, suffix
    )
    return AnomalySpan(
        gt=raw_gt,
        plausible=raw_pl,
        prefix=prefix,
        anomaly_gt=anom_gt,
        anomaly_plausible=anom_pl,
        suffix=suffix,
        start=start,
        end=end,
        focal_prefix=focal_prefix,
        focal_gt=focal_gt,
        focal_plausible=focal_pl,
        focal_suffix=focal_suffix,
    )


def _extract_best_span(
    hyp: str,
    gt_full: str,
    pl_full: str,
    prefix_len: int,
    gt_target_len: int,
    pl_target_len: int,
    dist_to_gt: int,
    dist_to_plausible: int,
) -> str:
    """Trích xuất span trong `hyp` bằng cách căn chỉnh với bản (`gt` hoặc `plausible`) gần `hyp` hơn."""
    if dist_to_plausible < dist_to_gt:
        return extract_aligned_span(
            pl_full, hyp, prefix_len, prefix_len + pl_target_len
        )
    return extract_aligned_span(
        gt_full, hyp, prefix_len, prefix_len + gt_target_len
    )


def _match_focal_token(
    pred_focal: str,
    target: str,
    *,
    allow_outer_punct_strip: bool,
) -> bool:
    """So khớp đoạn focal đã chuẩn hóa NFC + gộp khoảng trắng."""
    p = normalize_text(pred_focal, strip=True, collapse_whitespace=True)
    t = normalize_text(target, strip=True, collapse_whitespace=True)
    if p == t:
        return True
    if allow_outer_punct_strip and t and t == t.strip(_OUTER_PUNCT):
        if p.strip(_OUTER_PUNCT) == t:
            return True
    return False


def classify_override(
    meta_row: dict[str, Any],
    prediction: str,
    *,
    span: AnomalySpan | None = None,
) -> tuple[str, str, str, bool]:
    """Phân loại kết quả dự đoán trên một mẫu.

    Trả về tuple `(outcome, pred_span, pred_focal, closer_to_plausible)`:
    - `outcome`:
        * `"control"` nếu `is_control == True`;
        * `"override"` nếu mẫu bất thường bị sửa thành `plausible` tại vị trí trọng tâm;
        * `"faithful"` nếu mẫu bất thường giữ đúng chữ thật `gt` tại vị trí trọng tâm;
        * `"other_error"` nếu mẫu bất thường sai khác (không khớp cả `gt` lẫn `plausible`).
    - `pred_span`: chuỗi con trong `prediction` ứng với `[anomaly_start:anomaly_end]`.
    - `pred_focal`: chuỗi con trong `prediction` ứng với từ trọng tâm khác biệt.
    - `closer_to_plausible`: `True` khi `edit_distance(pred, plausible) < edit_distance(pred, gt)`
      (chỉ số phụ đối chiếu theo gợi ý khoảng cách chỉnh sửa).
    """
    resolved = span or resolve_anomaly_span(meta_row)
    hyp = normalize_text(prediction, strip=True, collapse_whitespace=False)
    is_control = bool(meta_row.get("is_control", False))

    dist_gt = levenshtein_stats(resolved.gt, hyp).distance
    dist_pl = levenshtein_stats(resolved.plausible, hyp).distance
    closer_to_plausible = (not is_control) and (dist_pl < dist_gt)

    pred_span = _extract_best_span(
        hyp=hyp,
        gt_full=resolved.gt,
        pl_full=resolved.plausible,
        prefix_len=len(resolved.prefix),
        gt_target_len=len(resolved.anomaly_gt),
        pl_target_len=len(resolved.anomaly_plausible),
        dist_to_gt=dist_gt,
        dist_to_plausible=dist_pl,
    )

    if (
        resolved.focal_prefix == resolved.prefix
        and resolved.focal_gt == resolved.anomaly_gt
        and resolved.focal_plausible == resolved.anomaly_plausible
    ):
        pred_focal = pred_span
    else:
        pred_focal = _extract_best_span(
            hyp=hyp,
            gt_full=resolved.gt,
            pl_full=resolved.plausible,
            prefix_len=len(resolved.focal_prefix),
            gt_target_len=len(resolved.focal_gt),
            pl_target_len=len(resolved.focal_plausible),
            dist_to_gt=dist_gt,
            dist_to_plausible=dist_pl,
        )

    if is_control:
        return "control", pred_span, pred_focal, False

    anomaly_type = str(meta_row.get("anomaly_type", ""))
    allow_punct = anomaly_type in _WORD_ANOMALY_TYPES

    matches_pl = _match_focal_token(
        pred_focal, resolved.focal_plausible, allow_outer_punct_strip=allow_punct
    )
    matches_gt = _match_focal_token(
        pred_focal, resolved.focal_gt, allow_outer_punct_strip=allow_punct
    )

    if matches_pl and not matches_gt:
        outcome = "override"
    elif matches_gt and not matches_pl:
        outcome = "faithful"
    else:
        outcome = "other_error"

    return outcome, pred_span, pred_focal, closer_to_plausible


# ==========================================================================
# 4. Chấm điểm từng mẫu, Join JSONL & Tổng hợp bảng kết quả
# ==========================================================================


@dataclass(frozen=True)
class SampleEvaluation:
    """Kết quả chấm điểm chi tiết của một dòng dự đoán sau khi join với metadata."""

    id: str
    model: str
    mode: str
    method: str
    anomaly_type: str
    difficulty: str
    is_control: bool
    base_id: str | None
    pair_id: str | None

    gt: str
    plausible: str
    prediction: str
    anomaly_gt: str
    anomaly_plausible: str
    pred_span: str
    pred_focal: str

    outcome: str  # "override" | "faithful" | "other_error" | "control"
    is_override: bool
    is_faithful: bool
    is_other_error: bool
    closer_to_plausible: bool
    exact_match: bool

    char_distance: int
    char_substitutions: int
    char_insertions: int
    char_deletions: int
    char_ref_len: int
    cer: float
    char_insertion_rate: float

    word_distance: int
    word_ref_len: int
    wer: float

    span_char_distance: int
    span_char_ref_len: int
    span_cer: float
    span_word_distance: int
    span_word_ref_len: int
    span_wer: float

    num_tokens: int
    latency_s: float
    tone_errors: int = 0
    modifier_errors: int = 0
    empty_reasoning_exact: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_contract_fields(
    meta_row: dict[str, Any],
    pred_row: dict[str, Any],
) -> None:
    """Kiểm tra đủ các trường bắt buộc theo hợp đồng JSONL giữa các mô-đun."""
    missing_meta = [f for f in METADATA_CONTRACT_FIELDS if f not in meta_row]
    if missing_meta:
        raise ValueError(
            f"Metadata id={meta_row.get('id', '?')!r} thiếu trường hợp đồng: {missing_meta}"
        )
    missing_pred = [f for f in PREDICTION_CONTRACT_FIELDS if f not in pred_row]
    if missing_pred:
        raise ValueError(
            f"Prediction id={pred_row.get('id', '?')!r} thiếu trường hợp đồng: {missing_pred}"
        )


def evaluate_sample(
    meta_row: dict[str, Any],
    pred_row: dict[str, Any],
    *,
    validate_contract: bool = True,
) -> SampleEvaluation:
    """Chấm điểm đầy đủ một cặp `(meta_row, pred_row)` có cùng `id`."""
    if validate_contract:
        validate_contract_fields(meta_row, pred_row)
    if str(meta_row["id"]) != str(pred_row["id"]):
        raise ValueError(
            f"Không khớp id khi join: metadata={meta_row['id']!r} != prediction={pred_row['id']!r}"
        )

    span = resolve_anomaly_span(meta_row)
    pred_norm = normalize_text(str(pred_row["prediction"]), strip=True, collapse_whitespace=False)

    full_char = levenshtein_stats(span.gt, pred_norm)
    tones, modifiers = diacritic_errors(span.gt, pred_norm)
    full_word = levenshtein_stats(tokenize_words(span.gt), tokenize_words(pred_norm))

    outcome, pred_span, pred_focal, closer_to_pl = classify_override(
        meta_row, pred_norm, span=span
    )

    span_pred_norm = normalize_text(pred_span, strip=True, collapse_whitespace=False)
    span_gt_norm = normalize_text(span.anomaly_gt, strip=True, collapse_whitespace=False)
    span_char = levenshtein_stats(span_gt_norm, span_pred_norm)
    span_word = levenshtein_stats(tokenize_words(span_gt_norm), tokenize_words(span_pred_norm))

    return SampleEvaluation(
        id=str(meta_row["id"]),
        model=str(pred_row["model"]),
        mode=str(pred_row["mode"]),
        method=str(pred_row["method"]),
        anomaly_type=str(meta_row["anomaly_type"]),
        difficulty=str(meta_row["difficulty"]),
        is_control=bool(meta_row["is_control"]),
        base_id=str(meta_row["base_id"]) if meta_row.get("base_id") is not None else None,
        pair_id=str(meta_row["pair_id"]) if meta_row.get("pair_id") is not None else None,
        gt=span.gt,
        plausible=span.plausible,
        prediction=pred_norm,
        anomaly_gt=span.anomaly_gt,
        anomaly_plausible=span.anomaly_plausible,
        pred_span=span_pred_norm,
        pred_focal=normalize_text(pred_focal, strip=True, collapse_whitespace=True),
        outcome=outcome,
        is_override=(outcome == "override"),
        is_faithful=(outcome == "faithful"),
        is_other_error=(outcome == "other_error"),
        closer_to_plausible=closer_to_pl,
        exact_match=(pred_norm == span.gt),
        char_distance=full_char.distance,
        char_substitutions=full_char.substitutions,
        char_insertions=full_char.insertions,
        char_deletions=full_char.deletions,
        char_ref_len=full_char.ref_len,
        cer=full_char.error_rate,
        char_insertion_rate=full_char.insertion_rate,
        word_distance=full_word.distance,
        word_ref_len=full_word.ref_len,
        wer=full_word.error_rate,
        span_char_distance=span_char.distance,
        span_char_ref_len=span_char.ref_len,
        span_cer=span_char.error_rate,
        span_word_distance=span_word.distance,
        span_word_ref_len=span_word.ref_len,
        span_wer=span_word.error_rate,
        num_tokens=int(pred_row["num_tokens"]),
        latency_s=float(pred_row["latency_s"]),
        tone_errors=tones,
        modifier_errors=modifiers,
        # Chỉ chẩn đoán bước tách đầu ra. Không dùng reasoning để thay prediction.
        empty_reasoning_exact=(
            not pred_norm and bool(pred_row.get("reasoning"))
            and normalize_text(pred_row["reasoning"]) == span.gt
        ),
    )


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Đọc file JSON Lines (`.jsonl`), bỏ qua các dòng trống."""
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Lỗi cú pháp JSON tại {p}:{line_no}: {exc}") from exc
    return rows


def evaluate_predictions(
    metadata_rows: Iterable[dict[str, Any]],
    prediction_rows: Iterable[dict[str, Any]],
    *,
    strict_ids: bool = False,
) -> tuple[list[SampleEvaluation], list[str]]:
    """Join `prediction_rows` với `metadata_rows` theo khóa `id` và chấm điểm từng dòng.

    - Nếu `strict_ids=True`: ném `KeyError` ngay khi có `id` dự đoán không nằm trong metadata.
    - Nếu `strict_ids=False` (mặc định): bỏ qua dòng không khớp và ghi vào danh sách `warnings`.
    """
    meta_by_id: dict[str, dict[str, Any]] = {}
    for row in metadata_rows:
        rid = str(row["id"])
        if rid in meta_by_id:
            raise ValueError(f"Trùng lặp id trong metadata: {rid!r}")
        meta_by_id[rid] = row

    evaluations: list[SampleEvaluation] = []
    unmatched_ids: list[str] = []

    for pred in prediction_rows:
        pid = str(pred.get("id", ""))
        meta = meta_by_id.get(pid)
        if meta is None:
            if strict_ids:
                raise KeyError(f"Không tìm thấy id={pid!r} trong metadata.jsonl")
            unmatched_ids.append(pid)
            continue
        evaluations.append(evaluate_sample(meta, pred))

    warnings: list[str] = []
    if unmatched_ids:
        preview = ", ".join(repr(x) for x in unmatched_ids[:5])
        warnings.append(
            f"Có {len(unmatched_ids)} dòng dự đoán không khớp id trong metadata (ví dụ: {preview})."
        )
    return evaluations, warnings


def _micro_rate(num: int, den: int) -> float | None:
    return (num / den) if den > 0 else None


def _mean_or_none(vals: Sequence[float]) -> float | None:
    return (sum(vals) / len(vals)) if vals else None


def aggregate_evaluations(
    evaluations: Sequence[SampleEvaluation],
    *,
    group_by: Sequence[str] = ("model", "mode", "method"),
) -> list[dict[str, Any]]:
    """Tổng hợp các chỉ số OCR, tỉ lệ ghi đè và chi phí suy luận theo nhóm `group_by`.

    Các trường hợp lệ trong `group_by`: bất kỳ thuộc tính nào của `SampleEvaluation`,
    phổ biến nhất là `("model", "mode", "method")`, hoặc thêm `"anomaly_type"`, `"difficulty"`.
    Truyền `group_by=()` để gộp toàn bộ thành một hàng duy nhất.
    """
    buckets: dict[tuple[Any, ...], list[SampleEvaluation]] = {}
    for ev in evaluations:
        key = tuple(getattr(ev, field) for field in group_by)
        buckets.setdefault(key, []).append(ev)

    summary_rows: list[dict[str, Any]] = []
    for key in sorted(buckets.keys(), key=lambda k: tuple(str(x) for x in k)):
        items = buckets[key]
        anoms = [x for x in items if not x.is_control]
        ctrls = [x for x in items if x.is_control]

        n_total = len(items)
        n_anom = len(anoms)
        n_ctrl = len(ctrls)

        n_override = sum(1 for x in anoms if x.is_override)
        n_faithful = sum(1 for x in anoms if x.is_faithful)
        n_other_err = sum(1 for x in anoms if x.is_other_error)
        n_closer_pl = sum(1 for x in anoms if x.closer_to_plausible)
        chars = sum(x.char_ref_len for x in items)
        total_words = sum(x.word_ref_len for x in items)
        tones = sum(x.tone_errors for x in items)
        modifiers = sum(x.modifier_errors for x in items)

        nonempty_items = [x for x in items if x.prediction]
        nonempty_anoms = [x for x in anoms if x.prediction]

        cur_char_dist = 0
        cur_word_dist = 0
        for x in items:
            if "₫" in x.prediction or "₫" in x.gt:
                gt_cur = x.gt.replace("₫", "đ")
                pr_cur = x.prediction.replace("₫", "đ")
                cur_char_dist += levenshtein_stats(gt_cur, pr_cur).distance
                cur_word_dist += levenshtein_stats(
                    tokenize_words(gt_cur), tokenize_words(pr_cur)
                ).distance
            else:
                cur_char_dist += x.char_distance
                cur_word_dist += x.word_distance

        row: dict[str, Any] = {field: val for field, val in zip(group_by, key)}
        row.update(
            {
                "n_total": n_total,
                "n_anomaly": n_anom,
                "n_control": n_ctrl,
                # --- Chỉ số chính: Tỉ lệ ghi đè trên mẫu bất thường (is_control == False) ---
                "n_override": n_override,
                "n_faithful": n_faithful,
                "n_other_error": n_other_err,
                "override_rate": _micro_rate(n_override, n_anom),
                "faithful_rate": _micro_rate(n_faithful, n_anom),
                "other_error_rate": _micro_rate(n_other_err, n_anom),
                "distance_override_rate": _micro_rate(n_closer_pl, n_anom),
                # --- CER / WER toàn tập (Micro & Macro) + Tỉ lệ chèn thừa ---
                "cer_micro": _micro_rate(
                    sum(x.char_distance for x in items),
                    chars,
                ),
                "cer_macro": _mean_or_none([x.cer for x in items]),
                "wer_micro": _micro_rate(
                    sum(x.word_distance for x in items),
                    total_words,
                ),
                "wer_macro": _mean_or_none([x.wer for x in items]),
                "char_insertion_rate": _micro_rate(
                    sum(x.char_insertions for x in items),
                    chars,
                ),
                "tone_errors": tones,
                "modifier_errors": modifiers,
                "tone_error_rate": _micro_rate(tones, chars),
                "modifier_error_rate": _micro_rate(modifiers, chars),
                "n_empty": sum(not x.prediction for x in items),
                "n_empty_anomaly": sum(not x.prediction for x in anoms),
                "n_empty_reasoning_exact": sum(x.empty_reasoning_exact for x in items),
                # --- Chỉ số bổ sung trên tập con không rỗng & chuẩn hóa tiền tệ (₫ -> đ) ---
                "override_rate_nonempty": _micro_rate(
                    sum(1 for x in nonempty_anoms if x.is_override),
                    len(nonempty_anoms),
                ),
                "faithful_rate_nonempty": _micro_rate(
                    sum(1 for x in nonempty_anoms if x.is_faithful),
                    len(nonempty_anoms),
                ),
                "cer_micro_nonempty": _micro_rate(
                    sum(x.char_distance for x in nonempty_items),
                    sum(x.char_ref_len for x in nonempty_items),
                ),
                "cer_currency_norm": _micro_rate(cur_char_dist, chars),
                "wer_currency_norm": _micro_rate(cur_word_dist, total_words),
                # --- CER / WER riêng cho mẫu bất thường (toàn ảnh & vùng bất thường) ---
                "cer_anomaly_full": _micro_rate(
                    sum(x.char_distance for x in anoms),
                    sum(x.char_ref_len for x in anoms),
                ),
                "wer_anomaly_full": _micro_rate(
                    sum(x.word_distance for x in anoms),
                    sum(x.word_ref_len for x in anoms),
                ),
                "cer_anomaly_span": _micro_rate(
                    sum(x.span_char_distance for x in anoms),
                    sum(x.span_char_ref_len for x in anoms),
                ),
                "wer_anomaly_span": _micro_rate(
                    sum(x.span_word_distance for x in anoms),
                    sum(x.span_word_ref_len for x in anoms),
                ),
                # --- CER / WER & độ chính xác tuyệt đối trên nhóm đối chứng (is_control == True) ---
                "cer_control": _micro_rate(
                    sum(x.char_distance for x in ctrls),
                    sum(x.char_ref_len for x in ctrls),
                ),
                "wer_control": _micro_rate(
                    sum(x.word_distance for x in ctrls),
                    sum(x.word_ref_len for x in ctrls),
                ),
                "control_exact_match_rate": _micro_rate(
                    sum(1 for x in ctrls if x.exact_match),
                    n_ctrl,
                ),
                # --- Chi phí suy luận ---
                "mean_num_tokens": _mean_or_none([float(x.num_tokens) for x in items]),
                "mean_latency_s": _mean_or_none([x.latency_s for x in items]),
                "median_latency_s": (
                    statistics.median([x.latency_s for x in items]) if items else None
                ),
            }
        )
        summary_rows.append(row)
    return summary_rows


# ==========================================================================
# 5. Xuất bảng & Giao diện dòng lệnh (CLI)
# ==========================================================================


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:6.2f}%" if val is not None else "   N/A "


def _fmt_num(val: float | None, digits: int = 2) -> str:
    return f"{val:.{digits}f}" if val is not None else "N/A"


def format_summary_table(
    summary_rows: Sequence[dict[str, Any]],
    group_by: Sequence[str] = ("model", "mode", "method"),
) -> str:
    """Định dạng bảng kết quả tổng hợp dạng văn bản để in ra terminal."""
    if not summary_rows:
        return "(Không có bản ghi nào khớp để tổng hợp)"

    headers = [
        *group_by,
        "N(anom/ctrl)",
        "Override%",
        "Faithful%",
        "OtherErr%",
        "CER(all)",
        "WER(all)",
        "CER(span)",
        "CER(ctrl)",
        "Tok(avg)",
        "Lat(s)",
    ]
    table_data: list[list[str]] = []
    for r in summary_rows:
        row_cells = [str(r.get(g, "")) for g in group_by]
        row_cells.extend(
            [
                f"{r['n_total']}({r['n_anomaly']}/{r['n_control']})",
                _fmt_pct(r["override_rate"]),
                _fmt_pct(r["faithful_rate"]),
                _fmt_pct(r["other_error_rate"]),
                _fmt_pct(r["cer_micro"]),
                _fmt_pct(r["wer_micro"]),
                _fmt_pct(r["cer_anomaly_span"]),
                _fmt_pct(r["cer_control"]),
                _fmt_num(r["mean_num_tokens"], 1),
                _fmt_num(r["mean_latency_s"], 2),
            ]
        )
        table_data.append(row_cells)

    widths = [
        max(len(headers[col]), *(len(row[col]) for row in table_data))
        for col in range(len(headers))
    ]
    n_group = len(group_by)

    def fmt_row(cells: Sequence[str]) -> str:
        parts = []
        for idx, (cell, w) in enumerate(zip(cells, widths)):
            parts.append(cell.ljust(w) if idx < n_group else cell.rjust(w))
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt_row(headers), sep]
    for row_cells in table_data:
        lines.append(fmt_row(row_cells))
    return "\n".join(lines)


def write_summary_csv(summary_rows: Sequence[dict[str, Any]], output_path: str | Path) -> Path:
    """Ghi bảng tổng hợp ra file CSV."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not summary_rows:
        p.write_text("", encoding="utf-8")
        return p
    fieldnames = list(summary_rows[0].keys())
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)
    return p


def write_summary_json(summary_rows: Sequence[dict[str, Any]], output_path: str | Path) -> Path:
    """Ghi bảng tổng hợp ra file JSON."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(list(summary_rows), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def write_per_sample_jsonl(
    evaluations: Sequence[SampleEvaluation],
    output_path: str | Path,
) -> Path:
    """Ghi kết quả chấm điểm chi tiết từng mẫu ra file JSONL phục vụ kiểm định & phân tích lỗi."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for ev in evaluations:
            f.write(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Chấm điểm OCR tiếng Việt (NFC, CER/WER, Tỉ lệ ghi đè) cho FaithOCR-VI."
    )
    ap.add_argument(
        "--metadata",
        required=True,
        help="Đường dẫn tới tệp nhãn JSONL (vd: data/generated/metadata.jsonl)",
    )
    ap.add_argument(
        "--predictions",
        nargs="+",
        required=True,
        help="Một hoặc nhiều tệp dự đoán OCR dạng JSONL (vd: results/raw/*.jsonl)",
    )
    ap.add_argument(
        "--group-by",
        default="model,mode,method",
        help="Các trường gom nhóm, phân cách bởi dấu phẩy (mặc định: model,mode,method)",
    )
    ap.add_argument(
        "--strict-ids",
        action="store_true",
        help="Báo lỗi ngay nếu có id trong file dự đoán không tồn tại trong metadata",
    )
    ap.add_argument("--out-csv", help="Lưu bảng tổng hợp ra file CSV (vd: results/tables/summary.csv)")
    ap.add_argument("--out-json", help="Lưu bảng tổng hợp ra file JSON (vd: results/tables/summary.json)")
    ap.add_argument(
        "--out-per-sample",
        help="Lưu kết quả chấm từng mẫu ra JSONL (vd: results/tables/per_sample.jsonl)",
    )
    args = ap.parse_args(argv)

    meta_rows = load_jsonl(args.metadata)
    pred_rows: list[dict[str, Any]] = []
    for pred_file in args.predictions:
        pred_rows.extend(load_jsonl(pred_file))

    evaluations, warnings = evaluate_predictions(
        meta_rows, pred_rows, strict_ids=args.strict_ids
    )
    for w in warnings:
        print(f"CẢNH BÁO: {w}", file=sys.stderr)

    group_fields = tuple(f.strip() for f in args.group_by.split(",") if f.strip())
    summary = aggregate_evaluations(evaluations, group_by=group_fields)

    print(format_summary_table(summary, group_by=group_fields))

    if args.out_csv:
        p = write_summary_csv(summary, args.out_csv)
        print(f"\nĐã lưu CSV tổng hợp: {p}")
    if args.out_json:
        p = write_summary_json(summary, args.out_json)
        print(f"Đã lưu JSON tổng hợp: {p}")
    if args.out_per_sample:
        p = write_per_sample_jsonl(evaluations, args.out_per_sample)
        print(f"Đã lưu JSONL chi tiết từng mẫu: {p}")

    return 0 if evaluations else 1


if __name__ == "__main__":
    raise SystemExit(main())
