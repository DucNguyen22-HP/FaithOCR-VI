"""Phương pháp M2 — Kiểm tra chéo (Cross-Check) giữa `nothink` và `think` (Task D).

Ý tưởng cốt lõi:
- Chạy (hoặc đọc kết quả JSONL của) cả hai chế độ trên cùng một mẫu ảnh:
  1. `direct` (`mode="nothink"`): giải mã trực tiếp từ đặc trưng thị giác sang văn bản.
  2. `thought` (`mode="think"`): suy luận trước khi đọc (CoT tự do hoặc Layout-as-Thought).
- Chuẩn hóa Unicode NFC, khôi phục văn bản nếu luồng `<think>` quên đóng thẻ `</think>`
  (lỗi thực tế gặp ở `baidu/Qianfan-OCR` trên câu ngắn), sau đó căn chỉnh quy hoạch động
  ở mức từ/âm tiết và ký tự để phát hiện các vùng bất đồng (`DisagreementSpan`).
- Phân loại bản chất từng bất đồng (chỉ khác hoa/thường & dấu câu, chỉ khác dấu thanh/dấu phụ,
  đổi hẳn âm tiết do tiên nghiệm ngôn ngữ, lệch chữ số/mã ID, hoặc chèn/xóa từ).
- Áp dụng chiến lược trọng tài (hỗ trợ ablation cho RQ3):
  * `prefer_direct` (mặc định M2): giữ phần đồng thuận; tại vùng lệch nhau ưu tiên bản đọc
    trực tiếp (`nothink`) và bật cờ `flagged_for_review=True`.
  * `anti_override`: kết hợp bằng chứng kiểm chứng cục bộ trong `reasoning` — nếu `think`
    chỉ trích dẫn cả câu (dễ bị tiên nghiệm câu chi phối) thì ưu tiên `direct`; nếu `think`
    tách riêng và trích dẫn đúng từ đang tranh chấp (kiểm chứng thị giác cục bộ) thì ưu tiên `think`.
  * `char_guard`: căn chỉnh mức ký tự, chặn các phép chèn ký tự mở rộng âm tiết quen thuộc
    (ví dụ `"thôn" -> "thông"`) của `think` nhưng giữ sửa dấu phụ cục bộ.
  * `prefer_think`: đối chứng ablation — ưu tiên `think` (có khôi phục khi `prediction` rỗng).

Ví dụ chạy CLI trên tập `smoke20`:
    python -m methods.crosscheck \\
        --direct-jsonl results/raw/qwen35_baseline_nothink_smoke20.jsonl \\
        --think-jsonl  results/raw/qwen35_baseline_think_smoke20.jsonl \\
        --strategy prefer_direct \\
        --output-jsonl results/raw/qwen35_m2_prefer_direct_smoke20.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

StrategyName = Literal[
    "prefer_direct",
    "anti_override",
    "char_guard",
    "prefer_think",
]

VALID_STRATEGIES: tuple[StrategyName, ...] = (
    "prefer_direct",
    "anti_override",
    "char_guard",
    "prefer_think",
)

GateMode = Literal[
    "always",
    "oov_only",
    "oov_or_name",
    "dual_fast",
]

VALID_GATE_MODES: tuple[GateMode, ...] = (
    "always",
    "oov_only",
    "oov_or_name",
    "dual_fast",
)

DEFAULT_LEXICON_PATH = Path(__file__).resolve().parent.parent / "data" / "assets" / "Viet74K.txt"
_LEXICON_CACHE: dict[Path, frozenset[str]] = {}
_REPEAT_CHAR_RE = re.compile(r"(.)\1\1")

DisagreementKind = Literal[
    "case_or_punct",
    "diacritic_only",
    "numeric_or_code",
    "lexical_change",
    "insertion_or_deletion",
]

_OUTER_PUNCT = ".,;:!?\"'“”‘’()[]{}"
_LAYOUT_TAG_RE = re.compile(r"</?(?:box|label|brief|think)>|<COORD_\d+>", re.IGNORECASE)
_BRIEF_RE = re.compile(r"<brief>(.*?)</brief>", re.DOTALL | re.IGNORECASE)
_QUOTED_SPAN_RE = re.compile(r"[\"“]([^\"”\n]{1,200})[\"”]")
_DIGIT_RE = re.compile(r"\d")
_ENG_COT_PREFIX_RE = re.compile(
    r"^\s*(?:the\s+(?:user|image)|let(?:'s|\s+me)|first[,:\s]|1\.\s*\*\*|looking\s+at)",
    re.IGNORECASE,
)

# Bảng ánh xạ nguyên âm tiếng Việt mang dấu phụ về nguyên âm cơ sở ASCII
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


# ==========================================================================
# 1. Chuẩn hóa Unicode NFC, Skeleton tiếng Việt & Khôi phục `<think>` lỗi
# ==========================================================================


def normalize_nfc(text: str) -> str:
    """Chuẩn hóa chuỗi về dạng Unicode NFC dựng sẵn và đồng nhất ký tự xuống dòng."""
    return unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")


def clean_prediction(text: str) -> str:
    """Chuẩn hóa NFC và cắt khoảng trắng thừa ở hai đầu."""
    return normalize_nfc(text).strip()


def strip_vi_diacritics(text: str) -> str:
    """Bỏ toàn bộ dấu thanh và dấu phụ tiếng Việt để lấy khung chữ cái ASCII cơ sở.

    Ví dụ:
        `"khếp"` -> `"khep"`, `"khép"` -> `"khep"` (cùng khung âm tiết),
        `"thôn"` -> `"thon"`, `"thông"` -> `"thong"` (khác khung phụ âm cuối).
    """
    nfc_text = normalize_nfc(text).translate(_VI_BASE_CHAR_MAP)
    nfd_text = unicodedata.normalize("NFD", nfc_text)
    base_chars = [ch for ch in nfd_text if unicodedata.category(ch) != "Mn"]
    return unicodedata.normalize("NFC", "".join(base_chars))


def strip_outer_punct(token: str) -> str:
    """Tách dấu câu bao quanh đầu/cuối một từ."""
    return token.strip(_OUTER_PUNCT)


def recover_think_prediction(prediction: str, reasoning: str | None) -> tuple[str, bool]:
    """Khôi phục văn bản dự đoán khi chế độ `think` quên đóng thẻ `</think>`.

    Ở một số VLM OCR (điển hình `baidu/Qianfan-OCR` trên câu ngắn), mô hình sinh trực tiếp
    văn bản OCR vào luồng suy luận mà không sinh `<box>` và không đóng `</think>`, khiến
    bộ tách thẻ đặt `prediction = ""` và đẩy đáp án thật vào `reasoning`.

    Trả về `(text, recovered)`:
        - `recovered = False` nếu `prediction` ban đầu đã có nội dung (hoặc không thể khôi phục).
        - `recovered = True` nếu khôi phục thành công từ `reasoning`.
    """
    pred_clean = clean_prediction(prediction)
    if pred_clean:
        return pred_clean, False

    if not reasoning:
        return "", False

    reason_clean = clean_prediction(reasoning)
    if not reason_clean:
        return "", False

    # Trường hợp 1: Có thẻ <brief>...</brief> (Layout-as-Thought) -> trích phần trong ngoặc kép nếu có
    briefs = _BRIEF_RE.findall(reason_clean)
    if briefs:
        extracted_lines: list[str] = []
        for b in briefs:
            quotes = _QUOTED_SPAN_RE.findall(b)
            if quotes:
                extracted_lines.append(clean_prediction(quotes[-1]))
        if extracted_lines:
            return "\n".join(x for x in extracted_lines if x), True
        return "", False

    # Trường hợp 2: Không có thẻ layout (<box>, <label>, <COORD_...>) và không phải đoạn CoT tiếng Anh dài
    if not _LAYOUT_TAG_RE.search(reason_clean) and not _ENG_COT_PREFIX_RE.search(reason_clean):
        if len(reason_clean.splitlines()) <= 12:
            return reason_clean, True

    return "", False


# ==========================================================================
# 2. Căn chỉnh chuỗi mức từ / ký tự & Phân loại bất đồng
# ==========================================================================


@dataclass(frozen=True)
class DisagreementSpan:
    """Thông tin một vùng bất đồng giữa bản đọc trực tiếp (`direct`) và bản suy luận (`thought`)."""

    index: int
    direct_span: str
    thought_span: str
    chosen_span: str
    chosen_source: Literal["direct", "thought"]
    kind: DisagreementKind
    reason: str


@dataclass(frozen=True)
class CrossCheckResult:
    """Kết quả kiểm tra chéo M2 trên một mẫu ảnh."""

    id: str
    model: str
    mode: str
    method: str
    strategy: StrategyName
    prediction: str
    direct_prediction: str
    thought_prediction: str
    num_tokens: int
    latency_s: float
    agreed: bool
    flagged_for_review: bool
    recovered_thought_from_reasoning: bool
    chosen_primary_source: Literal["agreed", "direct", "thought", "mixed"]
    disagreement_count: int
    disagreements: list[DisagreementSpan] = field(default_factory=list)

    def to_contract_dict(self, *, include_diagnostics: bool = True) -> dict[str, Any]:
        """Xuất dict tuân thủ hợp đồng 7 trường JSONL của repo (`results/raw/*.jsonl`)."""
        row: dict[str, Any] = {
            "id": self.id,
            "model": self.model,
            "mode": self.mode,
            "method": self.method,
            "prediction": self.prediction,
            "num_tokens": self.num_tokens,
            "latency_s": round(self.latency_s, 6),
        }
        if include_diagnostics:
            row.update(
                {
                    "strategy": self.strategy,
                    "agreed": self.agreed,
                    "flagged_for_review": self.flagged_for_review,
                    "recovered_thought_from_reasoning": self.recovered_thought_from_reasoning,
                    "chosen_primary_source": self.chosen_primary_source,
                    "disagreement_count": self.disagreement_count,
                    "direct_prediction": self.direct_prediction,
                    "thought_prediction": self.thought_prediction,
                    "disagreements": [asdict(d) for d in self.disagreements],
                }
            )
        return row


def _tokenize_preserving_newlines(text: str) -> list[str]:
    """Tách văn bản thành danh sách từ và token xuống dòng `"\\n"`."""
    norm = clean_prediction(text)
    if not norm:
        return []
    tokens: list[str] = []
    lines = norm.split("\n")
    for idx, line in enumerate(lines):
        tokens.extend(line.split())
        if idx < len(lines) - 1:
            tokens.append("\n")
    return tokens


def _detokenize_with_newlines(tokens: Sequence[str]) -> str:
    """Ghép danh sách từ và token `"\\n"` thành chuỗi văn bản chuẩn."""
    lines: list[str] = []
    current_words: list[str] = []
    for tok in tokens:
        if tok == "\n":
            lines.append(" ".join(current_words))
            current_words = []
        else:
            current_words.append(tok)
    lines.append(" ".join(current_words))
    return "\n".join(lines).strip()


def align_sequences(
    seq_a: Sequence[str],
    seq_b: Sequence[str],
) -> list[tuple[Literal["equal", "replace", "delete", "insert"], list[str], list[str]]]:
    """Căn chỉnh hai dãy token bằng quy hoạch động Levenshtein và gom các phép biến đổi liên tiếp.

    Trả về danh sách `(op, span_a, span_b)` tương tự `SequenceMatcher.get_opcodes()`,
    nhưng tối ưu khoảng cách chỉnh sửa chuẩn không phụ thuộc heuristic cắt chuỗi.
    """
    n, m = len(seq_a), len(seq_b)
    if n == 0 and m == 0:
        return []
    if n == 0:
        return [("insert", [], list(seq_b))]
    if m == 0:
        return [("delete", list(seq_a), [])]

    # Mã bước đi: 0 = MATCH, 3 = SUB, 1 = DEL (bỏ từ A), 2 = INS (chèn từ B)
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
        a_tok = seq_a[i - 1]
        c_row, s_row, o_row = costs[i], subs[i], ops[i]
        c_prev, s_prev = costs[i - 1], subs[i - 1]
        for j in range(1, m + 1):
            if a_tok == seq_b[j - 1]:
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

    raw_steps: list[tuple[int, str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op = ops[i][j]
        if op == 0:
            raw_steps.append((0, seq_a[i - 1], seq_b[j - 1]))
            i -= 1
            j -= 1
        elif op == 3:
            raw_steps.append((3, seq_a[i - 1], seq_b[j - 1]))
            i -= 1
            j -= 1
        elif op == 1:
            raw_steps.append((1, seq_a[i - 1], None))
            i -= 1
        else:
            raw_steps.append((2, None, seq_b[j - 1]))
            j -= 1
    raw_steps.reverse()

    # Gom nhóm các bước liên tiếp thành khối đồng thuận (equal) hoặc khối bất đồng
    grouped: list[tuple[Literal["equal", "replace", "delete", "insert"], list[str], list[str]]] = []
    idx = 0
    total = len(raw_steps)
    while idx < total:
        op_code, a_item, b_item = raw_steps[idx]
        if op_code == 0:
            eq_a: list[str] = []
            eq_b: list[str] = []
            while idx < total and raw_steps[idx][0] == 0:
                _, ai, bi = raw_steps[idx]
                assert ai is not None and bi is not None
                eq_a.append(ai)
                eq_b.append(bi)
                idx += 1
            grouped.append(("equal", eq_a, eq_b))
        else:
            diff_a: list[str] = []
            diff_b: list[str] = []
            while idx < total and raw_steps[idx][0] != 0:
                _, ai, bi = raw_steps[idx]
                if ai is not None:
                    diff_a.append(ai)
                if bi is not None:
                    diff_b.append(bi)
                idx += 1
            if diff_a and diff_b:
                grouped.append(("replace", diff_a, diff_b))
            elif diff_a:
                grouped.append(("delete", diff_a, []))
            else:
                grouped.append(("insert", [], diff_b))

    return grouped


def classify_disagreement(direct_tokens: Sequence[str], thought_tokens: Sequence[str]) -> DisagreementKind:
    """Phân loại bản chất bất đồng giữa cụm từ của `direct` và `thought`."""
    d_words = [t for t in direct_tokens if t != "\n"]
    t_words = [t for t in thought_tokens if t != "\n"]

    if not d_words or not t_words or len(d_words) != len(t_words):
        # Kiểm tra trường hợp chỉ lệch xuống dòng
        if d_words == t_words:
            return "case_or_punct"
        return "insertion_or_deletion"

    d_clean = [strip_outer_punct(w) for w in d_words]
    t_clean = [strip_outer_punct(w) for w in t_words]

    if [w.lower() for w in d_clean] == [w.lower() for w in t_clean]:
        return "case_or_punct"

    if any(_DIGIT_RE.search(w) for w in d_clean + t_clean):
        return "numeric_or_code"

    d_base = [strip_vi_diacritics(w).lower() for w in d_clean]
    t_base = [strip_vi_diacritics(w).lower() for w in t_clean]
    if d_base == t_base and any(d_base):
        return "diacritic_only"

    return "lexical_change"


def has_isolated_token_verification(
    thought_span_tokens: Sequence[str],
    full_thought_prediction: str,
    reasoning: str | None,
) -> bool:
    """Kiểm tra xem `reasoning` có tách riêng và kiểm chứng cục bộ từ đang tranh chấp không.

    Nguyên lý:
    - Nếu CoT chỉ trích dẫn nguyên cả câu (`The text reads: "Trường Trung học Phổ thông"`),
      từ `"thông"` chỉ xuất hiện bên trong câu đầy đủ -> dễ là sản phẩm đọc lướt theo tiên nghiệm câu.
    - Nếu CoT mổ xẻ từng từ và trích dẫn từ tranh chấp một cách độc lập trong ngoặc kép
      (ví dụ `Fifth word: "khép!"`), chuỗi trong ngoặc kép ngắn hơn hẳn câu đầy đủ và khớp
      trực tiếp với cụm từ tranh chấp -> bằng chứng kiểm chứng thị giác cục bộ.
    """
    if not reasoning:
        return False

    reason_norm = normalize_nfc(reasoning)
    # Bỏ qua thẻ <brief> của Layout-as-Thought vì <brief> thường mô tả tóm tắt cả dòng
    if "<brief>" in reason_norm.lower():
        return False

    target_words = [strip_outer_punct(w).lower() for w in thought_span_tokens if w != "\n"]
    target_words = [w for w in target_words if w]
    if not target_words:
        return False

    full_clean = strip_outer_punct(clean_prediction(full_thought_prediction)).lower()
    full_word_count = len(full_clean.split())

    quoted_candidates = _QUOTED_SPAN_RE.findall(reason_norm)
    target_phrase = " ".join(target_words)

    for q in quoted_candidates:
        q_norm = strip_outer_punct(clean_prediction(q)).lower()
        if not q_norm:
            continue
        q_words = q_norm.split()
        # Phải là trích dẫn cục bộ (ngắn hơn rõ rệt so với cả câu, tối đa 3 từ)
        if full_word_count > 2 and len(q_words) >= full_word_count:
            continue
        if len(q_words) <= max(3, len(target_words)) and q_norm == target_phrase:
            return True

    return False


def _char_guard_merge_token(direct_tok: str, thought_tok: str) -> tuple[str, Literal["direct", "thought"]]:
    """Trọng tài mức ký tự giữa 2 từ đơn: chặn phép chèn ký tự mở rộng âm tiết từ `thought`."""
    if direct_tok == thought_tok:
        return direct_tok, "direct"

    d_core = strip_outer_punct(direct_tok)
    t_core = strip_outer_punct(thought_tok)
    d_base = strip_vi_diacritics(d_core).lower()
    t_base = strip_vi_diacritics(t_core).lower()

    # Nếu khung chữ cái cơ sở khác nhau (vd "thôn" vs "thông", "Hòe" vs "Hoa") -> chặn ghi đè, giữ direct
    if d_base != t_base:
        return direct_tok, "direct"

    # Cùng khung chữ cái cơ sở (chỉ khác dấu thanh/dấu phụ): ưu tiên từ có dấu phụ rõ hơn (nhiều dấu tổ hợp NFD hơn)
    d_marks = sum(1 for c in unicodedata.normalize("NFD", d_core) if unicodedata.category(c) == "Mn")
    t_marks = sum(1 for c in unicodedata.normalize("NFD", t_core) if unicodedata.category(c) == "Mn")
    if t_marks > d_marks:
        return thought_tok, "thought"
    return direct_tok, "direct"


# ==========================================================================
# 3. Hàm trọng tài chính cho một mẫu & cho cặp file JSONL
# ==========================================================================


def crosscheck_pair(
    direct_row: dict[str, Any],
    think_row: dict[str, Any],
    *,
    strategy: StrategyName = "prefer_direct",
    method_name: str | None = None,
    mode_label: str = "crosscheck",
) -> CrossCheckResult:
    """Thực hiện kiểm tra chéo M2 trên một cặp kết quả `(direct_row, think_row)` cùng `id`."""
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"Chiến lược M2 không hợp lệ: {strategy!r}. Chọn trong {VALID_STRATEGIES}.")

    sample_id = str(direct_row["id"])
    think_id = str(think_row["id"])
    if sample_id != think_id:
        raise ValueError(f"Không khớp id giữa direct ({sample_id!r}) và think ({think_id!r}).")

    model_name = str(direct_row.get("model") or think_row.get("model") or "unknown")
    resolved_method = method_name or (
        "m2" if strategy == "prefer_direct" else f"m2_{strategy}"
    )

    direct_pred = clean_prediction(str(direct_row.get("prediction", "")))
    raw_think_pred = str(think_row.get("prediction", ""))
    think_reasoning = think_row.get("reasoning")
    thought_pred, recovered = recover_think_prediction(
        raw_think_pred,
        str(think_reasoning) if think_reasoning is not None else None,
    )

    total_tokens = int(direct_row.get("num_tokens", 0)) + int(think_row.get("num_tokens", 0))
    total_latency = float(direct_row.get("latency_s", 0.0)) + float(think_row.get("latency_s", 0.0))

    # Trường hợp 1: Hai bản trùng khớp tuyệt đối sau chuẩn hóa NFC
    if direct_pred == thought_pred:
        return CrossCheckResult(
            id=sample_id,
            model=model_name,
            mode=mode_label,
            method=resolved_method,
            strategy=strategy,
            prediction=direct_pred,
            direct_prediction=direct_pred,
            thought_prediction=thought_pred,
            num_tokens=total_tokens,
            latency_s=total_latency,
            agreed=True,
            flagged_for_review=(direct_pred == ""),
            recovered_thought_from_reasoning=recovered,
            chosen_primary_source="agreed",
            disagreement_count=0,
            disagreements=[],
        )

    # Trường hợp 2: Một trong hai bản bị rỗng -> fallback an toàn sang bản có chữ
    if not direct_pred and thought_pred:
        span = DisagreementSpan(
            index=0,
            direct_span="",
            thought_span=thought_pred,
            chosen_span=thought_pred,
            chosen_source="thought",
            kind="insertion_or_deletion",
            reason="fallback_empty_direct",
        )
        return CrossCheckResult(
            id=sample_id,
            model=model_name,
            mode=mode_label,
            method=resolved_method,
            strategy=strategy,
            prediction=thought_pred,
            direct_prediction=direct_pred,
            thought_prediction=thought_pred,
            num_tokens=total_tokens,
            latency_s=total_latency,
            agreed=False,
            flagged_for_review=True,
            recovered_thought_from_reasoning=recovered,
            chosen_primary_source="thought",
            disagreement_count=1,
            disagreements=[span],
        )

    if direct_pred and not thought_pred:
        span = DisagreementSpan(
            index=0,
            direct_span=direct_pred,
            thought_span="",
            chosen_span=direct_pred,
            chosen_source="direct",
            kind="insertion_or_deletion",
            reason="fallback_empty_thought",
        )
        return CrossCheckResult(
            id=sample_id,
            model=model_name,
            mode=mode_label,
            method=resolved_method,
            strategy=strategy,
            prediction=direct_pred,
            direct_prediction=direct_pred,
            thought_prediction=thought_pred,
            num_tokens=total_tokens,
            latency_s=total_latency,
            agreed=False,
            flagged_for_review=True,
            recovered_thought_from_reasoning=recovered,
            chosen_primary_source="direct",
            disagreement_count=1,
            disagreements=[span],
        )

    # Trường hợp 3: Cả hai bản đều có nội dung nhưng bất đồng ở một số vị trí
    d_tokens = _tokenize_preserving_newlines(direct_pred)
    t_tokens = _tokenize_preserving_newlines(thought_pred)
    aligned_blocks = align_sequences(d_tokens, t_tokens)

    merged_tokens: list[str] = []
    disagreements: list[DisagreementSpan] = []
    sources_used: set[Literal["direct", "thought"]] = set()

    for op, d_span, t_span in aligned_blocks:
        if op == "equal":
            merged_tokens.extend(d_span)
            continue

        kind = classify_disagreement(d_span, t_span)
        chosen_tokens: list[str]
        chosen_src: Literal["direct", "thought"]
        reason: str

        if strategy == "prefer_direct":
            chosen_tokens = d_span
            chosen_src = "direct"
            reason = "prefer_direct_on_disagreement"

        elif strategy == "prefer_think":
            chosen_tokens = t_span
            chosen_src = "thought"
            reason = "prefer_think_on_disagreement"

        elif strategy == "char_guard":
            if len(d_span) == 1 and len(t_span) == 1 and d_span[0] != "\n" and t_span[0] != "\n":
                picked_tok, chosen_src = _char_guard_merge_token(d_span[0], t_span[0])
                chosen_tokens = [picked_tok]
                reason = f"char_guard_{chosen_src}"
            else:
                chosen_tokens = d_span
                chosen_src = "direct"
                reason = "char_guard_block_structural_drift"

        elif strategy == "anti_override":
            verified = has_isolated_token_verification(
                t_span,
                thought_pred,
                str(think_reasoning) if think_reasoning is not None else None,
            )
            if verified and kind in ("lexical_change", "diacritic_only"):
                chosen_tokens = t_span
                chosen_src = "thought"
                reason = "verified_isolated_token_in_reasoning"
            else:
                chosen_tokens = d_span
                chosen_src = "direct"
                reason = "guard_against_unverified_language_prior"

        else:  # pragma: no cover
            raise AssertionError(f"Unhandled strategy: {strategy}")

        merged_tokens.extend(chosen_tokens)
        sources_used.add(chosen_src)
        disagreements.append(
            DisagreementSpan(
                index=len(disagreements),
                direct_span=_detokenize_with_newlines(d_span),
                thought_span=_detokenize_with_newlines(t_span),
                chosen_span=_detokenize_with_newlines(chosen_tokens),
                chosen_source=chosen_src,
                kind=kind,
                reason=reason,
            )
        )

    final_pred = _detokenize_with_newlines(merged_tokens)
    if sources_used == {"direct"}:
        primary_src: Literal["agreed", "direct", "thought", "mixed"] = "direct"
    elif sources_used == {"thought"}:
        primary_src = "thought"
    elif len(sources_used) > 1:
        primary_src = "mixed"
    else:
        primary_src = "agreed"

    return CrossCheckResult(
        id=sample_id,
        model=model_name,
        mode=mode_label,
        method=resolved_method,
        strategy=strategy,
        prediction=final_pred,
        direct_prediction=direct_pred,
        thought_prediction=thought_pred,
        num_tokens=total_tokens,
        latency_s=total_latency,
        agreed=False,
        flagged_for_review=True,
        recovered_thought_from_reasoning=recovered,
        chosen_primary_source=primary_src,
        disagreement_count=len(disagreements),
        disagreements=disagreements,
    )


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Đọc danh sách dict từ file `.jsonl`."""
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
                raise ValueError(f"JSON không hợp lệ tại {p}:{line_no}: {exc}") from exc
    return rows


def write_crosscheck_jsonl(
    results: Sequence[CrossCheckResult],
    output_path: str | Path,
    *,
    include_diagnostics: bool = True,
) -> Path:
    """Ghi danh sách `CrossCheckResult` ra file JSONL chuẩn hợp đồng."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for res in results:
            row = res.to_contract_dict(include_diagnostics=include_diagnostics)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return p


def crosscheck_rows(
    direct_rows: Iterable[dict[str, Any]],
    think_rows: Iterable[dict[str, Any]],
    *,
    strategy: StrategyName = "prefer_direct",
    method_name: str | None = None,
    mode_label: str = "crosscheck",
    strict_ids: bool = True,
) -> list[CrossCheckResult]:
    """Ghép cặp `direct_rows` (`nothink`) và `think_rows` (`think`) theo `id` và chạy M2."""
    direct_by_id: dict[str, dict[str, Any]] = {}
    for row in direct_rows:
        rid = str(row["id"])
        if rid in direct_by_id:
            raise ValueError(f"Trùng lặp id trong direct_rows: {rid!r}")
        direct_by_id[rid] = row

    think_by_id: dict[str, dict[str, Any]] = {}
    for row in think_rows:
        rid = str(row["id"])
        if rid in think_by_id:
            raise ValueError(f"Trùng lặp id trong think_rows: {rid!r}")
        think_by_id[rid] = row

    if strict_ids:
        only_direct = sorted(set(direct_by_id) - set(think_by_id))
        only_think = sorted(set(think_by_id) - set(direct_by_id))
        if only_direct or only_think:
            raise KeyError(
                f"Tập id giữa direct và think không khớp: "
                f"chỉ có ở direct={only_direct[:5]}, chỉ có ở think={only_think[:5]}"
            )
        ordered_ids = list(direct_by_id.keys())
    else:
        ordered_ids = [rid for rid in direct_by_id if rid in think_by_id]

    return [
        crosscheck_pair(
            direct_by_id[rid],
            think_by_id[rid],
            strategy=strategy,
            method_name=method_name,
            mode_label=mode_label,
        )
        for rid in ordered_ids
    ]


def summarize_crosscheck(results: Sequence[CrossCheckResult]) -> dict[str, Any]:
    """Tổng hợp thống kê đồng thuận, tỉ lệ gắn cờ rà soát và phân bố loại bất đồng."""
    n = len(results)
    if n == 0:
        return {
            "n_samples": 0,
            "agreement_rate": 0.0,
            "review_flag_rate": 0.0,
            "recovered_from_reasoning_count": 0,
            "disagreement_kinds": {},
            "chosen_primary_sources": {},
        }

    n_agreed = sum(1 for r in results if r.agreed)
    n_flagged = sum(1 for r in results if r.flagged_for_review)
    n_recovered = sum(1 for r in results if r.recovered_thought_from_reasoning)

    kind_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    for r in results:
        source_counts[r.chosen_primary_source] = source_counts.get(r.chosen_primary_source, 0) + 1
        for d in r.disagreements:
            kind_counts[d.kind] = kind_counts.get(d.kind, 0) + 1

    return {
        "n_samples": n,
        "n_agreed": n_agreed,
        "n_flagged_for_review": n_flagged,
        "agreement_rate": n_agreed / n,
        "review_flag_rate": n_flagged / n,
        "recovered_from_reasoning_count": n_recovered,
        "disagreement_kinds": kind_counts,
        "chosen_primary_sources": source_counts,
    }


# ==========================================================================
# 3b. M2-Selective — Cổng lọc rủi ro tiết kiệm chi phí suy luận (`think`)
# ==========================================================================


def load_vi_syllable_lexicon(path: str | Path | None = None) -> frozenset[str]:
    """Nạp tập âm tiết tiếng Việt chuẩn hóa NFC từ `data/assets/Viet74K.txt` (có cache).

    Nếu không tìm thấy file từ điển, trả về tập rỗng để gọi an toàn không gây lỗi.
    """
    lex_path = Path(path) if path is not None else DEFAULT_LEXICON_PATH
    resolved = lex_path.resolve()
    if resolved in _LEXICON_CACHE:
        return _LEXICON_CACHE[resolved]

    if not resolved.is_file():
        return frozenset()

    syllables: set[str] = set()
    for line in resolved.read_text(encoding="utf-8").splitlines():
        norm_line = normalize_nfc(line.strip()).lower()
        if not norm_line:
            continue
        for tok in re.split(r"[\s\-/]+", norm_line):
            if tok and tok.isalpha():
                syllables.add(tok)

    frozen = frozenset(syllables)
    _LEXICON_CACHE[resolved] = frozen
    return frozen


def _has_proper_name_span(text: str) -> bool:
    """Phát hiện chuỗi >= 2 âm tiết liên tiếp viết hoa chữ cái đầu (dấu hiệu tên riêng)."""
    for line in normalize_nfc(text).splitlines():
        toks = [t.strip(_OUTER_PUNCT) for t in line.split()]
        run = 0
        for tok in toks:
            if tok and tok[0].isupper() and tok.isalpha() and not tok.isupper():
                run += 1
                if run >= 2:
                    return True
            else:
                run = 0
    return False


def assess_override_risk(
    text: str,
    *,
    lexicon: frozenset[str] | set[str] | None = None,
    gate_mode: Literal["oov_only", "oov_or_name"] = "oov_or_name",
) -> tuple[bool, list[str]]:
    """Đánh giá không giám sát rủi ro ghi đè trên đầu ra `nothink`.

    Không sử dụng ground truth. Chỉ kiểm tra trực tiếp chuỗi OCR `nothink`:
    - `empty_direct`: chuỗi rỗng.
    - `oov_syllable:<token>`: âm tiết thuần chữ cái không nằm trong từ điển `Viet74K`.
    - `suspicious_repeat:<token>`: mã/URL/email có >= 3 ký tự giống nhau liên tiếp (VD: `gooogle`).
    - `proper_name_span`: cụm >= 2 từ viết hoa liên tiếp (chỉ bật khi `gate_mode="oov_or_name"`).
    """
    norm = clean_prediction(text)
    if not norm:
        return True, ["empty_direct"]

    lex = lexicon if lexicon is not None else load_vi_syllable_lexicon()
    reasons: list[str] = []

    for raw in re.findall(r"[^\s]+", norm):
        clean = raw.strip(_OUTER_PUNCT)
        if not clean:
            continue
        if (
            any(ch.isdigit() for ch in clean)
            or "@" in clean
            or "://" in clean
            or "/" in clean
            or "-" in clean
        ):
            if _REPEAT_CHAR_RE.search(clean.lower()):
                reasons.append(f"suspicious_repeat:{clean}")
            continue
        if clean.isupper() and len(clean) >= 2:
            continue
        if clean.isalpha() and lex and clean.lower() not in lex:
            reasons.append(f"oov_syllable:{clean}")

    if gate_mode == "oov_or_name" and _has_proper_name_span(norm):
        reasons.append("proper_name_span")

    return bool(reasons), reasons


def selective_crosscheck_rows(
    direct_rows: Iterable[dict[str, Any]],
    think_rows: Iterable[dict[str, Any]],
    *,
    secondary_direct_rows: Iterable[dict[str, Any]] | None = None,
    gate_mode: GateMode = "dual_fast",
    strategy: StrategyName = "anti_override",
    lexicon: frozenset[str] | set[str] | None = None,
    method_name: str | None = None,
    mode_label: str = "crosscheck",
    strict_ids: bool = True,
) -> tuple[list[CrossCheckResult], dict[str, Any]]:
    """M2-Selective: chỉ gọi nhánh `think` cho các ảnh qua cổng lọc rủi ro.

    Các chế độ cổng lọc (`gate_mode`):
    - `"always"`: luôn gọi `think` trên 100% mẫu (tương đương M2 chuẩn).
    - `"oov_only"`: chỉ gọi `think` khi `direct` rỗng, có âm tiết ngoài từ điển `Viet74K`,
      hoặc mã/URL có ký tự lặp bất thường.
    - `"oov_or_name"`: mở rộng `"oov_only"` thêm cụm tên riêng viết hoa (nhóm `rare_name`).
    - `"dual_fast"`: chạy 2 lượt `nothink` nhanh (`direct_rows` như `baseline` và
      `secondary_direct_rows` như `m1_verbatim_vi`); chỉ gọi `think` làm trọng tài thứ 3
      khi hai lượt `nothink` bất đồng (dùng `secondary_direct` làm nhánh trực tiếp ưu tiên).
    """
    if gate_mode not in VALID_GATE_MODES:
        raise ValueError(f"gate_mode không hợp lệ: {gate_mode!r}. Chọn trong {VALID_GATE_MODES}.")

    d_list = list(direct_rows)
    t_list = list(think_rows)
    d_by_id = {str(r["id"]): r for r in d_list}
    t_by_id = {str(r["id"]): r for r in t_list}
    sec_by_id: dict[str, dict[str, Any]] | None = None

    if gate_mode == "dual_fast":
        if secondary_direct_rows is None:
            raise ValueError("gate_mode='dual_fast' yêu cầu truyền secondary_direct_rows.")
        sec_by_id = {str(r["id"]): r for r in secondary_direct_rows}

    if strict_ids:
        if set(d_by_id) != set(t_by_id):
            raise KeyError("Tập id giữa direct_rows và think_rows không khớp.")
        if sec_by_id is not None and set(d_by_id) != set(sec_by_id):
            raise KeyError("Tập id giữa direct_rows và secondary_direct_rows không khớp.")
        ordered_ids = [str(r["id"]) for r in d_list]
    else:
        ordered_ids = [
            str(r["id"])
            for r in d_list
            if str(r["id"]) in t_by_id and (sec_by_id is None or str(r["id"]) in sec_by_id)
        ]

    resolved_method = method_name or f"m2_selective_{gate_mode}_{strategy}"
    lex = lexicon if (lexicon is not None or gate_mode in ("always", "dual_fast")) else load_vi_syllable_lexicon()

    results: list[CrossCheckResult] = []
    n_think_called = 0
    reason_counts: dict[str, int] = {}
    full_m2_latency_sum = 0.0
    selective_latency_sum = 0.0

    for rid in ordered_ids:
        d_row = d_by_id[rid]
        t_row = t_by_id[rid]
        sec_row = sec_by_id[rid] if sec_by_id is not None else None

        full_m2_latency_sum += float(d_row.get("latency_s", 0.0)) + float(t_row.get("latency_s", 0.0))

        triggered = False
        reasons: list[str] = []
        primary_direct_row = d_row
        extra_tokens = 0
        extra_latency = 0.0

        if gate_mode == "always":
            triggered = True
            reasons = ["always"]
        elif gate_mode == "dual_fast":
            assert sec_row is not None
            bp = clean_prediction(str(d_row.get("prediction", "")))
            mp = clean_prediction(str(sec_row.get("prediction", "")))
            primary_direct_row = sec_row
            extra_tokens = int(d_row.get("num_tokens", 0))
            extra_latency = float(d_row.get("latency_s", 0.0))
            if bp != mp or not mp:
                triggered = True
                reasons = ["dual_fast_disagreement" if bp != mp else "empty_direct"]
        else:
            triggered, reasons = assess_override_risk(
                str(d_row.get("prediction", "")),
                lexicon=lex,
                gate_mode=gate_mode,
            )

        for r_tag in reasons:
            key = r_tag.split(":", 1)[0]
            reason_counts[key] = reason_counts.get(key, 0) + 1

        if triggered:
            n_think_called += 1
            res = crosscheck_pair(
                primary_direct_row,
                t_row,
                strategy=strategy,
                method_name=resolved_method,
                mode_label=mode_label,
            )
            if extra_tokens or extra_latency:
                res = replace(
                    res,
                    num_tokens=res.num_tokens + extra_tokens,
                    latency_s=res.latency_s + extra_latency,
                )
            results.append(res)
            selective_latency_sum += res.latency_s
        else:
            pred = clean_prediction(str(primary_direct_row.get("prediction", "")))
            toks = int(primary_direct_row.get("num_tokens", 0)) + extra_tokens
            lat = float(primary_direct_row.get("latency_s", 0.0)) + extra_latency
            selective_latency_sum += lat
            results.append(
                CrossCheckResult(
                    id=rid,
                    model=str(primary_direct_row.get("model") or d_row.get("model") or "unknown"),
                    mode=mode_label,
                    method=resolved_method,
                    strategy=strategy,
                    prediction=pred,
                    direct_prediction=pred,
                    thought_prediction="",
                    num_tokens=toks,
                    latency_s=lat,
                    agreed=True,
                    flagged_for_review=False,
                    recovered_thought_from_reasoning=False,
                    chosen_primary_source="direct",
                    disagreement_count=0,
                    disagreements=[],
                )
            )

    n = len(results)
    base_summary = summarize_crosscheck(results)
    base_summary.update(
        {
            "gate_mode": gate_mode,
            "strategy": strategy,
            "n_think_called": n_think_called,
            "think_called_rate": (n_think_called / n) if n else 0.0,
            "mean_latency_s": (selective_latency_sum / n) if n else 0.0,
            "full_m2_mean_latency_s": (full_m2_latency_sum / n) if n else 0.0,
            "latency_saved_pct": (
                (1.0 - selective_latency_sum / full_m2_latency_sum) * 100.0
                if full_m2_latency_sum > 0
                else 0.0
            ),
            "trigger_reasons": reason_counts,
        }
    )
    return results, base_summary


def run_crosscheck_online(
    metadata_jsonl: str | Path,
    *,
    model: str = "Qwen/Qwen3.5-4B",
    quantization: str | None = None,
    prompt_variant: str = "baseline",
    strategy: StrategyName = "prefer_direct",
    max_tokens_direct: int = 512,
    max_tokens_think: int = 1024,
    output_jsonl: str | Path | None = None,
) -> list[CrossCheckResult]:
    """Chạy trực tuyến cả hai chế độ `nothink` và `think` qua `models.runners` rồi áp dụng M2.

    Hàm import lười `models.runners` để chế độ offline JSONL không phụ thuộc `torch`/`vllm`.
    """
    from models.runners import RunnerConfig, close_runner, get_runner, run_inference

    meta_rows = load_jsonl(metadata_jsonl)
    cfg_kwargs: dict[str, Any] = {"model": model}
    if quantization is not None:
        cfg_kwargs["quantization"] = quantization

    runner = get_runner(model, config=RunnerConfig(**cfg_kwargs))
    direct_rows: list[dict[str, Any]] = []
    think_rows: list[dict[str, Any]] = []
    try:
        for meta in meta_rows:
            sample_id = str(meta["id"])
            img_path = str(meta["image_path"])

            res_direct = run_inference(
                runner,
                images=img_path,
                prompt_variant=prompt_variant,
                enable_thinking=False,
                max_tokens=max_tokens_direct,
            )
            d_item = res_direct[0] if isinstance(res_direct, list) else res_direct
            direct_rows.append(
                {
                    "id": sample_id,
                    "model": model,
                    "mode": "nothink",
                    "method": prompt_variant,
                    "prediction": getattr(d_item, "text", str(d_item)),
                    "num_tokens": int(getattr(d_item, "completion_tokens", 0)),
                    "latency_s": float(getattr(d_item, "latency_s", 0.0)),
                    "reasoning": None,
                }
            )

            res_think = run_inference(
                runner,
                images=img_path,
                prompt_variant=prompt_variant,
                enable_thinking=True,
                max_tokens=max_tokens_think,
            )
            t_item = res_think[0] if isinstance(res_think, list) else res_think
            think_rows.append(
                {
                    "id": sample_id,
                    "model": model,
                    "mode": "think",
                    "method": prompt_variant,
                    "prediction": getattr(t_item, "text", str(t_item)),
                    "num_tokens": int(getattr(t_item, "completion_tokens", 0)),
                    "latency_s": float(getattr(t_item, "latency_s", 0.0)),
                    "reasoning": getattr(t_item, "reasoning", None),
                }
            )
    finally:
        close_runner(runner)

    results = crosscheck_rows(direct_rows, think_rows, strategy=strategy)
    if output_jsonl is not None:
        write_crosscheck_jsonl(results, output_jsonl)
    return results


# ==========================================================================
# 4. Giao diện dòng lệnh (CLI)
# ==========================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Phương pháp M2 (Cross-Check): đối chiếu kết quả OCR giữa nothink và think."
    )
    ap.add_argument(
        "--direct-jsonl",
        required=True,
        help="File JSONL đầu ra ở chế độ đọc trực tiếp (nothink).",
    )
    ap.add_argument(
        "--think-jsonl",
        required=True,
        help="File JSONL đầu ra ở chế độ có suy luận (think).",
    )
    ap.add_argument(
        "--output-jsonl",
        required=True,
        help="Đường dẫn file JSONL xuất kết quả M2.",
    )
    ap.add_argument(
        "--strategy",
        choices=VALID_STRATEGIES,
        default="prefer_direct",
        help="Chiến lược trọng tài khi hai chế độ bất đồng (mặc định: prefer_direct).",
    )
    ap.add_argument(
        "--method-name",
        default=None,
        help="Ghi đè nhãn trường `method` trong JSONL đầu ra (mặc định: m2 hoặc m2_<strategy>).",
    )
    ap.add_argument(
        "--mode-label",
        default="crosscheck",
        help="Giá trị trường `mode` trong JSONL đầu ra (mặc định: crosscheck).",
    )
    ap.add_argument(
        "--allow-partial-ids",
        action="store_true",
        help="Cho phép chỉ xử lý phần giao `id` nếu hai file JSONL không cùng tập mẫu.",
    )
    ap.add_argument(
        "--minimal-contract",
        action="store_true",
        help="Chỉ ghi đúng 7 trường bắt buộc của hợp đồng JSONL, lược bỏ các trường chẩn đoán M2.",
    )
    ap.add_argument(
        "--summary-json",
        default=None,
        help="Đường dẫn tùy chọn để lưu thêm thống kê đồng thuận & bất đồng ra file JSON.",
    )
    ap.add_argument(
        "--gate-mode",
        choices=VALID_GATE_MODES,
        default="always",
        help="Cổng lọc chọn lọc M2-Selective (mặc định: always = M2 chuẩn gọi think 100%%).",
    )
    ap.add_argument(
        "--secondary-direct-jsonl",
        default=None,
        help="File JSONL nothink thứ 2 (VD: m1_verbatim_vi) bắt buộc khi --gate-mode=dual_fast.",
    )
    ap.add_argument(
        "--lexicon",
        default=None,
        help="Đường dẫn file từ điển tiếng Việt (mặc định: data/assets/Viet74K.txt).",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    direct_rows = load_jsonl(args.direct_jsonl)
    think_rows = load_jsonl(args.think_jsonl)

    if args.gate_mode == "always":
        results = crosscheck_rows(
            direct_rows,
            think_rows,
            strategy=args.strategy,
            method_name=args.method_name,
            mode_label=args.mode_label,
            strict_ids=not args.allow_partial_ids,
        )
        summary = summarize_crosscheck(results)
    else:
        sec_rows = load_jsonl(args.secondary_direct_jsonl) if args.secondary_direct_jsonl else None
        lex = load_vi_syllable_lexicon(args.lexicon) if args.lexicon else None
        results, summary = selective_crosscheck_rows(
            direct_rows,
            think_rows,
            secondary_direct_rows=sec_rows,
            gate_mode=args.gate_mode,
            strategy=args.strategy,
            lexicon=lex,
            method_name=args.method_name,
            mode_label=args.mode_label,
            strict_ids=not args.allow_partial_ids,
        )

    out_path = write_crosscheck_jsonl(
        results,
        args.output_jsonl,
        include_diagnostics=not args.minimal_contract,
    )

    if args.summary_json:
        sp = Path(args.summary_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    extra = ""
    if args.gate_mode != "always":
        extra = (
            f" | gate={args.gate_mode}"
            f" | think_called={summary['n_think_called']}/{summary['n_samples']}"
            f" ({summary['think_called_rate']:.1%})"
            f" | latency_saved={summary['latency_saved_pct']:.1f}%"
        )

    print(
        f"[M2 CrossCheck | strategy={args.strategy}{extra}] "
        f"n={summary['n_samples']} | "
        f"agreed={summary['n_agreed']} ({summary['agreement_rate']:.1%}) | "
        f"flagged={summary['n_flagged_for_review']} ({summary['review_flag_rate']:.1%}) | "
        f"recovered_think={summary['recovered_from_reasoning_count']} -> {out_path}"
    )
    if summary["disagreement_kinds"]:
        print(f"  Phân bố loại bất đồng: {summary['disagreement_kinds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
