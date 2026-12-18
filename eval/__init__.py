"""Đánh giá độ chính xác và mức độ ghi đè trong OCR tiếng Việt."""

__all__ = [
    "AnomalySpan",
    "EditStats",
    "SampleEvaluation",
    "aggregate_evaluations",
    "cer",
    "cer_stats",
    "classify_override",
    "diacritic_errors",
    "evaluate_predictions",
    "evaluate_sample",
    "extract_aligned_span",
    "levenshtein_stats",
    "load_jsonl",
    "normalize_nfc",
    "normalize_text",
    "resolve_anomaly_span",
    "tokenize_words",
    "wer",
    "wer_stats",
]


def __getattr__(name):
    # Giữ API 'from eval import cer' mà không nạp metrics hai lần khi chạy -m.
    if name not in __all__:
        raise AttributeError(name)
    from . import metrics
    return getattr(metrics, name)
