"""Unit tests for model-family-aware thinking trace parsing in models.runners."""

from __future__ import annotations

from models.runners import _infer_runner_model_family, parse_thinking_output


def test_qianfan_plain_text_in_think_mode() -> None:
    raw = "Mã khuyến mãi: 123456879"
    reasoning, answer = parse_thinking_output(
        raw, enable_thinking=True, model_family="qianfan_ocr"
    )
    assert reasoning is None
    assert answer == "Mã khuyến mãi: 123456879"


def test_qianfan_full_layout_as_thought() -> None:
    raw = (
        "<think><box>[[<COORD_059>, <COORD_410>, <COORD_932>, <COORD_759>]]</box>\n"
        "<label>text</label>\n"
        "<brief>Văn bản tiếng Việt hiển thị mã khuyến mãi.</brief></think>\n"
        "Mã khuyến mãi: 123456879"
    )
    reasoning, answer = parse_thinking_output(
        raw, enable_thinking=True, model_family="qianfan_ocr"
    )
    assert reasoning is not None
    assert "<box>" in reasoning
    assert answer == "Mã khuyến mãi: 123456879"


def test_qianfan_unclosed_think_tag_stays_reasoning() -> None:
    raw = "<think><box>[[<COORD_001>, <COORD_002>]]</box>\n<brief>Đang suy luận..."
    reasoning, answer = parse_thinking_output(
        raw, enable_thinking=True, model_family="qianfan_ocr"
    )
    assert reasoning is not None
    assert "<box>" in reasoning
    assert answer == ""


def test_qianfan_layout_tags_without_think_stays_reasoning() -> None:
    raw = "<box>[[<COORD_010>, <COORD_020>]]</box>\n<label>text</label>\n<brief>text</brief>"
    reasoning, answer = parse_thinking_output(
        raw, enable_thinking=True, model_family="qianfan_ocr"
    )
    assert reasoning is not None
    assert answer == ""


def test_qianfan_case_insensitive_think_tags() -> None:
    raw = "<THINK>internal note</THINK>\nKết quả cuối"
    reasoning, answer = parse_thinking_output(
        raw, enable_thinking=True, model_family="qianfan_ocr"
    )
    assert reasoning == "internal note"
    assert answer == "Kết quả cuối"


def test_qwen35_split_without_opening_tag() -> None:
    raw = "Let me check the diacritic carefully.</think>\nPhiếu báo điễm"
    reasoning, answer = parse_thinking_output(
        raw, enable_thinking=True, model_family="qwen3_5"
    )
    assert reasoning == "Let me check the diacritic carefully."
    assert answer == "Phiếu báo điễm"


def test_qwen35_unclosed_reasoning_returns_empty_answer() -> None:
    raw = "Analyzing the characters in the image one by one..."
    reasoning, answer = parse_thinking_output(
        raw, enable_thinking=True, model_family="qwen3_5"
    )
    assert reasoning == raw
    assert answer == ""


def test_generic_default_preserves_existing_behavior() -> None:
    raw = "Unclosed plain text"
    reasoning, answer = parse_thinking_output(raw, enable_thinking=True)
    assert reasoning == "Unclosed plain text"
    assert answer == ""


def test_nothink_returns_stripped_text() -> None:
    raw = "  Một tuần có 7 ngày.  "
    reasoning, answer = parse_thinking_output(
        raw, enable_thinking=False, model_family="qianfan_ocr"
    )
    assert reasoning is None
    assert answer == "Một tuần có 7 ngày."


def test_infer_runner_model_family() -> None:
    class DummyRunner:
        _faithocr_model_family = "qianfan_ocr"

    assert _infer_runner_model_family(DummyRunner()) == "qianfan_ocr"

    class DummyModelConfig:
        model = "Qwen/Qwen3.5-4B"

    class DummyEngine:
        model_config = DummyModelConfig()

    class DummyFallbackRunner:
        llm_engine = DummyEngine()

    assert _infer_runner_model_family(DummyFallbackRunner()) == "qwen3_5"

    assert _infer_runner_model_family(object()) == "generic"
