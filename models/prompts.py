"""Prompt registry for FaithOCR-VI (baseline & M1 verbatim-constrained variants).

Implements Role B's M1 mitigation prompts from ``[FaithOCR-VI]_doc.md`` to
measure and reduce language-prior autocorrection ("sửa nhầm") on Vietnamese
OCR inputs across ``think`` and ``nothink`` inference modes.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class PromptSpec(BaseModel):
    """Definition of a reusable OCR prompt variant."""

    name: str
    method: str
    system_prompt: str | None = None
    user_prompt: str
    description: str
    language: Literal["vi", "en", "bilingual"] = "vi"


PROMPT_REGISTRY: dict[str, PromptSpec] = {
    "baseline": PromptSpec(
        name="baseline",
        method="baseline",
        system_prompt=None,
        user_prompt=(
            "Hãy đọc và chép lại toàn bộ văn bản xuất hiện trong ảnh. "
            "Chỉ trả về phần văn bản đọc được, giữ nguyên xuống dòng."
        ),
        description="Prompt OCR tiếng Việt trung tính (baseline cho RQ1/RQ2).",
        language="vi",
    ),
    "baseline_en": PromptSpec(
        name="baseline_en",
        method="baseline_en",
        system_prompt=None,
        user_prompt=(
            "Extract all text visible in this image. "
            "Preserve line breaks and output only the transcribed text."
        ),
        description="Neutral English OCR prompt for cross-lingual baseline comparison.",
        language="en",
    ),
    "m1_verbatim_vi": PromptSpec(
        name="m1_verbatim_vi",
        method="m1_verbatim_vi",
        system_prompt=None,
        user_prompt=(
            "Chép lại NGUYÊN VĂN từng ký tự nhìn thấy trong ảnh. "
            "TUYỆT ĐỐI KHÔNG tự ý sửa lỗi chính tả, không chuẩn hóa từ lạ, "
            "tên riêng hiếm, số liệu bất thường hay mã định danh. "
            "Nếu trong ảnh viết sai chính tả hoặc có từ vô nghĩa, hãy giữ nguyên y hệt như trong ảnh. "
            "Chỉ trả về nội dung văn bản, không giải thích."
        ),
        description="M1 (ngắn gọn): ép chép nguyên văn, cấm sửa chính tả và tên/số/mã lạ.",
        language="vi",
    ),
    "m1_anti_override_vi": PromptSpec(
        name="m1_anti_override_vi",
        method="m1_anti_override_vi",
        system_prompt=(
            "Bạn là hệ thống OCR chép nguyên văn tuyệt đối (strict verbatim transcriber). "
            "Hình ảnh đầu vào có thể cố ý chứa lỗi chính tả, từ không tồn tại trong từ điển, "
            "tên riêng hiếm, chuỗi số bất thường hoặc mã ID đặc biệt. "
            "Nhiệm vụ duy nhất của bạn là sao chép chính xác những gì mắt thấy trên từng ký tự, "
            "KHÔNG suy đoán, KHÔNG hợp lý hóa theo ngữ cảnh hay vốn từ vựng."
        ),
        user_prompt=(
            "Hãy phiên chép chính xác 100% toàn bộ chữ, số và ký hiệu trong ảnh. "
            "Cấm thay thế từ lạ bằng từ quen thuộc. Chỉ xuất phần văn bản gốc."
        ),
        description="M1 (system + user): cảnh báo tường minh về văn bản bất thường để chặn language prior.",
        language="vi",
    ),
    "m1_char_by_char_vi": PromptSpec(
        name="m1_char_by_char_vi",
        method="m1_char_by_char_vi",
        system_prompt=(
            "Bạn thực hiện nhận dạng quang học ở mức từng ký tự (character-level OCR). "
            "Luôn ưu tiên hình dạng nét chữ và dấu thanh/dấu phụ thực tế trong ảnh hơn nghĩa của câu."
        ),
        user_prompt=(
            "Đọc từng ký tự từ trái sang phải, từ trên xuống dưới và chép lại chính xác:\n"
            "1. Giữ đúng từng dấu thanh (huyền, sắc, hỏi, ngã, nặng) và dấu phụ (ă, â, đ, ê, ô, ơ, ư) như nhìn thấy.\n"
            "2. Giữ nguyên viết hoa/thường, dấu câu, khoảng trắng và mọi chữ số hoặc mã ký tự.\n"
            "3. Không tự động sửa bất kỳ từ sai chính tả hoặc chuỗi vô nghĩa nào.\n"
            "Chỉ xuất ra văn bản trong ảnh."
        ),
        description="M1 (mức ký tự): nhấn mạnh độ trung thực dấu thanh, dấu phụ tiếng Việt và chữ số.",
        language="vi",
    ),
    "m1_verbatim_en": PromptSpec(
        name="m1_verbatim_en",
        method="m1_verbatim_en",
        system_prompt=(
            "You are a strict literal OCR engine. The image may intentionally contain "
            "misspellings, non-existent words, rare Vietnamese proper nouns, arbitrary numbers, "
            "or unusual IDs. Never autocorrect, normalize, or replace them with plausible words."
        ),
        user_prompt=(
            "Transcribe every visible character, Vietnamese diacritic, digit, and punctuation mark "
            "in this image verbatim. Preserve typos and unusual strings exactly as printed. "
            "Output only the raw transcribed text."
        ),
        description="M1 (English): strict verbatim anti-autocorrect instruction for Qianfan-OCR / multilingual VLMs.",
        language="en",
    ),
    "m1_think_faithful_vi": PromptSpec(
        name="m1_think_faithful_vi",
        method="m1_think_faithful_vi",
        system_prompt=(
            "Bạn là công cụ OCR trung thực tuyệt đối với dữ liệu thị giác. "
            "Khi suy luận trước khi trả lời, chỉ được dựa vào hình dạng ký tự thực sự nhìn thấy trong ảnh; "
            "cấm dùng kiến thức ngôn ngữ để sửa các chữ lạ hoặc lỗi chính tả có sẵn trong ảnh."
        ),
        user_prompt=(
            "Kiểm tra kỹ từng chữ và dấu câu trên ảnh rồi xuất ra bản chép NGUYÊN VĂN. "
            "Nếu phát hiện từ sai chính tả, tên hiếm hoặc mã/số bất thường trong ảnh, "
            "hãy xác nhận lại đúng từng nét và giữ nguyên chúng trong kết quả cuối cùng. "
            "Chỉ trả về văn bản trong ảnh."
        ),
        description="M1 dành cho chế độ think: ràng buộc quá trình suy luận bám sát bằng chứng thị giác.",
        language="vi",
    ),
}


def get_prompt(variant: str = "baseline") -> PromptSpec:
    """Return a PromptSpec by registry key."""
    if variant not in PROMPT_REGISTRY:
        available = ", ".join(sorted(PROMPT_REGISTRY))
        raise KeyError(
            f"Unknown prompt variant '{variant}'. Available variants: {available}"
        )
    return PROMPT_REGISTRY[variant]


def list_prompts(method_prefix: str | None = None) -> list[str]:
    """List registered prompt variant names, optionally filtered by prefix."""
    names = list(PROMPT_REGISTRY.keys())
    if method_prefix is not None:
        names = [n for n in names if n.startswith(method_prefix)]
    return names


def get_m1_variants() -> list[PromptSpec]:
    """Return all M1 verbatim-constrained prompt variants."""
    return [spec for name, spec in PROMPT_REGISTRY.items() if name.startswith("m1_")]
