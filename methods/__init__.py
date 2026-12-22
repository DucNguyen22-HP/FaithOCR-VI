"""Các phương pháp giảm thiểu ghi đè tiên nghiệm ngôn ngữ cho dự án FaithOCR-VI (Task D).

Bao gồm:
- M2 (`methods.crosscheck`): Kiểm tra chéo giữa chế độ đọc trực tiếp (`nothink`)
  và chế độ có suy luận (`think`) ở mức từ/ký tự sau chuẩn hóa Unicode NFC.
- M3 (`methods.vcd`): Giải mã tương phản theo ảnh (Visual Contrastive Decoding)
  trên phân phối logits giữa ảnh gốc và ảnh làm nhiễu thị giác.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_SUBMODULES = {
    "crosscheck": ".crosscheck",
    "vcd": ".vcd",
}

__all__ = [
    "crosscheck",
    "vcd",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        module = import_module(_LAZY_SUBMODULES[name], __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
