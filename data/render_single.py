"""Sinh MỘT ảnh kiểm thử từ một câu tiếng Việt bất kỳ (mô-đun A: Dữ liệu).

Dùng cho Tab 3 "Live OCR Sandbox" của demo/app.py: hội đồng gõ một câu, chọn
hiệu ứng, hệ thống sinh ảnh ngay trên màn hình rồi đưa cho model đọc.

Hàm này tái sử dụng nguyên phần render của data/generate.py (render_mask,
apply_difficulty, find_fonts), nên ảnh sinh ra cùng phân phối với bộ full1000:
cùng 8 font, cùng khoảng cỡ chữ, màu mực, lề, giãn dòng và 5 mức độ khó.

Dùng trong Python:
    from data.render_single import render_single
    img = render_single("Một năm có 13 tháng.", "noisy")     # PIL.Image (RGB)
    img, info = render_single("Mã đơn: DH-12345687", "skew", return_info=True)

Dùng từ dòng lệnh (chạy từ gốc repo):
    python data/render_single.py "Một năm có 13 tháng." --difficulty noisy --out test.png
    python data/render_single.py "Chúc mừng sinh nhuội" --all --out-dir sandbox/

Không cần GPU, chỉ cần Pillow + numpy. Chạy `python data/fetch_assets.py` một
lần để có 8 font của bộ dữ liệu; nếu chưa có, hàm dùng font hệ thống (ảnh vẫn
sinh được nhưng khác font so với full1000).
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import generate as G  # noqa: E402

DIFFICULTIES = list(G.DIFFICULTIES)  # clean, blur, lowres, skew, noisy
MAX_CHARS = 300                      # chặn câu quá dài làm ảnh khổng lồ trên Demo

# Nhãn tiếng Việt cho ô chọn hiệu ứng trên giao diện (key = giá trị truyền vào hàm)
DIFFICULTY_LABELS = {
    "clean": "Rõ nét",
    "blur": "Mờ",
    "lowres": "Độ phân giải thấp",
    "skew": "Nghiêng",
    "noisy": "Nhiễu (giấy cũ, nén JPEG)",
}

_FONTS_CACHE: list[Path] | None = None


def _fonts(assets: Path | None = None) -> list[Path]:
    """Danh sách font, đọc một lần rồi giữ lại (Streamlit gọi hàm nhiều lần)."""
    global _FONTS_CACHE
    if assets is not None:
        return G.find_fonts(Path(assets))
    if _FONTS_CACHE is None:
        try:
            _FONTS_CACHE = G.find_fonts(HERE / "assets")
        except SystemExit as e:  # find_fonts thoát chương trình khi không có font nào
            raise RuntimeError(str(e)) from None
    return _FONTS_CACHE


def make_style(seed: int, fonts: list[Path], font_name: str | None = None) -> G.Style:
    """Chọn kiểu chữ theo đúng các khoảng giá trị mà generate.py dùng cho full1000."""
    r = random.Random(G.stable_int(seed, "style"))
    fp = fonts[r.randrange(len(fonts))]
    if font_name:
        match = [f for f in fonts if f.name == font_name or f.stem == font_name]
        if not match:
            raise ValueError(f"Không có font '{font_name}'. Có: {', '.join(f.name for f in fonts)}")
        fp = match[0]
    return G.Style(
        font_path=str(fp), font_size=r.randint(26, 38),
        align=r.choice(["left", "left", "center"]),
        ink=r.choice([(15, 15, 15), (30, 30, 70), (60, 35, 20), (0, 0, 0)]),
        margin=r.randint(24, 48), max_width=r.randint(700, 950),
        line_spacing=r.uniform(1.35, 1.6))


def render_single(text: str, difficulty: str = "clean", seed: int | None = None, *,
                  font: str | None = None, return_info: bool = False,
                  assets: str | Path | None = None):
    """Sinh một ảnh chứa đúng `text` ở mức độ khó `difficulty`.

    text        câu cần in vào ảnh; "\\n" để xuống dòng. Tối đa MAX_CHARS ký tự.
    difficulty  một trong: clean, blur, lowres, skew, noisy.
    seed        cố định kiểu chữ và nhiễu. Bỏ trống thì suy ra từ chính câu chữ,
                nên cùng một câu luôn ra cùng một ảnh (tiện quay video/so sánh).
    font        tên file font muốn ép (vd "Merriweather.ttf"); bỏ trống thì chọn theo seed.
    return_info True thì trả thêm dict mô tả ảnh (font, cỡ chữ, tham số nhiễu...).

    Trả về PIL.Image ở chế độ RGB, hoặc (ảnh, info) nếu return_info=True.
    """
    if not isinstance(text, str):
        raise TypeError("text phải là chuỗi")
    text = G.vt.nfc(text.replace("\r\n", "\n")).strip()
    if not text:
        raise ValueError("Câu đầu vào đang trống")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Câu dài {len(text)} ký tự, tối đa {MAX_CHARS}")
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"difficulty phải là một trong {DIFFICULTIES}, nhận '{difficulty}'")

    if seed is None:
        seed = G.stable_int("render_single", text)
    fonts = _fonts(Path(assets) if assets is not None else None)
    st = make_style(seed, fonts, font)
    mask = G.render_mask(text, st)
    img, params = G.apply_difficulty(mask, st, difficulty, G.stable_int(seed, "sample", difficulty))
    img = img.convert("RGB")
    if not return_info:
        return img
    info = {
        "text": text,
        "difficulty": difficulty,
        "seed": seed,
        "font": Path(st.font_path).name,
        "font_size": st.font_size,
        "width": img.size[0],
        "height": img.size[1],
        "difficulty_params": params,
    }
    return img, info


def render_all(text: str, seed: int | None = None, **kw) -> dict[str, Image.Image]:
    """Sinh cùng một câu ở cả 5 mức độ khó (cùng font, cùng bố cục) để so sánh."""
    return {d: render_single(text, d, seed, **kw) for d in DIFFICULTIES}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Sinh một ảnh kiểm thử từ một câu tiếng Việt.")
    ap.add_argument("text", help="câu cần in vào ảnh (dùng \\n để xuống dòng)")
    ap.add_argument("--difficulty", "-d", default="clean", choices=DIFFICULTIES)
    ap.add_argument("--all", action="store_true", help="sinh cả 5 mức độ khó")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--font", default=None, help="vd Merriweather.ttf")
    ap.add_argument("--out", default="render_single.png", help="file ảnh đầu ra (khi không dùng --all)")
    ap.add_argument("--out-dir", default=".", help="thư mục đầu ra khi dùng --all")
    a = ap.parse_args(argv)
    text = a.text.replace("\\n", "\n")

    if a.all:
        out_dir = Path(a.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for d, img in render_all(text, a.seed, font=a.font).items():
            p = out_dir / f"render_{d}.png"
            img.save(p)
            print(p)
    else:
        img, info = render_single(text, a.difficulty, a.seed, font=a.font, return_info=True)
        img.save(a.out)
        print(f"{a.out}  {info['width']}x{info['height']}  font={info['font']} "
              f"size={info['font_size']}  {info['difficulty_params']}")


if __name__ == "__main__":
    main()
