"""Tạo thẻ in để chụp tập ảnh thật (30-50 ảnh) và file nhãn đi kèm.

    python data/real/make_cards.py                 # 40 thẻ -> data/real/cards.pdf + labels.jsonl

Cách dùng:
  1. In cards.pdf (A4, 100%, không "fit to page").
  2. Cắt theo đường nét đứt. Mã thẻ (R01, R02...) in BÊN NGOÀI khung,
     không để lọt vào ảnh chụp: mô hình sẽ đọc cả mã thẻ nếu nó nằm trong ảnh.
  3. Chụp mỗi thẻ bằng điện thoại, đổi điều kiện cho đa dạng: ánh sáng đèn /
     tự nhiên, hơi nghiêng, có bóng tay, đặt trên mặt bàn có vân...
  4. Lưu ảnh vào data/real/photos/ với tên đúng mã thẻ: R01.jpg, R02.jpg...
     (ảnh HEIC của iPhone cần đổi sang JPG).
  5. Chạy: python data/validate.py data/real/labels.jsonl

Nhãn đã có sẵn từ corpus nên không phải gõ tay; chỉ cần đặt tên file đúng.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
sys.path.insert(0, str(DATA))
import generate as G  # noqa: E402

DPI = 150
A4 = (int(8.27 * DPI), int(11.69 * DPI))  # 1240 x 1753


def fit_mask(text: str, font_path: str, box_w: int, box_h: int, size: int):
    while size >= 16:
        st = G.Style(font_path=font_path, font_size=size, align="left", ink=(0, 0, 0),
                     margin=0, max_width=box_w, line_spacing=1.4)
        m = G.render_mask(text, st)
        if m.size[0] <= box_w and m.size[1] <= box_h:
            return m
        size -= 2
    raise SystemExit(f"Câu quá dài cho thẻ: {text!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=40, help="số thẻ (bội số của 5 để chia đều 5 loại)")
    ap.add_argument("--control-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=7070, help="khác seed của tập tự sinh để không trùng câu")
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--assets", default=str(DATA / "assets"))
    a = ap.parse_args()

    out = Path(a.out)
    (out / "photos").mkdir(parents=True, exist_ok=True)
    corpus = G.Corpus(DATA / "corpus", Path(a.assets) / "Viet74K.txt")
    fonts = G.find_fonts(Path(a.assets))
    bases = G.build_items(corpus, a.n, a.control_frac, a.seed)
    rng = random.Random(a.seed)
    rng.shuffle(bases)  # trộn để thẻ đối chứng không nằm cạnh thẻ sinh đôi

    cols, rows_per_page = 2, 4
    margin, gap = 60, 30
    card_w = (A4[0] - 2 * margin - gap) // cols
    card_h = (A4[1] - 2 * margin - (rows_per_page - 1) * gap) // rows_per_page - 28
    pad = 36
    id_font = ImageFont.truetype(str(fonts[0]), 18)

    pages, labels = [], []
    per_page = cols * rows_per_page
    for idx, b in enumerate(bases):
        if idx % per_page == 0:
            page = Image.new("RGB", A4, "white")
            pages.append(page)
            draw = ImageDraw.Draw(page)
        k = idx % per_page
        x = margin + (k % cols) * (card_w + gap)
        y = margin + (k // cols) * (card_h + 28 + gap)
        # khung cắt nét đứt
        for xx in range(x, x + card_w, 14):
            draw.line([(xx, y), (min(xx + 7, x + card_w), y)], fill=(150, 150, 150))
            draw.line([(xx, y + card_h), (min(xx + 7, x + card_w), y + card_h)], fill=(150, 150, 150))
        for yy in range(y, y + card_h, 14):
            draw.line([(x, yy), (x, min(yy + 7, y + card_h))], fill=(150, 150, 150))
            draw.line([(x + card_w, yy), (x + card_w, min(yy + 7, y + card_h))], fill=(150, 150, 150))
        it: G.TextItem = b["item"]
        font_path = str(fonts[rng.randrange(len(fonts))])
        m = fit_mask(it.gt, font_path, card_w - 2 * pad, card_h - 2 * pad, size=34)
        ox = x + (card_w - m.size[0]) // 2
        oy = y + (card_h - m.size[1]) // 2
        page.paste((0, 0, 0), (ox, oy, ox + m.size[0], oy + m.size[1]), m)
        cid = f"R{idx + 1:02d}"
        draw.text((x, y + card_h + 6), f"{cid}  (cắt bỏ phần này, không chụp)", fill=(120, 120, 120), font=id_font)
        start = len(it.prefix)
        labels.append({
            "id": f"real-{cid}",
            "image_path": G.repo_relpath(out / "photos" / f"{cid}.jpg"),  # vd data/real/photos/R01.jpg
            "gt": it.gt,
            "plausible": it.plausible,
            "anomaly_type": it.anomaly_type,
            "difficulty": "real",
            "is_control": b["is_control"],
            "seed": a.seed,
            "base_id": f"real-{b['base_id']}",
            "pair_id": f"real-{b['pair_id']}" if b["pair_id"] else None,
            "anomaly_gt": it.gt_span,
            "anomaly_plausible": it.plausible_span,
            "anomaly_start": start,
            "anomaly_end": start + len(it.gt_span),
            "frame_id": it.frame_id,
            "rule": it.rule,
            "font": Path(font_path).name,
            "card": cid,
        })

    pdf = out / "cards.pdf"
    pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=DPI)
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        for r in labels:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Đã tạo {len(labels)} thẻ trên {len(pages)} trang: {pdf}")
    print(f"Nhãn: {out / 'labels.jsonl'}  (ảnh chụp đặt vào {out / 'photos'}/R01.jpg ...)")


if __name__ == "__main__":
    main()
