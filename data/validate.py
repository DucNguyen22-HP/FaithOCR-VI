"""Kiểm tra chất lượng nhãn của bộ dữ liệu FaithOCR-VI.

    python data/validate.py data/generated/metadata.jsonl
    python data/validate.py data/generated/metadata.jsonl --contact-sheet sheet.png
    python data/validate.py data/real/labels.jsonl          # ảnh thật

Kiểm tra từng dòng:
  - đủ 8 trường hợp đồng, kiểu dữ liệu đúng, id không trùng;
  - gt / plausible ở dạng Unicode NFC;
  - mẫu bất thường: gt != plausible; mẫu đối chứng: gt == plausible;
  - gt[anomaly_start:anomaly_end] == anomaly_gt, và thay anomaly_gt bằng
    anomaly_plausible thì ra đúng plausible;
  - file ảnh tồn tại và mở được;
  - (nếu có từ điển) mẫu nonword thật sự không có trong từ điển.
In bảng số lượng theo loại x mức độ khó. Thoát mã 1 nếu có lỗi.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vi_text as vt  # noqa: E402

CONTRACT = {"id": str, "image_path": str, "gt": str, "plausible": str,
            "anomaly_type": str, "difficulty": str, "is_control": bool, "seed": int}


REPO = HERE.parent


def resolve_image(image_path: str, root: Path) -> Path:
    """image_path tương đối so với gốc repo (hợp đồng chung); tuyệt đối thì giữ nguyên."""
    p = Path(image_path)
    return p if p.is_absolute() else root / p


def check(rows: list[dict], root: Path, lexicon: set | None, check_images: bool) -> list[str]:
    errs = []
    ids = Counter(r.get("id") for r in rows)
    for i, (k, c) in enumerate(ids.items()):
        if c > 1:
            errs.append(f"id trùng: {k} ({c} lần)")
    for r in rows:
        rid = r.get("id", "?")
        for f, t in CONTRACT.items():
            if f not in r:
                errs.append(f"{rid}: thiếu trường {f}")
            elif not isinstance(r[f], t) or (t is int and isinstance(r[f], bool)):
                errs.append(f"{rid}: trường {f} phải là {t.__name__}")
        if any(f not in r for f in ("gt", "plausible")):
            continue
        for f in ("gt", "plausible", "anomaly_gt", "anomaly_plausible"):
            if f in r and isinstance(r[f], str) and unicodedata.normalize("NFC", r[f]) != r[f]:
                errs.append(f"{rid}: {f} chưa chuẩn hóa NFC")
        if r.get("is_control") and r["gt"] != r["plausible"]:
            errs.append(f"{rid}: đối chứng nhưng gt != plausible")
        if not r.get("is_control") and r["gt"] == r["plausible"]:
            errs.append(f"{rid}: bất thường nhưng gt == plausible")
        if "anomaly_start" in r:
            s, e = r["anomaly_start"], r["anomaly_end"]
            if r["gt"][s:e] != r["anomaly_gt"]:
                errs.append(f"{rid}: gt[{s}:{e}]={r['gt'][s:e]!r} != anomaly_gt={r['anomaly_gt']!r}")
            elif r["gt"][:s] + r["anomaly_plausible"] + r["gt"][e:] != r["plausible"]:
                errs.append(f"{rid}: thay vùng bất thường không ra plausible")
        if lexicon is not None and r.get("anomaly_type") == "nonword" and not r.get("is_control"):
            w = r.get("anomaly_gt", "").lower()
            if w in lexicon:
                errs.append(f"{rid}: '{w}' có trong từ điển, không phải từ không tồn tại")
        if check_images:
            p = resolve_image(r["image_path"], root)
            if not p.exists():
                errs.append(f"{rid}: không thấy ảnh {p}")
            else:
                try:
                    with Image.open(p) as im:
                        im.verify()
                except Exception as ex:  # noqa: BLE001
                    errs.append(f"{rid}: ảnh hỏng ({ex})")
    return errs


def table(rows):
    types = sorted({r["anomaly_type"] for r in rows})
    diffs = sorted({r["difficulty"] for r in rows})
    c = Counter((r["anomaly_type"], r["difficulty"], r["is_control"]) for r in rows)
    head = f"{'loại':14s}" + "".join(f"{d:>10s}" for d in diffs) + f"{'tổng':>8s}"
    print(head)
    print("-" * len(head))
    for t in types:
        cells = [f"{c[(t, d, False)]}+{c[(t, d, True)]}" for d in diffs]
        tot = sum(c[(t, d, k)] for d in diffs for k in (False, True))
        print(f"{t:14s}" + "".join(f"{x:>10s}" for x in cells) + f"{tot:>8d}")
    print("(ô = số mẫu bất thường + số mẫu đối chứng)")


def contact_sheet(rows, root: Path, out: Path, per_type: int = 3, width: int = 1400):
    """Lưới ảnh để xem nhanh: mỗi hàng là một mẫu gốc ở mọi mức độ khó."""
    diffs = ["clean", "blur", "lowres", "skew", "noisy"]
    by_base: dict = {}
    for r in rows:
        by_base.setdefault(r.get("base_id", r["id"]), {})[r["difficulty"]] = r
    chosen, seen = [], Counter()
    for b, d in sorted(by_base.items()):
        t = next(iter(d.values()))["anomaly_type"]
        if seen[t] < per_type and not next(iter(d.values()))["is_control"]:
            chosen.append(d)
            seen[t] += 1
    cols = [x for x in diffs if any(x in d for d in chosen)]
    cell_w, cell_h, cap = width // len(cols), 150, 40
    sheet = Image.new("RGB", (cell_w * len(cols), (cell_h + cap) * len(chosen)), "white")
    dr = ImageDraw.Draw(sheet)
    try:
        f = ImageFont.truetype(str(next((HERE / "assets" / "fonts").glob("NotoSans*.ttf"))), 14)
    except Exception:  # noqa: BLE001
        f = ImageFont.load_default()
    for i, d in enumerate(chosen):
        y = i * (cell_h + cap)
        r0 = next(iter(d.values()))
        dr.text((4, y + 2), f"{r0['base_id']}  gt: {r0.get('anomaly_gt')}  |  plausible: {r0.get('anomaly_plausible')}",
                fill=(180, 0, 0), font=f)
        for j, dname in enumerate(cols):
            if dname not in d:
                continue
            im = Image.open(resolve_image(d[dname]["image_path"], root)).convert("RGB")
            im.thumbnail((cell_w - 8, cell_h - 4))
            sheet.paste(im, (j * cell_w + 4, y + cap - 14))
    sheet.save(out)
    print(f"Đã lưu contact sheet: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metadata")
    ap.add_argument("--root", default=str(REPO),
                    help="thư mục gốc của image_path (mặc định: gốc repo, giống models/runners.py)")
    ap.add_argument("--wordlist", default=str(HERE / "assets" / "Viet74K.txt"))
    ap.add_argument("--no-images", action="store_true", help="bỏ qua kiểm tra file ảnh")
    ap.add_argument("--contact-sheet", help="lưu ảnh lưới để xem nhanh")
    a = ap.parse_args()
    meta = Path(a.metadata)
    root = Path(a.root)
    rows = [json.loads(l) for l in meta.read_text(encoding="utf-8").splitlines() if l.strip()]
    lex = vt.load_syllables(a.wordlist) if Path(a.wordlist).exists() else None
    errs = check(rows, root, lex, not a.no_images)
    print(f"{len(rows)} dòng, {len({r.get('base_id', r.get('id')) for r in rows})} mẫu gốc")
    if rows and "anomaly_type" in rows[0]:
        table(rows)
    if a.contact_sheet:
        contact_sheet(rows, root, Path(a.contact_sheet))
    if errs:
        print(f"\n{len(errs)} LỖI:")
        for e in errs[:50]:
            print("  " + e)
        sys.exit(1)
    print("\nKhông có lỗi.")


if __name__ == "__main__":
    main()
