"""Tải font tiếng Việt (giấy phép OFL) và danh sách từ tiếng Việt vào data/assets/.

Thư mục assets/ nằm trong .gitignore: không commit font hay từ điển,
mỗi người tự chạy script này một lần.

    python data/fetch_assets.py

Mỗi file được kiểm tra SHA-256 để mọi người dùng đúng cùng một phiên bản
(bảo đảm sinh lại được ảnh giống hệt nhau từ cùng seed).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

GF = "https://raw.githubusercontent.com/google/fonts/main/ofl/"

FONTS = {
    # tên file lưu: (đường dẫn trong google/fonts, sha256)
    "BeVietnamPro-Regular.ttf": ("bevietnampro/BeVietnamPro-Regular.ttf",
                                 "cd1ef6e9d7db28ad5cdb88a65ccbe693870e60d340b791f349d248342b4fe4c3"),
    "Lora.ttf": ("lora/Lora%5Bwght%5D.ttf",
                 "822a6621ccbe8d97d20ac88c1c41f5615c9c2c202eaa75f272cd452aac6475a7"),
    "NotoSans.ttf": ("notosans/NotoSans%5Bwdth,wght%5D.ttf",
                     "bfb7bb691513f12e734dc346c03a03f784912432d7e3fa8e56efcf906fe86b3d"),
    "NotoSerif.ttf": ("notoserif/NotoSerif%5Bwdth,wght%5D.ttf",
                      "4d8e6761424656867019081a1a01336f3cb086982682698714054fc33f782713"),
    "Roboto.ttf": ("roboto/Roboto%5Bwdth,wght%5D.ttf",
                   "d7598e12c5dbef095ff8272cfc55da0250bd07fbdecbac8a530b9b277872a134"),
    "OpenSans.ttf": ("opensans/OpenSans%5Bwdth,wght%5D.ttf",
                     "36643644f318a812aab2d2ed3bb98f8cf0872527f835fe9398d95fe6b9adb878"),
    "Merriweather.ttf": ("merriweather/Merriweather%5Bopsz,wdth,wght%5D.ttf",
                         "d0ed0e359e396af7ad05e73dffd11a3a4c326ea0d0283c56bd9361cb2cc86a96"),
    "RobotoMono.ttf": ("robotomono/RobotoMono%5Bwght%5D.ttf",
                       "66a80e79d17e4c7cabd162e2916578a4cc08fd19eef6e2a643305eae9c567b2b"),
}

# Danh sách từ của Hồ Ngọc Đức (GPL), chỉ dùng lúc sinh dữ liệu để kiểm tra
# "từ không tồn tại" thật sự không có trong tiếng Việt. Không phân phối lại.
WORDLIST = ("Viet74K.txt",
            "https://raw.githubusercontent.com/duyet/vietnamese-wordlist/master/Viet74K.txt",
            "b83d49308336f12ca46d06287d8db6e2cdc7a725d9a9dac56930051775fafb90")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch(url: str, dest: Path, expected: str, force: bool) -> bool:
    if dest.exists() and not force:
        if sha256(dest) == expected:
            print(f"  đã có   {dest.name}")
            return True
    print(f"  tải     {dest.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r:
        dest.write_bytes(r.read())
    got = sha256(dest)
    if got != expected:
        print(f"  CẢNH BÁO: {dest.name} có sha256 {got}, khác bản đã chốt {expected}.\n"
              f"  File gốc trên GitHub có thể đã đổi; ảnh sinh ra có thể khác bản của nhóm.",
              file=sys.stderr)
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", default=str(Path(__file__).parent / "assets"))
    ap.add_argument("--force", action="store_true", help="tải lại kể cả khi đã có")
    a = ap.parse_args()
    root = Path(a.assets)
    ok = True
    print("Font (SIL Open Font License, từ github.com/google/fonts):")
    for name, (path, h) in FONTS.items():
        ok &= fetch(GF + path, root / "fonts" / name, h, a.force)
    print("Danh sách từ:")
    name, url, h = WORDLIST
    ok &= fetch(url, root / name, h, a.force)
    print("Xong." if ok else "Xong, nhưng có file khác checksum (xem cảnh báo ở trên).")


if __name__ == "__main__":
    main()
