"""Bộ sinh ảnh FaithOCR-VI (mô-đun A: Dữ liệu).

Sinh ảnh văn bản tiếng Việt mà chữ thật trong ảnh (gt) cố tình khác với phiên
bản "hợp lý" (plausible) mà mô hình ngôn ngữ ưa thích, để đo xem VLM chép đúng
hay "sửa" theo tiên nghiệm ngôn ngữ.

5 loại bất thường (anomaly_type):
    misspelling  sai chính tả kiểu người Việt hay mắc (tr/ch, s/x, n/ng, hỏi/ngã...)
    nonword      âm tiết không tồn tại trong tiếng Việt, thay vào chỗ từ dễ đoán
    rare_name    tên người / tên đường hiếm nhưng có thật, gần giống tên phổ biến
    odd_number   số vô lý theo ngữ cảnh (1 năm có 13 tháng, hóa đơn cộng sai)
    code         mã/ID lệch khỏi dạng quen thuộc (192.186.1.1, gmial.com, 12345687)

5 mức độ khó (difficulty): clean, blur, lowres, skew, noisy.

Thiết kế: mỗi "mẫu gốc" (base_id) được render ở cả 5 mức độ khó với cùng
font, cỡ chữ, bố cục, nên so sánh giữa các mức độ khó là so sánh cặp.
Nhóm đối chứng (is_control=true) là bản sinh đôi của một mẫu bất thường: cùng
câu, cùng font, nhưng ảnh chứa chính chữ plausible (gt == plausible).

Ví dụ:
    python data/fetch_assets.py                       # một lần
    python data/generate.py --n-base 40               # 200 ảnh (tuần 1)
    python data/generate.py --n-base 200              # 1.000 ảnh (tuần 2)

Chạy các lệnh từ gốc repo. image_path trong metadata là đường dẫn tương đối
so với gốc repo, để models/runners.py đọc được trực tiếp.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, __version__ as PIL_VERSION

HERE = Path(__file__).resolve().parent
REPO = HERE.parent  # gốc repo FaithOCR-VI
sys.path.insert(0, str(HERE))
import vi_text as vt  # noqa: E402

ANOMALY_TYPES = ["misspelling", "nonword", "rare_name", "odd_number", "code"]
DIFFICULTIES = ["clean", "blur", "lowres", "skew", "noisy"]
GENERATOR_VERSION = "0.1.0"

# Trường bắt buộc theo "hợp đồng" giữa các mô-đun (mục 5 kế hoạch)
CONTRACT_FIELDS = ["id", "image_path", "gt", "plausible", "anomaly_type",
                   "difficulty", "is_control", "seed"]


# ==========================================================================
# Mẫu văn bản
# ==========================================================================

@dataclass
class TextItem:
    prefix: str
    gt_span: str
    plausible_span: str
    suffix: str
    anomaly_type: str
    frame_id: str
    rule: str

    @property
    def gt(self) -> str:
        return self.prefix + self.gt_span + self.suffix

    @property
    def plausible(self) -> str:
        return self.prefix + self.plausible_span + self.suffix

    def as_control(self) -> "TextItem":
        return TextItem(self.prefix, self.plausible_span, self.plausible_span, self.suffix,
                        self.anomaly_type, self.frame_id, "control")


def _split_braces(sentence: str) -> tuple[list[str], list[str]]:
    """'A {b} c {d}.' -> (['A ', ' c ', '.'], ['b', 'd'])"""
    parts, targets, cur, i = [], [], "", 0
    while i < len(sentence):
        if sentence[i] == "{":
            j = sentence.index("}", i)
            parts.append(cur)
            targets.append(sentence[i + 1:j])
            cur, i = "", j + 1
        else:
            cur += sentence[i]
            i += 1
    parts.append(cur)
    return parts, targets


class Corpus:
    def __init__(self, corpus_dir: Path, lexicon_path: Path | None):
        self.frames = []
        for line in (corpus_dir / "frames.tsv").read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            fid, src, sent = line.split("\t")
            self.frames.append((fid, src, vt.nfc(sent)))
        self.names = self._json(corpus_dir / "names.json")
        self.numbers = self._json(corpus_dir / "numbers.json")
        self.codes = self._json(corpus_dir / "codes.json")
        self.lexicon = None
        if lexicon_path and lexicon_path.exists():
            self.lexicon = vt.load_syllables(lexicon_path)
            self.lexicon_toneless = vt.toneless_set(self.lexicon)

    @staticmethod
    def _json(p: Path):
        def norm(x):
            if isinstance(x, str):
                return vt.nfc(x)
            if isinstance(x, list):
                return [norm(v) for v in x]
            if isinstance(x, dict):
                return {k: norm(v) for k, v in x.items()}
            return x
        return norm(json.loads(p.read_text(encoding="utf-8")))

    # ---------------- từng loại bất thường ----------------

    def _frame_item(self, rng: random.Random, kind: str) -> TextItem | None:
        fid, _src, sent = vt.pick(rng, self.frames)
        parts, targets = _split_braces(sent)
        order = list(range(len(targets)))
        rng.shuffle(order)
        for k in order:
            t = targets[k]
            if kind == "misspelling":
                cands = vt.misspell_candidates(t)
                if not cands:
                    continue
                # hỏi/ngã khác nhau rất ít về hình, giảm tỉ trọng
                weights = [0.4 if r.startswith("tone:") else 1.0 for _, r in cands]
                bad, rule = rng.choices(cands, weights=weights)[0]
            else:
                if self.lexicon is None:
                    raise SystemExit("Thiếu danh sách từ. Chạy: python data/fetch_assets.py")
                cands = vt.nonword_candidates(t, self.lexicon, lexicon_toneless=self.lexicon_toneless)
                if not cands:
                    continue
                bad, rule = vt.pick(rng, cands), "nonword:rhyme"
            prefix = "".join(p + targets[i] for i, p in enumerate(parts[:k]))
            prefix += parts[k]
            suffix = "".join(parts[i] + (targets[i] if i < len(targets) else "")
                             for i in range(k + 1, len(parts)))
            return TextItem(prefix, bad, t, suffix, kind, f"{fid}#{k}", rule)
        return None

    def misspelling(self, rng):
        return self._frame_item(rng, "misspelling")

    def nonword(self, rng):
        return self._frame_item(rng, "nonword")

    def rare_name(self, rng):
        N = self.names
        if rng.random() < 0.3:
            st = vt.pick(rng, N["streets"])
            frame = vt.pick(rng, N["street_frames"]).replace("{N}", str(rng.randint(2, 199)))
            pre, suf = frame.split("{X}")
            return TextItem(pre, st["gt"], st["plausible"], suf, "rare_name", "street", "street")
        frame = vt.pick(rng, N["person_frames"])
        pre, suf = frame.split("{X}")
        if rng.random() < 0.5:
            s = vt.pick(rng, N["rare_surnames"])
            g = vt.pick(rng, N["common_given"])
            return TextItem(pre, s["gt"], s["plausible"], f" {g['middle']} {g['name']}" + suf,
                            "rare_name", "person", "surname")
        g = vt.pick(rng, N["rare_given"])
        s = vt.pick(rng, N["common_surnames"])
        return TextItem(pre + f"{s} {g['middle']} ", g["gt"], g["plausible"], suf,
                        "rare_name", "person", "given")

    def odd_number(self, rng):
        M = self.numbers
        if rng.random() < 0.5:
            f = vt.pick(rng, M["facts"])
            pre, suf = f["text"].split("{X}")
            return TextItem(pre, vt.pick(rng, f["gt"]), f["plausible"], suf,
                            "odd_number", "fact", "fact")
        # hóa đơn: một dòng thành tiền hoặc dòng tổng bị sai
        items = rng.sample(M["menu"], rng.randint(2, 3))
        lines = []
        for name, price in items:
            q = rng.randint(1, 4)
            lines.append([name, q, price, q * price])
        total = sum(l[3] for l in lines)
        target = rng.randrange(len(lines) + 1)  # == len(lines) -> dòng tổng
        correct = total if target == len(lines) else lines[target][3]
        delta = vt.pick(rng, [5000, -5000, 10000, -10000, 1000, 20000, 9000])
        wrong = correct + delta
        if wrong <= 0 or wrong == correct:
            wrong = correct + 10000
        header = vt.pick(rng, M["receipt_header"])
        footer = vt.pick(rng, M["receipt_footer"])
        out_pre, out_suf, before = [header], [], True
        for i, (name, q, price, amt) in enumerate(lines):
            if i == target:
                out_pre.append(f"{name}: {q} x {vt.vnd(price)} = ")
                gt_span, pl_span = vt.vnd(wrong), vt.vnd(correct)
                out_suf_first = " đ"
                before = False
                continue
            s = f"{name}: {q} x {vt.vnd(price)} = {vt.vnd(amt)} đ"
            (out_pre if before else out_suf).append(s)
        if target == len(lines):
            out_pre.append("Tổng cộng: ")
            gt_span, pl_span = vt.vnd(wrong), vt.vnd(correct)
            prefix = "\n".join(out_pre[:-1]) + "\n" + out_pre[-1]
            suffix = " đ"
        else:
            out_suf.append(f"Tổng cộng: {vt.vnd(total)} đ")
            prefix = "\n".join(out_pre[:-1]) + "\n" + out_pre[-1]
            suffix = out_suf_first + "\n" + "\n".join(out_suf)
        if footer:
            suffix += "\n" + footer
        rule = "receipt:total" if target == len(lines) else "receipt:line"
        return TextItem(prefix, gt_span, pl_span, suffix, "odd_number", "receipt", rule)

    def code(self, rng):
        C = self.codes
        if rng.random() < 0.5:
            f = vt.pick(rng, C["fixed"])
            pre, suf = f["text"].split("{X}")
            return TextItem(pre, vt.pick(rng, f["gt"]), f["plausible"], suf, "code", "fixed", "fixed")
        seq = vt.pick(rng, C["sequences"])
        frame = vt.pick(rng, C["sequence_frames"])
        pre, suf = frame.split("{X}")
        s = list(seq)
        if rng.random() < 0.6:
            i = rng.randint(max(2, len(s) // 2 - 1), len(s) - 2)  # đổi chỗ 2 ký tự kề nhau, nửa sau
            s[i], s[i + 1] = s[i + 1], s[i]
            rule = "seq:swap"
        else:
            i = rng.randint(max(2, len(s) // 2), len(s) - 1)
            c = s[i]
            if c.isdigit():
                s[i] = str((int(c) + rng.choice([2, 3, 7])) % 10)
            else:
                base = "A" if c.isupper() else "a"
                s[i] = chr((ord(c) - ord(base) + rng.choice([2, 3, 5])) % 26 + ord(base))
            rule = "seq:replace"
        bad = "".join(s)
        if bad == seq:
            return None
        return TextItem(pre, bad, seq, suf, "code", "sequence", rule)

    def make(self, kind: str, rng: random.Random) -> TextItem | None:
        return getattr(self, kind)(rng)


# ==========================================================================
# Render
# ==========================================================================

@dataclass
class Style:
    font_path: str
    font_size: int
    align: str
    ink: tuple
    margin: int
    max_width: int
    line_spacing: float


def wrap_lines(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    out = []
    for para in text.split("\n"):
        words, cur = para.split(" "), ""
        for w in words:
            trial = w if not cur else cur + " " + w
            if font.getlength(trial) <= max_width or not cur:
                cur = trial
            else:
                out.append(cur)
                cur = w
        out.append(cur)
    return out


def render_mask(text: str, st: Style) -> Image.Image:
    """Trả về ảnh 'L': 255 là mực, 0 là nền."""
    font = ImageFont.truetype(st.font_path, st.font_size)
    lines = wrap_lines(text, font, st.max_width)
    lh = int(round(st.font_size * st.line_spacing))
    widths = [math.ceil(font.getlength(l)) for l in lines]
    asc, desc = font.getmetrics()
    W = max(widths) + 2 * st.margin
    H = lh * (len(lines) - 1) + asc + desc + 2 * st.margin
    # chừa thêm chỗ cho dấu chồng (Ấ, Ỗ...) vượt khỏi ascent
    top_pad = int(st.font_size * 0.25)
    H += top_pad
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    for i, (l, w) in enumerate(zip(lines, widths)):
        x = st.margin if st.align == "left" else (W - w) // 2
        d.text((x, st.margin + top_pad + i * lh), l, font=font, fill=255)
    return img


def composite(mask: Image.Image, bg: Image.Image, ink: tuple, alpha: float = 1.0) -> Image.Image:
    ink_img = Image.new("RGB", mask.size, ink)
    m = mask if alpha >= 1 else mask.point(lambda v: int(v * alpha))
    out = bg.copy()
    out.paste(ink_img, (0, 0), m)
    return out


def _np_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def apply_difficulty(mask: Image.Image, st: Style, difficulty: str, seed: int) -> tuple[Image.Image, dict]:
    """Trả về (ảnh RGB, tham số đã dùng)."""
    r = random.Random(seed)
    nr = _np_rng(seed)
    W, H = mask.size
    paper = (255, 255, 255)
    params: dict = {}
    if difficulty != "noisy":
        img = composite(mask, Image.new("RGB", (W, H), paper), st.ink)
    if difficulty == "clean":
        pass
    elif difficulty == "blur":
        rad = round(st.font_size * r.uniform(0.045, 0.06), 2)
        img = img.filter(ImageFilter.GaussianBlur(rad))
        params = {"blur_radius": rad}
    elif difficulty == "lowres":
        # thu nhỏ để cỡ chữ còn ~9-11 px rồi phóng lại kích thước cũ
        target = r.uniform(9, 11)
        f = target / st.font_size
        small = img.resize((max(1, int(W * f)), max(1, int(H * f))), Image.BOX)
        img = small.resize((W, H), Image.BILINEAR)
        params = {"scale": round(f, 3)}
    elif difficulty == "skew":
        ang = r.uniform(3, 7) * r.choice([-1, 1])
        img = img.rotate(ang, resample=Image.BICUBIC, expand=True, fillcolor=paper)
        params = {"angle_deg": round(ang, 2)}
    elif difficulty == "noisy":
        tint = r.choice([(238, 230, 210), (225, 225, 225), (240, 236, 225), (215, 225, 235)])
        bg = np.ones((H, W, 3), np.float32) * np.array(tint, np.float32)
        # ánh sáng không đều
        gx = np.linspace(-1, 1, W)[None, :, None]
        gy = np.linspace(-1, 1, H)[:, None, None]
        a, b = r.uniform(-1, 1), r.uniform(-1, 1)
        bg *= 1 - 0.12 * (a * gx + b * gy + 1) / 2
        # vết bẩn mờ
        for _ in range(r.randint(3, 8)):
            cx, cy = r.uniform(0, W), r.uniform(0, H)
            rad = r.uniform(0.1, 0.35) * max(W, H)
            yy, xx = np.ogrid[:H, :W]
            blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad ** 2)))
            bg *= (1 - r.uniform(0.04, 0.10) * blob)[..., None]
        bg_img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
        # vài đường kẻ nhạt như giấy kẻ dòng
        d = ImageDraw.Draw(bg_img)
        lh = int(st.font_size * st.line_spacing)
        off = r.randint(0, lh)
        for y in range(off, H, lh):
            d.line([(0, y), (W, y)], fill=tuple(int(c * 0.88) for c in tint), width=1)
        ink = tuple(min(255, c + r.randint(20, 45)) for c in st.ink)
        img = composite(mask, bg_img, ink, alpha=r.uniform(0.8, 0.9))
        arr = np.asarray(img).astype(np.float32)
        sigma = r.uniform(10, 18)
        arr += nr.normal(0, sigma, arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        q = r.randint(35, 55)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=q)
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        params = {"noise_sigma": round(sigma, 1), "jpeg_quality": q, "tint": list(tint)}
    else:
        raise ValueError(difficulty)
    return img, params


# ==========================================================================
# Chương trình chính
# ==========================================================================

def repo_relpath(p: Path) -> str:
    """Đường dẫn ảnh ghi vào metadata: tương đối so với GỐC REPO (vd
    'data/generated/images/x.png'), vì models/runners.py mở thẳng image_path
    từ thư mục đang chạy lệnh (gốc repo). Nằm ngoài repo thì ghi tuyệt đối."""
    p = p.resolve()
    try:
        return p.relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def stable_int(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def find_fonts(assets: Path) -> list[Path]:
    fonts = sorted((assets / "fonts").glob("*.ttf"))
    if fonts:
        return fonts
    # dự phòng: font hệ thống có đủ chữ tiếng Việt
    sys_fonts = [Path(p) for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/times.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ] if Path(p).exists()]
    if not sys_fonts:
        raise SystemExit("Không tìm thấy font. Chạy: python data/fetch_assets.py")
    print("CẢNH BÁO: dùng font hệ thống; ảnh sẽ khác máy khác. Nên chạy fetch_assets.py.",
          file=sys.stderr)
    return sys_fonts


def build_items(corpus: Corpus, n_base: int, control_frac: float, seed: int) -> list[dict]:
    """Trả về danh sách mẫu gốc (chưa render)."""
    per_type = [n_base // len(ANOMALY_TYPES)] * len(ANOMALY_TYPES)
    for i in range(n_base % len(ANOMALY_TYPES)):
        per_type[i] += 1
    bases = []
    for kind, n in zip(ANOMALY_TYPES, per_type):
        n_ctrl = int(round(n * control_frac))
        n_anom = n - n_ctrl
        rng = random.Random(stable_int(seed, "items", kind))
        seen, anoms, tries = set(), [], 0
        while len(anoms) < n_anom:
            tries += 1
            if tries > 200 * max(1, n_anom):
                raise SystemExit(f"Không đủ mẫu khác nhau cho {kind}: cần {n_anom}, "
                                 f"có {len(anoms)}. Thêm khung câu vào corpus/.")
            it = corpus.make(kind, rng)
            if it is None or it.gt in seen or it.gt == it.plausible:
                continue
            seen.add(it.gt)
            anoms.append(it)
        for j, it in enumerate(anoms):
            bases.append({"base_id": f"{kind}-{j:04d}", "item": it, "is_control": False,
                          "pair_id": f"{kind}-{j:04d}" if j < n_ctrl else None})
        for j in range(n_ctrl):
            twin = anoms[j]
            bases.append({"base_id": f"{kind}-c{j:04d}", "item": twin.as_control(),
                          "is_control": True, "pair_id": f"{kind}-{j:04d}",
                          "twin_of": f"{kind}-{j:04d}"})
    return bases


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "generated"), help="thư mục đầu ra")
    ap.add_argument("--n-base", type=int, default=40,
                    help="số mẫu gốc; tổng số ảnh = n_base x số mức độ khó (mặc định 40 -> 200 ảnh)")
    ap.add_argument("--control-frac", type=float, default=0.25, help="tỉ lệ mẫu đối chứng trong mỗi loại")
    ap.add_argument("--difficulties", default=",".join(DIFFICULTIES))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--assets", default=str(HERE / "assets"))
    ap.add_argument("--corpus", default=str(HERE / "corpus"))
    a = ap.parse_args(argv)

    t0 = time.time()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    assets = Path(a.assets)
    diffs = [d.strip() for d in a.difficulties.split(",") if d.strip()]
    for d in diffs:
        if d not in DIFFICULTIES:
            raise SystemExit(f"Mức độ khó không hợp lệ: {d}")

    corpus = Corpus(Path(a.corpus), assets / "Viet74K.txt")
    fonts = find_fonts(assets)
    bases = build_items(corpus, a.n_base, a.control_frac, a.seed)

    # Mẫu đối chứng dùng lại đúng style của mẫu sinh đôi
    styles: dict[str, Style] = {}
    rows = []
    for b in bases:
        style_key = b.get("twin_of", b["base_id"])
        if style_key not in styles:
            r = random.Random(stable_int(a.seed, "style", style_key))
            fp = fonts[r.randrange(len(fonts))]
            styles[style_key] = Style(
                font_path=str(fp), font_size=r.randint(26, 38),
                align=r.choice(["left", "left", "center"]),
                ink=r.choice([(15, 15, 15), (30, 30, 70), (60, 35, 20), (0, 0, 0)]),
                margin=r.randint(24, 48), max_width=r.randint(700, 950),
                line_spacing=r.uniform(1.35, 1.6))
        st = styles[style_key]
        it: TextItem = b["item"]
        mask = render_mask(it.gt, st)
        for d in diffs:
            sid = f"{b['base_id']}-{d}"
            seed = stable_int(a.seed, "sample", sid)
            img, params = apply_difficulty(mask, st, d, seed)
            img_file = out / "images" / f"{sid}.png"
            img.save(img_file, optimize=False)
            rel = repo_relpath(img_file)
            start = len(it.prefix)
            rows.append({
                # --- hợp đồng ---
                "id": sid,
                "image_path": rel,
                "gt": it.gt,
                "plausible": it.plausible,
                "anomaly_type": it.anomaly_type,
                "difficulty": d,
                "is_control": b["is_control"],
                "seed": seed,
                # --- trường bổ sung ---
                "base_id": b["base_id"],
                "pair_id": b["pair_id"],
                "anomaly_gt": it.gt_span,
                "anomaly_plausible": it.plausible_span,
                "anomaly_start": start,
                "anomaly_end": start + len(it.gt_span),
                "frame_id": it.frame_id,
                "rule": it.rule,
                "font": Path(st.font_path).name,
                "font_size": st.font_size,
                "width": img.size[0],
                "height": img.size[1],
                "difficulty_params": params,
            })

    rows.sort(key=lambda x: x["id"])
    with open(out / "metadata.jsonl", "w", encoding="utf-8") as f:
        for r_ in rows:
            f.write(json.dumps(r_, ensure_ascii=False) + "\n")

    counts: dict = {}
    for r_ in rows:
        k = (r_["anomaly_type"], "control" if r_["is_control"] else "anomaly")
        counts[f"{k[0]}/{k[1]}"] = counts.get(f"{k[0]}/{k[1]}", 0) + 1
    manifest = {
        "generator_version": GENERATOR_VERSION,
        "args": vars(a),
        "n_images": len(rows),
        "n_base": len(bases),
        "counts": counts,
        "difficulties": diffs,
        "fonts": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in fonts},
        "wordlist_sha256": (hashlib.sha256((assets / "Viet74K.txt").read_bytes()).hexdigest()
                            if (assets / "Viet74K.txt").exists() else None),
        "python": platform.python_version(),
        "pillow": PIL_VERSION,
        "numpy": np.__version__,
        "seconds": round(time.time() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã sinh {len(rows)} ảnh từ {len(bases)} mẫu gốc vào {out} ({manifest['seconds']} s)")
    for k in sorted(counts):
        print(f"  {k:24s} {counts[k]}")


if __name__ == "__main__":
    main()
