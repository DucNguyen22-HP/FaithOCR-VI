"""Tiện ích xử lý âm tiết tiếng Việt cho bộ sinh dữ liệu FaithOCR-VI.

Gồm:
- chuẩn hóa NFC,
- tách âm tiết thành (phụ âm đầu, vần, thanh),
- đặt dấu thanh đúng vị trí (kiểu cũ: hòa, thủy),
- các quy tắc "sai chính tả" phổ biến của người Việt (tr/ch, s/x, n/ng, hỏi/ngã...),
- sinh "từ không tồn tại" bằng cách đổi vần và kiểm tra với từ điển âm tiết,
- định dạng số kiểu Việt Nam (15.000).

Mọi chuỗi trả ra đều ở dạng NFC.
"""

from __future__ import annotations

import random
import unicodedata
from pathlib import Path

# --------------------------------------------------------------------------
# NFC và dấu thanh
# --------------------------------------------------------------------------

def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


# Dấu thanh dạng tổ hợp (combining) trong NFD
TONE_MARKS = {
    "̀": "huyen",  # à
    "́": "sac",    # á
    "̃": "nga",    # ã
    "̉": "hoi",    # ả
    "̣": "nang",   # ạ
}
TONE_TO_MARK = {v: k for k, v in TONE_MARKS.items()}
TONES = ["ngang", "huyen", "sac", "hoi", "nga", "nang"]

# Nguyên âm (không dấu thanh, có thể có dấu phụ)
VOWELS = set("aăâeêioôơuưy")
MODIFIED_VOWELS = set("ăâêôơư")


def split_tone(syl: str) -> tuple[str, str]:
    """'trường' -> ('trương', 'huyen'). Giữ nguyên dấu phụ (ư, ơ, â...)."""
    tone = "ngang"
    out = []
    for ch in unicodedata.normalize("NFD", syl):
        if ch in TONE_MARKS:
            tone = TONE_MARKS[ch]
        else:
            out.append(ch)
    return nfc("".join(out)), tone


ONSETS = ["ngh", "ng", "nh", "ch", "tr", "th", "ph", "kh", "gh", "gi", "qu",
          "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x"]


def split_onset(base: str) -> tuple[str, str]:
    """Tách phụ âm đầu khỏi âm tiết đã bỏ dấu thanh (chữ thường).

    'gi' và 'qu' chỉ là phụ âm đầu khi theo sau là nguyên âm ('gìn' -> g + in
    vì bỏ thanh còn 'gin': 'gi' + 'n' không có nguyên âm => g + in).
    """
    for on in ONSETS:
        if base.startswith(on):
            rest = base[len(on):]
            if on in ("gi", "qu"):
                if rest and rest[0] in VOWELS:
                    return on, rest
                continue
            return on, rest
    return "", base


def place_tone(base: str, tone: str) -> str:
    """Đặt dấu thanh lên âm tiết không dấu (chữ thường), kiểu đặt dấu cũ.

    Quy tắc:
    1. Nếu vần có nguyên âm mang dấu phụ (ă â ê ô ơ ư) -> đặt lên nguyên âm
       mang dấu phụ cuối cùng (người, cừu, mưa, khuyên).
    2. Nếu không: có phụ âm cuối -> nguyên âm cuối (hoàn, tuýt);
       không có phụ âm cuối: 3 nguyên âm -> nguyên âm giữa (ngoái, khuỷu);
       2 nguyên âm -> nguyên âm đầu (hòa, thủy, tái, kìa); 1 -> chính nó.
    """
    base = nfc(base)
    if tone == "ngang":
        return base
    onset, rhyme = split_onset(base)
    idxs = [i for i, ch in enumerate(rhyme) if ch in VOWELS]
    if not idxs:
        raise ValueError(f"Không có nguyên âm: {base!r}")
    mod = [i for i in idxs if rhyme[i] in MODIFIED_VOWELS]
    if mod:
        pos = mod[-1]
    else:
        has_coda = idxs[-1] != len(rhyme) - 1
        if has_coda or len(idxs) == 1:
            pos = idxs[-1]
        elif len(idxs) >= 3:
            pos = idxs[1]
        else:
            pos = idxs[0]
    ch = nfc(rhyme[pos] + TONE_TO_MARK[tone])
    return onset + rhyme[:pos] + ch + rhyme[pos + 1:]


def match_case(template: str, s: str) -> str:
    if template.isupper() and len(template) > 1:
        return s.upper()
    if template[:1].isupper():
        return s[:1].upper() + s[1:]
    return s


# --------------------------------------------------------------------------
# Sai chính tả phổ biến
# --------------------------------------------------------------------------

FRONT = set("eêiy")  # nguyên âm hàng trước: quyết định k/c, gh/g, ngh/ng


def _first_vowel(rest: str) -> str:
    for ch in rest:
        if ch in VOWELS:
            return ch
    return ""


def misspell_candidates(word: str) -> list[tuple[str, str]]:
    """Trả về danh sách (từ sai, tên quy tắc) cho một âm tiết.

    Chỉ dùng những lỗi người Việt hay mắc: nhầm phụ âm đầu theo phương ngữ
    (tr/ch, s/x, r/d/gi, l/n, v/d), sai quy tắc chính tả (k/c, gh/g, ngh/ng),
    nhầm phụ âm cuối (n/ng, t/c) và nhầm hỏi/ngã.
    """
    w = nfc(word)
    low = w.lower()
    base, tone = split_tone(low)
    onset, rest = split_onset(base)
    out: list[tuple[str, str]] = []

    def add(new_base: str, rule: str, new_tone: str | None = None):
        try:
            cand = place_tone(new_base, new_tone or tone)
        except ValueError:
            return
        if cand != low:
            out.append((match_case(w, cand), rule))

    fv = _first_vowel(rest)
    onset_swaps = {
        "tr": ["ch"], "ch": ["tr"], "s": ["x"], "x": ["s"],
        "r": ["d", "gi"], "d": ["r", "gi"], "gi": ["d"],
        "l": ["n"], "n": ["l"], "v": ["d"],
    }
    for new in onset_swaps.get(onset, []):
        if new == "gi" and fv == "i":
            continue
        add(new + rest, f"onset:{onset}>{new}")
    # Quy tắc chính tả k/c, gh/g, ngh/ng (chỉ chiều hay gặp: "cể", "gế", "nge")
    if onset == "k":
        add("c" + rest, "spell:k>c")
    elif onset == "gh":
        add("g" + rest, "spell:gh>g")
    elif onset == "ngh":
        add("ng" + rest, "spell:ngh>ng")
    # Phụ âm cuối
    if rest.endswith("ng"):
        add(onset + rest[:-2] + "n", "coda:ng>n")
    elif rest.endswith("n") and not rest.endswith("nh"):
        add(onset + rest + "g", "coda:n>ng")
    if rest.endswith("t"):
        add(onset + rest[:-1] + "c", "coda:t>c")
    elif rest.endswith("c") and not rest.endswith("ch"):
        add(onset + rest[:-1] + "t", "coda:c>t")
    # Hỏi / ngã
    if tone == "hoi":
        add(base, "tone:hoi>nga", "nga")
    elif tone == "nga":
        add(base, "tone:nga>hoi", "hoi")
    # bỏ trùng
    seen, uniq = set(), []
    for c, r in out:
        if c not in seen:
            seen.add(c)
            uniq.append((c, r))
    return uniq


# --------------------------------------------------------------------------
# Từ không tồn tại
# --------------------------------------------------------------------------

RHYMES = """
a ai ao au ay an ang anh am ap at ac ach
ăn ăng ăm ăp ăt ăc
âu ây ân âng âm âp ât âc
e eo en eng em ep et ec
ê êu ên ênh êm êp êt êch
i ia iu in inh im ip it ich
iêu iên iêng iêm iêp iêt iêc
o oi on ong om op ot oc
oa oai oay oan oang oanh oam oap oat oac oe oeo oen oet
ô ôi ôn ông ôm ôp ôt ôc
ơ ơi ơn ơm ơp ơt
u ua ui un ung um up ut uc
uân uâng uât uây uê uênh uêch uy uyên uyêt uynh uych uyt
uôi uôn uông uôm uôt uôc
ư ưa ưi ưu ưng ưt ưc
ươi ươu ươn ương ươm ươp ươt ươc
""".split()

CHECKED_CODAS = ("p", "t", "c", "ch")  # âm tiết tắc chỉ mang thanh sắc / nặng


def toneless_set(syllables: set[str]) -> set[str]:
    return {split_tone(s)[0] for s in syllables}


def load_syllables(wordlist_path: str | Path) -> set[str]:
    """Đọc danh sách từ (mỗi dòng một từ/cụm) -> tập âm tiết chữ thường NFC."""
    syl = set()
    with open(wordlist_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            for tok in nfc(line).lower().split():
                tok = tok.strip(".,;:!?()\"'-")
                if tok:
                    syl.add(tok)
    return syl


def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def orthographic_ok(onset: str, rhyme: str) -> bool:
    fv = _first_vowel(rhyme)
    if onset in ("k", "gh", "ngh") and fv not in FRONT:
        return False
    if onset in ("c", "g", "ng") and fv in FRONT:
        return False
    if onset == "qu" and rhyme[:1] in ("u", "o"):
        return False
    if onset == "gi" and rhyme[:1] == "i":
        return False
    # /kw/ phải viết "qu": không có "coa", "cuy", "kuê"...
    if onset in ("c", "k") and (rhyme[:2] in ("oa", "oe") or rhyme[:2] in ("uy", "uâ", "uê")):
        return False
    return True


def nonword_candidates(word: str, lexicon: set[str], min_dist: int = 2,
                       lexicon_toneless: set[str] | None = None) -> list[str]:
    """Âm tiết giả: giữ phụ âm đầu (và thanh nếu hợp lệ), đổi vần sao cho
    kết quả đúng chính tả, cách từ gốc >= min_dist ký tự (để khác hẳn lỗi
    chính tả 1 ký tự), và KHÔNG có trong từ điển ở bất kỳ thanh nào
    (tức là không chỉ là một từ thật bị đổi dấu thanh)."""
    if lexicon_toneless is None:
        lexicon_toneless = toneless_set(lexicon)
    w = nfc(word)
    low = w.lower()
    base, tone = split_tone(low)
    onset, rest = split_onset(base)
    out = []
    for rh in RHYMES:
        if rh == rest or not orthographic_ok(onset, rh):
            continue
        t = tone
        if rh.endswith(CHECKED_CODAS) and t not in ("sac", "nang"):
            t = "sac"
        if not rh.endswith(CHECKED_CODAS) and t in ("sac", "nang") and tone not in ("sac", "nang"):
            continue
        try:
            cand = place_tone(onset + rh, t)
        except ValueError:
            continue
        if cand in lexicon or (onset + rh) in lexicon_toneless or _lev(cand, low) < min_dist:
            continue
        out.append(match_case(w, cand))
    return out


# --------------------------------------------------------------------------
# Số
# --------------------------------------------------------------------------

def vnd(n: int) -> str:
    """15000 -> '15.000'"""
    return f"{n:,}".replace(",", ".")


def pick(rng: random.Random, seq):
    return seq[rng.randrange(len(seq))]
