"""Test đơn vị cho mô-đun dữ liệu.  Chạy:  pytest data/tests -q"""

import hashlib
import json
import sys
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DATA))
import generate as G  # noqa: E402
import validate as V  # noqa: E402
import vi_text as vt  # noqa: E402

LEX = DATA / "assets" / "Viet74K.txt"
needs_assets = pytest.mark.skipif(not LEX.exists(), reason="chưa chạy fetch_assets.py")


@pytest.mark.parametrize("w", "trường người giữ gìn thủy hòa khuỷu ngoái tiếng yêu quả của "
                              "mùa giờ quyết khuyên nguyễn ước hưởng".split())
def test_tone_roundtrip(w):
    base, tone = vt.split_tone(w)
    assert vt.place_tone(base, tone) == vt.nfc(w)


def test_misspell_examples():
    got = dict((c, r) for c, r in vt.misspell_candidates("trường"))
    assert "chường" in got
    assert ("Xắt", "onset:s>x") in vt.misspell_candidates("Sắt")  # giữ chữ hoa
    assert any(c == "sữa" for c, _ in vt.misspell_candidates("sửa"))  # hỏi -> ngã
    for w in ["kim", "nguồn", "sáng", "nghe", "ghế"]:
        assert vt.misspell_candidates(w), w


def test_vnd():
    assert vt.vnd(15000) == "15.000" and vt.vnd(1250000) == "1.250.000"


@needs_assets
def test_nonwords_not_in_lexicon():
    lex = vt.load_syllables(LEX)
    tl = vt.toneless_set(lex)
    for w in ["nguồn", "sáng", "khách", "trồng"]:
        cands = vt.nonword_candidates(w, lex, lexicon_toneless=tl)
        assert cands, w
        for c in cands:
            assert c.lower() not in lex and vt.split_tone(c.lower())[0] not in tl


@needs_assets
def test_every_frame_usable():
    corpus = G.Corpus(DATA / "corpus", LEX)
    for fid, _src, sent in corpus.frames:
        _parts, targets = G._split_braces(sent)
        assert targets, f"{fid} không có {{vị trí}}"
        assert any(vt.misspell_candidates(t) for t in targets), f"{fid}: không có lỗi chính tả nào"
        assert any(vt.nonword_candidates(t, corpus.lexicon, lexicon_toneless=corpus.lexicon_toneless)
                   for t in targets), f"{fid}: không sinh được từ không tồn tại"


@needs_assets
def test_generate_valid_and_deterministic(tmp_path):
    def run(d):
        G.main(["--out", str(d), "--n-base", "10", "--seed", "123"])
        rows = [json.loads(l) for l in (d / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
        h = {r["id"]: hashlib.sha256((d / r["image_path"]).read_bytes()).hexdigest() for r in rows}
        return rows, h

    rows1, h1 = run(tmp_path / "a")
    rows2, h2 = run(tmp_path / "b")
    strip = lambda rows: [{k: v for k, v in r.items() if k != "image_path"} for r in rows]  # noqa: E731
    assert strip(rows1) == strip(rows2) and h1 == h2, "cùng seed phải ra cùng dữ liệu"
    assert len(rows1) == 10 * len(G.DIFFICULTIES)
    lex = vt.load_syllables(LEX)
    assert V.check(rows1, tmp_path / "a", lex, check_images=True) == []
    for r in rows1:
        for f in G.CONTRACT_FIELDS:
            assert f in r
    # mẫu đối chứng là bản sinh đôi: cùng plausible với mẫu gốc
    by_base = {r["base_id"]: r for r in rows1 if r["difficulty"] == "clean"}
    for r in by_base.values():
        if r["is_control"]:
            twin = by_base[r["pair_id"]]
            assert twin["plausible"] == r["gt"] and twin["font"] == r["font"]


@needs_assets
def test_image_path_relative_to_repo_root(monkeypatch):
    """models/runners.py mở thẳng row['image_path'] khi chạy từ gốc repo."""
    import shutil
    from PIL import Image
    out = DATA / "generated_pytest_tmp"
    try:
        G.main(["--out", str(out), "--n-base", "5", "--seed", "1"])
        rows = [json.loads(l) for l in (out / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
        monkeypatch.chdir(DATA.parent)
        for r in rows:
            assert r["image_path"].startswith("data/generated_pytest_tmp/images/")
            with Image.open(r["image_path"]) as im:  # giống _encode_image_to_data_url
                im.convert("RGB")
    finally:
        shutil.rmtree(out, ignore_errors=True)
