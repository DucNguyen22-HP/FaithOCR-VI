"""Test cho data/render_single.py.  Chạy:  pytest data/tests -q"""

import sys
from pathlib import Path

import pytest
from PIL import Image

DATA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DATA))
import render_single as R  # noqa: E402

TEXT = "Một năm có 13 tháng."


@pytest.mark.parametrize("d", R.DIFFICULTIES)
def test_every_difficulty_returns_rgb_image(d):
    img = R.render_single(TEXT, d)
    assert isinstance(img, Image.Image) and img.mode == "RGB"
    assert img.width > 100 and img.height > 30


def test_deterministic_for_same_text():
    a = R.render_single(TEXT, "noisy")
    b = R.render_single(TEXT, "noisy")
    assert a.tobytes() == b.tobytes()


def test_seed_changes_style():
    _, i1 = R.render_single(TEXT, "clean", seed=1, return_info=True)
    _, i2 = R.render_single(TEXT, "clean", seed=2, return_info=True)
    assert (i1["font"], i1["font_size"]) != (i2["font"], i2["font_size"])


def test_render_all_same_layout():
    imgs = R.render_all(TEXT)
    assert set(imgs) == set(R.DIFFICULTIES)
    # mọi mức trừ skew (xoay, expand=True) giữ nguyên kích thước bố cục
    sizes = {d: im.size for d, im in imgs.items() if d != "skew"}
    assert len(set(sizes.values())) == 1


def test_info_and_multiline():
    img, info = R.render_single("Dòng 1\nDòng 2", "clean", return_info=True)
    one = R.render_single("Dòng 1", "clean", seed=info["seed"])
    assert img.height > one.height
    assert info["width"] == img.width and info["difficulty"] == "clean"


@pytest.mark.parametrize("bad", ["", "   ", "x" * (R.MAX_CHARS + 1)])
def test_rejects_bad_text(bad):
    with pytest.raises(ValueError):
        R.render_single(bad)


def test_rejects_bad_difficulty_and_font():
    with pytest.raises(ValueError):
        R.render_single(TEXT, "foggy")
    with pytest.raises(ValueError):
        R.render_single(TEXT, font="KhongCo.ttf")


def test_cli(tmp_path):
    out = tmp_path / "x.png"
    R.main([TEXT, "-d", "blur", "--out", str(out)])
    assert Image.open(out).size[0] > 100
