import shutil
import subprocess

import pytest

from monovid.align import match_words, read_textgrid_words
from monovid.images import _wikimedia_ok
from monovid.parser import parse_script
from monovid.render import cos_interp, pose
from monovid.timeline import build_timeline, fill_missing


def test_parser_topics_and_paragraphs():
    ps = parse_script("this is a test / when I talk about [dogs] do you see dogs // new paragraph here")
    assert ps.words[:4] == ["this", "is", "a", "test"]
    assert "[" not in ps.clean_text
    q = [(s.query, s.paragraph) for s in ps.spans]
    assert q == [("this is a test", 0), ("dogs", 0), ("new paragraph here", 1)]


def test_multiple_brackets_split_line():
    ps = parse_script("see [cats] and then [the Great Wall of China] today")
    assert [s.query for s in ps.spans] == ["cats", "the Great Wall of China"]
    assert ps.spans[0].start_word == 0 and ps.spans[1].end_word == len(ps.words)


def test_blank_line_is_paragraph_break():
    ps = parse_script("one two\n\nthree four")
    assert [s.paragraph for s in ps.spans] == [0, 1]


def test_fill_missing():
    out = fill_missing([(0, 1), None, None, (3, 4), None], 6.0)
    assert out[1] == (1.0, 2.0) and out[2] == (2.0, 3.0)
    assert out[4] == (4.0, 6.0)


def test_timeline_contiguous():
    ps = parse_script("a b / [c] d / e f")
    wt = [(i, i + 1) for i in range(len(ps.words))]
    segs = build_timeline(ps, wt, 6.0, lambda q: None)
    assert segs[0].start == 0 and segs[-1].end == 6.0
    assert all(a.end == b.start for a, b in zip(segs, segs[1:]))


def test_easing_and_pose():
    assert cos_interp(0) == 0 and cos_interp(1) == 1 and abs(cos_interp(.5) - .5) < 1e-9
    assert pose(0) == (0.0, 1.0, 1.0)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg missing")
def test_end_to_end_offline(tmp_path):
    from monovid import build_video
    from monovid.render import RenderConfig
    audio = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=300:duration=4",
                    str(audio)], check=True)
    out = build_video("one two [cats] three / four five // six seven", audio, tmp_path / "o.mp4",
                      provider=None, aligner="even", cache_dir=tmp_path / "c",
                      render=RenderConfig(width=320, height=180, fps=10), verbose=False)
    assert out.exists() and out.stat().st_size > 1000


TG = """File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 2
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 2
        intervals: size = 3
        intervals [1]:
            xmin = 0.0
            xmax = 0.5
            text = "hello"
        intervals [2]:
            xmin = 0.5
            xmax = 0.9
            text = ""
        intervals [3]:
            xmin = 0.9
            xmax = 1.6
            text = "world"
    item [2]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0
        xmax = 2
        intervals: size = 1
        intervals [1]:
            xmin = 0.0
            xmax = 2.0
            text = "HH"
"""


def test_textgrid_and_matching():
    iv = read_textgrid_words(TG)
    assert [(a, b, t) for a, b, t in iv] == [(0.0, 0.5, "hello"), (0.5, 0.9, ""), (0.9, 1.6, "world")]
    hyp = [t for _, _, t in iv if t]
    ht = [(a, b) for a, b, t in iv if t]
    # "Hello," "big" "World!" -> 'big' is unaligned (None)
    assert match_words(["Hello,", "big", "World!"], hyp, ht) == [(0.0, 0.5), None, (0.9, 1.6)]


def test_wikimedia_license_filter():
    assert _wikimedia_ok("CC0", "pd") and _wikimedia_ok("Public domain", "pd")
    assert not _wikimedia_ok("CC BY-SA 4.0", "pd") and _wikimedia_ok("CC BY-SA 4.0", "attribution")
    assert not _wikimedia_ok("CC BY-NC 2.0", "attribution")
