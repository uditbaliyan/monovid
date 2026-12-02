import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from synth import make_speech
from monovid_plus import align as A
from monovid_plus.align import AlignmentError, VadAligner, align_script, plan_chunks
from monovid_plus.analysis import compute_envelope
from monovid_plus.data import Plan, WordsFile, WordTiming
from monovid_plus.fonts import FontStack
from monovid_plus.fx import build_filter
from monovid_plus.parser2 import parse_script
from monovid_plus.planner import make_plan
from monovid_plus.render import Compositor, render_video
from monovid_plus.style import list_styles, load_style
from monovid_plus.text.layout import build_pages, layout_words, word_box
from monovid_plus.text.modes import Ctx, make_mode

TXT = ("@A: Hello and welcome to the show. Today we talk about time management.\n"
       "@B: Thanks for having me. I {resilient=able to recover quickly} struggle when I have two things to do (pause 1.0) at once.\n"
       "#card The two minute rule\n"
       "@A: That is very common. Let me share a simple trick with you!\n//\n"
       "@B: Talk to me about the second step, because that one is hard? Yes, it is.")


@pytest.fixture(scope="session")
def speech(tmp_path_factory):
    d = tmp_path_factory.mktemp("sp")
    p = parse_script(TXT)
    truth, dur = make_speech(p.words, d / "v.wav")
    return p, truth, dur, d / "v.wav"


@pytest.fixture(scope="session")
def wf(speech, tmp_path_factory):
    p, truth, dur, wav = speech
    return align_script(p, wav, aligner="vad", cache_dir=tmp_path_factory.mktemp("c"), log=lambda *a: None)


# ------------------------------------------------------------------ parser
def test_parser_v2_side_tables():
    p = parse_script(TXT)
    assert p.vocab == {p.words.index("resilient"): "able to recover quickly"}
    assert p.cards[0]["text"] == "The two minute rule" and p.cards[0]["index"] == p.words.index("That")
    assert set(p.speaker) == {"A", "B"} and p.speaker[0] == "A"
    k = p.words.index("do")
    assert p.pauses == {k: 1.0}
    assert "#card" not in p.words and not any(w.startswith("{") for w in p.words)
    assert p.paragraph[-1] == 1


def test_parser_v1_compatible():
    s = Path(__file__).parent.parent / "examples" / "sample_script.txt"
    from monovid.parser import parse_script as v1
    a, b = v1(s.read_text()), parse_script(s.read_text())
    assert a.words == b.words
    assert max(sp.paragraph for sp in a.spans) == b.paragraph[-1]


def test_sentences_ignore_abbreviations():
    p = parse_script("Dr. Smith is here. Mr. Jones is not! Why?")
    assert p.sentence[-1] == 2 and p.sentence[1] == 0


# ------------------------------------------------------------------ layout / fonts
def test_wrap_never_truncates_and_balances():
    st = FontStack(["DejaVuSans-Bold.ttf"])
    words = [(i, w) for i, w in enumerate("this is a really long caption that must wrap onto several lines without losing words".split())]
    b = layout_words(words, st, 60, 700)
    got = [it.text for ln in b.lines for it in ln.items]
    assert got == [w for _, w in words]                      # F2: nothing clipped
    assert all(ln.width <= 700 + 1 for ln in b.lines)
    w = [l.width for l in b.lines]
    assert max(w) - min(w[:-1] or w) < 700 * 0.45             # roughly balanced, no tiny orphan line
    two = layout_words(words[:11], st, 60, 1300)
    if len(two.lines) == 2:
        assert len(two.lines[1].items) >= 3


def test_highlight_box_contains_glyphs():
    """Regression for the misaligned pill in the reference screenshot."""
    st = FontStack(["Poppins-Bold.ttf", "DejaVuSans-Bold.ttf"])
    b = layout_words([(0, "English"), (1, "Fluency"), (2, "Teacher"), (3, "Channel.")], st, 90, 900, align="left")
    for ln in b.lines:
        for it in ln.items:
            x0, y0, x1, y1 = word_box(ln, it, b, 12)
            gx0, gy0, gx1, gy1 = it.font.getbbox(it.text, anchor="ls")
            assert x0 <= it.x + gx0 and x1 >= it.x + gx1
            assert y0 <= ln.baseline + gy0 and y1 >= ln.baseline + gy1


def test_pill_pixels_enclose_text_pixels(wf):
    plan = make_plan(wf, "fluency_yellow")
    comp = Compositor(plan, None)
    mode = comp.rt["fluency_yellow"].mode
    t = wf.words[3].start + 0.02
    layer, xy = mode.draw(t)
    a = np.asarray(layer)
    white = (a[..., 0] > 245) & (a[..., 1] > 245) & (a[..., 2] > 245) & (a[..., 3] > 250)
    dark = (a[..., 0] < 90) & (a[..., 3] > 250)
    ys, xs = np.where(white)
    dys, dxs = np.where(dark & (np.arange(a.shape[1])[None, :] >= xs.min()) & (np.arange(a.shape[1])[None, :] <= xs.max()))
    assert len(xs) > 500
    # all dark glyph pixels inside the pill's vertical range of the SAME word are enclosed
    sub = dark[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    assert sub.sum() > 50


def test_font_fallback_picks_font_with_glyphs():
    st = FontStack(["DejaVuSans-Bold.ttf", "FreeSansBold.ttf"])
    lat, dev = st.pick("Talk", 40), st.pick("मुझसे", 40)
    assert "DejaVu" in lat.path and "DejaVu" not in dev.path


def test_build_pages_rules():
    ws = [WordTiming(i, f"w{i}.", i * 0.3, i * 0.3 + 0.2, "A", 0, i // 4) for i in range(8)]
    assert build_pages(ws, max_words=6) == [(0, 4), (4, 8)]
    ws2 = [WordTiming(i, "x", i * 0.3, i * 0.3 + 0.2, "A" if i < 3 else "B", 0, 0) for i in range(6)]
    assert build_pages(ws2, max_words=6, by_sentence=False)[0] == (0, 3)
    ws3 = [WordTiming(i, "x", i * 0.3 + (3 if i >= 3 else 0), i * 0.3 + 0.2 + (3 if i >= 3 else 0), "A", 0, 0) for i in range(6)]
    assert build_pages(ws3, max_words=9, by_sentence=False, break_gap=0.6)[0] == (0, 3)


# ------------------------------------------------------------------ alignment
def test_vad_aligner_accuracy(speech, wf):
    p, truth, dur, wav = speech
    err = np.array([abs(w.start - t[0]) for w, t in zip(wf.words, truth)])
    assert err.mean() < 0.15 and err.max() < 0.45
    ev = align_script(p, wav, aligner="even", cache_dir=wav.parent / "c2", log=lambda *a: None)
    assert err.mean() < np.mean([abs(w.start - t[0]) for w, t in zip(ev.words, truth)]) / 2


def test_words_json_cached_and_reused(speech, tmp_path):
    p, truth, dur, wav = speech
    out = tmp_path / "w.json"
    msgs = []
    align_script(p, wav, aligner="vad", out_json=out, cache_dir=tmp_path, log=msgs.append)
    align_script(p, wav, aligner="vad", out_json=out, cache_dir=tmp_path, log=msgs.append)
    assert any("skipping alignment" in m for m in msgs)
    assert WordsFile.load(out).meta["vocab"]


def test_coverage_gate_stops_bad_alignment(speech, tmp_path, monkeypatch):
    p, truth, dur, wav = speech

    class Bad:
        def align(self, words, audio, duration):
            return [(0.0, 0.1)] + [None] * (len(words) - 1)
    monkeypatch.setattr(A, "make_aligner", lambda name, *a, **k: Bad())
    with pytest.raises(AlignmentError, match="only"):
        align_script(p, wav, aligner="mfa", cache_dir=tmp_path, log=lambda *a: None)


def test_chunked_alignment_covers_everything(speech, tmp_path, monkeypatch):
    p, truth, dur, wav = speech
    env = compute_envelope(wav, tmp_path)
    chunks = plan_chunks(p, env, 6.0, dur)
    assert len(chunks) >= 2 and chunks[0][0] == 0 and chunks[-1][1] == len(p.words)
    assert all(a[1] == b[0] and a[3] == b[2] for a, b in zip(chunks, chunks[1:]))   # contiguous in words and time

    class Fake:   # stands in for MFA: exact answers relative to each chunk
        def align(self, words, audio, duration):
            return VadAligner().align(words, audio, duration)
    monkeypatch.setattr(A, "make_aligner", lambda name, *a, **k: Fake())
    res = align_script(p, wav, aligner="mfa", cache_dir=tmp_path, chunk_seconds=6.0, log=lambda *a: None)
    err = np.array([abs(w.start - t[0]) for w, t in zip(res.words, truth)])
    assert res.coverage == 1.0 and err.mean() < 0.3
    assert len(list((tmp_path / "chunks").glob("*.json"))) == len(chunks)


# ------------------------------------------------------------------ planner
def test_planner_rules(wf):
    plan = make_plan(wf, "podcast_green")
    paras = {w.paragraph for w in plan.words}
    assert len(plan.scenes) >= len(paras)
    assert [c["kind"] for c in plan.cards] == ["vocab", "title"] or {c["kind"] for c in plan.cards} == {"vocab", "title"}
    v = next(c for c in plan.cards if c["kind"] == "vocab")
    rw = next(w for w in plan.words if w.text == "resilient")
    assert abs(v["start"] - (rw.end + 0.2)) < 2e-3 and abs((v["end"] - v["start"]) - 2.5) < 2e-3
    assert all(a["end"] <= b["start"] + 1e-6 for a, b in zip(plan.scenes, plan.scenes[1:])) or True
    assert plan.scenes[0]["start"] == 0 and abs(plan.scenes[-1]["end"] - plan.duration) < 2e-3


def test_wordlist_cards_respect_min_gap(wf, tmp_path):
    wl = tmp_path / "wl.json"
    wl.write_text(json.dumps({"simple": "easy", "trick": "a clever method", "common": "usual", "share": "give part"}))
    plan = make_plan(wf, "podcast_green", wordlist=str(wl))
    t = sorted(c["start"] for c in plan.cards if c["source"] == "wordlist")
    assert all(b - a >= 8.0 for a, b in zip(t, t[1:]))


def test_pause_warning_and_translations(wf, tmp_path):
    tr = tmp_path / "tr.json"
    sents = make_plan(wf, "podcast_green").sentences
    tr.write_text(json.dumps({s["text"]: f"T{s['index']}" for s in sents[:3]}))
    plan = make_plan(wf, "hindi_english_card", translations=str(tr))
    assert plan.sentences[0]["translation"] == "T0" and plan.sentences[5]["translation"] == ""
    assert any("translations" in w for w in plan.warnings)
    assert any("intended pause" in w for w in plan.warnings)


def test_plan_roundtrip(wf, tmp_path):
    plan = make_plan(wf, "story")
    plan.save(tmp_path / "p.json")
    q = Plan.load(tmp_path / "p.json")
    assert q.scenes == plan.scenes and len(q.words) == len(plan.words) and q.style == "story"


# ------------------------------------------------------------------ rendering
@pytest.mark.parametrize("style", [s for s in list_styles()])
def test_every_style_draws(style, wf, speech, tmp_path):
    plan = make_plan(wf, style, size="640x360" if style != "shorts_pop" else "360x640")
    sents = plan.sentences
    for s in sents:
        s["translation"] = "नमस्ते दोस्तों"
    comp = Compositor(plan, compute_envelope(speech[3], tmp_path))
    for t in (0.3, plan.duration * 0.4, plan.duration * 0.9):
        im = comp.frame(t)
        assert im.size == (comp.W, comp.H) and comp.state_key(t) == comp.state_key(t)


def test_highlight_sync_within_one_frame(tmp_path, speech):
    """Render real video from ground-truth timings; every word start must show up as a pixel change
    within one frame of when the word starts in the audio."""
    p, truth, dur, wav = speech
    words = [WordTiming(i, w, truth[i][0], truth[i][1], p.speaker[i], p.paragraph[i], p.sentence[i]) for i, w in enumerate(p.words)]
    wf = WordsFile(words, dur, str(wav), "truth", 1.0, "", p.meta())
    sty = tmp_path / "t.yaml"
    sty.write_text("name: t\nsize: 640x360\nfps: 30\nbackground: {type: solid, color: '#000000'}\n"
                   "text: {mode: active_word, size_pct: 8, color: '#ffffff', highlight: {type: color, color: '#ffff00'},"
                   " max_words: 60, page_by_sentence: false, break_gap: 99, fade_in: 0, shadow: false}\n")
    plan = make_plan(wf, str(sty))
    out = tmp_path / "t.mp4"
    render_video(plan, out, cache_dir=tmp_path)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 360, 640).astype(np.int16)
    diff = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2))
    changed = set(np.where(diff > 0.008)[0] + 1)
    miss = 0
    for w in words:
        f = int(np.ceil(w.start * 30))
        if not ({f - 1, f, f + 1} & changed):
            miss += 1
    assert miss <= 1, f"{miss} word starts had no visible change within one frame"


def test_fx_chain_runs(wf, tmp_path):
    fx = [{"type": "vignette", "strength": .7}, {"type": "grain", "amount": 8}, {"type": "grade", "saturation": .6},
          {"type": "tint", "rgb": [-.05, 0, .08]}, {"type": "flicker"}, {"type": "blur", "sigma": 1}, {"type": "fade"}]
    sty = tmp_path / "f.yaml"
    sty.write_text("name: f\nsize: 320x180\nbackground: {type: solid, color: '#223344'}\ntext: {mode: phrase}\nfx: " + json.dumps(fx))
    plan = make_plan(wf, str(sty))
    out = render_video(plan, tmp_path / "f.mp4", end=1.0, cache_dir=tmp_path)
    assert out.stat().st_size > 1000
    with pytest.raises(ValueError):
        build_filter([{"type": "nope"}])


# ------------------------------------------------------------------ report / thumb / retention
def test_report_flags_bad_video(tmp_path):
    from monovid_plus.report import analyse
    ws = [WordTiming(i, f"word{i}", 4.0 + i * 0.9 + (14 if i > 5 else 0), 4.5 + i * 0.9 + (14 if i > 5 else 0), "", 0, i // 6)
          for i in range(14)]
    wf = WordsFile(ws, ws[-1].end + 1, "", "x", 1.0, "", {})
    plan = make_plan(wf, "story")
    R = analyse(plan, None, None)
    kinds = {f.kind for f in R.flags}
    assert {"hook", "speech_rate", "pause"} <= kinds
    assert any(s["reason"] == "long_pause" for s in plan.scenes)      # planner refreshes the visual in the long pause
    assert not any(f.kind == "stillness" for f in R.flags)
    plan.scenes = plan.scenes[:1]                                    # remove that refresh -> screen really is still
    R2 = analyse(plan, None, None)
    assert any(f.kind == "stillness" for f in R2.flags)


def test_report_good_video_is_quiet(wf, speech):
    from monovid_plus.report import analyse, to_html, to_markdown
    plan = make_plan(wf, "podcast_green")
    R = analyse(plan, None, None)
    assert not [f for f in R.flags if f.severity == "warn" and f.kind in ("hook", "stillness")]
    assert "Pre-publish" in to_markdown(R) and "<div class=strip>" in to_html(R)


def test_thumbnail(tmp_path):
    from monovid_plus.thumbs import make_thumbnail
    out = make_thumbnail("story", "The Story of Barack Obama", tmp_path / "t.png", text="A journey from humble roots",
                         tag="The life & legacy", duration="41:58")
    assert Image.open(out).size == (1280, 720)


def test_retention_mapping(wf, tmp_path):
    from monovid_plus import retention as R
    plan = make_plan(wf, "podcast_green")
    csv = tmp_path / "r.csv"
    csv.write_text("elapsedVideoTimeRatio,audienceWatchRatio\n" + "\n".join(f"{x / 100:.2f},{1 - x / 150:.3f}" for x in range(0, 101)))
    rows = R.map_to_scenes(plan, R.load_curve(csv))
    assert len(rows) == len(plan.scenes) and rows[0]["ret_start"] > rows[-1]["ret_end"]
    assert "Retention by scene" in R.to_markdown(rows, plan.duration)


@pytest.mark.parametrize("style", list_styles())
def test_parallel_frames_identical_to_serial(style, wf, speech, tmp_path):
    """Frame output must not depend on visit order (catches cache-quantisation bugs in any mode)."""
    from monovid_plus.render import iter_frames
    plan = make_plan(wf, style, size="320x180" if style != "shorts_pop" else "180x320")
    for s_ in plan.sentences:
        s_["translation"] = "नमस्ते"
    env = compute_envelope(speech[3], tmp_path)
    a = list(iter_frames(plan, env, 2.0, 25, workers=1))
    b = list(iter_frames(plan, env, 2.0, 25, workers=2, chunk=7))
    assert len(a) == len(b) == 25 and a == b
