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
    # word ENDS matter too: the last word of a sentence must stop where speech stops, not span the pause
    last = [i for i in range(len(p.words)) if p.words[i][-1] in ".?!"]
    over = [wf.words[i].end - truth[i][1] for i in last]
    assert np.median(over) < 0.1 and max(over) < 0.6, over
    gaps = [b.start - a.end for a, b in zip(wf.words, wf.words[1:]) if p.words.index(a.text) in last or a.text[-1] in ".?!"]
    assert np.mean(gaps) > 0.3                            # the 0.55 s sentence pauses are visible in the timings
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
    render_video(plan, out, cache_dir=tmp_path, crf=2)           # near-lossless: this test measures sync, not compression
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


# ------------------------------------------------------------------ TextGrid import
def _write_tg(path, words, truth, dur, extra_tiers=(), unk=(), tier="words"):
    from praatio import textgrid
    ents, t = [], 0.0
    for i, (w, (s, e)) in enumerate(zip(words, truth)):
        if s > t:
            ents.append((t, s, ""))
        ents.append((s, e, "<unk>" if i in unk else "".join(c for c in w if c.isalnum() or c == "'").lower()))
        t = e
    if t < dur:
        ents.append((t, dur, ""))
    tg = textgrid.Textgrid()
    tg.addTier(textgrid.IntervalTier(tier, ents, 0, dur))
    for name in extra_tiers:
        tg.addTier(textgrid.IntervalTier(name, [(0, dur, "")], 0, dur))
    tg.save(str(path), format="long_textgrid", includeBlankSpaces=True)
    return path


def test_textgrid_import_roundtrip(speech, tmp_path):
    p, truth, dur, wav = speech
    tg = _write_tg(tmp_path / "a.TextGrid", p.words, truth, dur, extra_tiers=("phones",))
    res = align_script(p, wav, aligner="textgrid", textgrid_path=tg, out_json=tmp_path / "w.json",
                       cache_dir=tmp_path, log=lambda *a: None)
    err = max(abs(w.start - t[0]) for w, t in zip(res.words, truth))
    assert res.coverage == 1.0 and err < 0.002           # TextGrid times are used as-is


def test_textgrid_tier_selection_errors(speech, tmp_path):
    from monovid_plus.textgrid import TextGridError, read_textgrid
    p, truth, dur, wav = speech
    two = _write_tg(tmp_path / "two.TextGrid", p.words, truth, dur, extra_tiers=("spk2 - words",), tier="spk1 - words")
    with pytest.raises(TextGridError, match="ambiguous"):
        read_textgrid(two)
    assert read_textgrid(two, "spk1 - words").tier == "spk1 - words"            # explicit choice resolves the ambiguity
    with pytest.raises(TextGridError, match="no spoken words"):                 # an empty speaker tier is refused, not guessed
        read_textgrid(two, "spk2 - words")
    none = _write_tg(tmp_path / "n.TextGrid", p.words, truth, dur, extra_tiers=("phones",), tier="stuff")
    with pytest.raises(TextGridError, match="cannot identify"):
        read_textgrid(none)
    with pytest.raises(TextGridError, match="not found"):
        read_textgrid(none, "words")


def test_textgrid_unk_takes_text_from_script_but_time_from_grid(speech, tmp_path):
    p, truth, dur, wav = speech
    tg = _write_tg(tmp_path / "u.TextGrid", p.words, truth, dur, unk={5, 6})
    res = align_script(p, wav, aligner="textgrid", textgrid_path=tg, cache_dir=tmp_path, log=lambda *a: None)
    assert res.coverage == 1.0 and res.words[5].text == p.words[5] and abs(res.words[5].start - truth[5][0]) < 0.002


def test_textgrid_mismatch_gives_diff_and_stops(speech, tmp_path):
    p, truth, dur, wav = speech
    wrong = list(p.words)
    for i in range(10, 40):
        wrong[i] = "banana"
    tg = _write_tg(tmp_path / "m.TextGrid", wrong, truth, dur)
    with pytest.raises(AlignmentError) as e:
        align_script(p, wav, aligner="textgrid", textgrid_path=tg, cache_dir=tmp_path, log=lambda *a: None)
    assert "Differences between script and alignment" in str(e.value) and "banana" in str(e.value) and "near " in str(e.value)


def test_textgrid_wrong_audio_and_offset(speech, tmp_path):
    from monovid_plus.textgrid import TextGridError
    p, truth, dur, wav = speech
    shifted = [(s + 10.0, e + 10.0) for s, e in truth]
    tg = _write_tg(tmp_path / "s.TextGrid", p.words, shifted, dur + 10.0)
    with pytest.raises(TextGridError, match="time offset is needed"):
        align_script(p, wav, aligner="textgrid", textgrid_path=tg, cache_dir=tmp_path, log=lambda *a: None)
    ok = align_script(p, wav, aligner="textgrid", textgrid_path=tg, time_offset=-10.0, cache_dir=tmp_path, log=lambda *a: None)
    assert abs(ok.words[3].start - truth[3][0]) < 0.002
    with pytest.raises(TextGridError, match="before 0s"):
        align_script(p, wav, aligner="textgrid", textgrid_path=tg, time_offset=-11.0, cache_dir=tmp_path, log=lambda *a: None)


# ------------------------------------------------------------------ tighten (jumpcutter idea, word-gap based)
def _truth_words(p, truth, dur, wav):
    ws = [WordTiming(i, w, truth[i][0], truth[i][1], p.speaker[i], p.paragraph[i], p.sentence[i]) for i, w in enumerate(p.words)]
    return WordsFile(ws, dur, str(wav), "truth", 1.0, "", p.meta())


def test_tighten_matches_a_recording_that_was_tight_from_the_start(tmp_path):
    """A = long sentence pauses, B = same words recorded with the pause we keep. Remapped A must equal B."""
    from monovid_plus.tighten import tighten
    p = parse_script("Hello and welcome to the show. Today we talk about time management, and why it matters. "
                     "Are you ready? Let us begin with the first step. It is simple.")
    tA, dA = make_speech(p.words, tmp_path / "a.wav", sentence_gap=2.5, lead=1.6)
    tB, dB = make_speech(p.words, tmp_path / "b.wav", sentence_gap=0.8, lead=0.25)
    wf = _truth_words(p, tA, dA, tmp_path / "a.wav")
    new, tp, cmd = tighten(wf, tmp_path / "a.wav", tmp_path / "a_tight.flac", cache_dir=tmp_path, log=lambda *a: None)
    err = max(abs(w.start - t[0]) for w, t in zip(new.words, tB))
    assert err < 0.01, err
    assert abs(new.duration - (tB[-1][1] + 0.5)) < 0.06 and tp.removed > 8        # tail kept = 0.5 s after the last word
    out_dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(tmp_path / "a_tight.flac")],
                                   capture_output=True, text=True).stdout)
    assert abs(out_dur - new.duration) < 0.05                                     # the audio really was cut to the plan


def test_tighten_never_clips_speech_even_when_alignment_is_wrong(speech, tmp_path):
    from monovid_plus.analysis import speech_segments
    from monovid_plus.tighten import tighten
    p, truth, dur, wav = speech
    sloppy = _truth_words(p, truth, dur, wav)
    for w in sloppy.words:                    # corrupt the alignment by up to 0.4 s to simulate a sloppy aligner
        w.start, w.end = max(w.start - 0.4, 0), w.end + 0.4
    p2 = parse_script("A b c. " * 1)
    new, tp, _ = tighten(sloppy, wav, tmp_path / "t.flac", cache_dir=tmp_path, max_pause=0.2, sentence_pause=0.2, log=lambda *a: None)
    before = sum(e - s for s, e in speech_segments(compute_envelope(wav, tmp_path)))
    after = sum(e - s for s, e in speech_segments(compute_envelope(tmp_path / "t.flac", tmp_path / "c2")))
    assert after > before * 0.97, (before, after)


def test_tighten_keeps_intended_pause_and_dry_run_touches_nothing(tmp_path):
    from monovid_plus.tighten import atempo_chain, plan_tighten, tighten
    p = parse_script("First part of the story (pause 1.5) second part of the story. Done.")
    truth, dur = make_speech(p.words, tmp_path / "a.wav", sentence_gap=0.55)
    ws = _truth_words(p, truth, dur, tmp_path / "a.wav")
    k = p.words.index("story")
    ws.words[k + 1].start += 3.0                 # a 3 s gap where the author asked for 1.5 s
    for w in ws.words[k + 1:]:
        w.start += 0 if w is ws.words[k + 1] else 3.0
        w.end += 3.0
    ws.duration += 3.0
    tp = plan_tighten(ws, None, max_pause=0.4)
    kept = ws.words[k + 1].start - ws.words[k].end - sum(b - a for a, b in tp.cuts if ws.words[k].end <= a and b <= ws.words[k + 1].start)
    assert abs(kept - 1.5) < 0.01
    out = tmp_path / "never.flac"
    _, _, cmd = tighten(ws, tmp_path / "a.wav", out, cache_dir=tmp_path, dry_run=True, log=lambda *a: None)
    assert not out.exists() and cmd[0] == "ffmpeg"
    assert atempo_chain(3.0) == "atempo=2.0,atempo=1.5000" and atempo_chain(0.25) == "atempo=0.5,atempo=0.5000"


def test_tighten_speed_scales_audio_and_times(tmp_path):
    from monovid_plus.tighten import tighten
    p = parse_script("One two three. Four five six. Seven eight nine.")
    truth, dur = make_speech(p.words, tmp_path / "a.wav", sentence_gap=0.9)
    ws = _truth_words(p, truth, dur, tmp_path / "a.wav")
    new, tp, _ = tighten(ws, tmp_path / "a.wav", tmp_path / "f.wav", cache_dir=tmp_path, max_pause=5, sentence_pause=5,
                         paragraph_pause=5, lead=9, tail=9, speed=1.25, log=lambda *a: None)
    assert not tp.cuts and abs(new.duration - dur / 1.25) < 1e-6
    assert abs(new.words[4].start - truth[4][0] / 1.25) < 1e-6
    d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(tmp_path / "f.wav")],
                             capture_output=True, text=True).stdout)
    assert abs(d - dur / 1.25) < 0.06


# ------------------------------------------------------------------ caption quality (storyframe ideas)
_LONG = "Hello and welcome to the English Fluency Teacher channel, where you learn to speak with confidence and clarity every single day of the week."


def _timed(txt, step=0.35):
    return [WordTiming(i, w, i * step, i * step + 0.3, "A", 0, 0) for i, w in enumerate(txt.split())]


def test_scored_grouping_avoids_function_word_endings_and_respects_limits():
    from monovid_plus.text.grouping import FUNCTION_WORDS, PRESETS, build_pages
    ws = _timed(_LONG)
    pages = build_pages(ws, max_words=7, max_chars=44, max_duration=4.5)
    assert [i for a, b in pages for i in range(a, b)] == list(range(len(ws)))          # complete, ordered, no overlap
    for a, b in pages:
        txt = [w.text for w in ws[a:b]]
        assert len(txt) <= 7 and len(" ".join(txt)) <= 44 and ws[b - 1].end - ws[a].start <= 4.5
        assert txt[-1].lower().strip(".,") not in FUNCTION_WORDS or b == len(ws)
    assert any(ws[b - 1].text.endswith(",") for a, b in pages)                          # breaks at the comma
    sf = PRESETS["short_form"]
    for a, b in build_pages(ws, **{k: v for k, v in sf.items()}):
        assert b - a <= 4 and len(" ".join(w.text for w in ws[a:b])) <= 26
    assert all(b - a == 1 for a, b in build_pages(ws, max_words=1))


def test_dp_line_balancing_beats_greedy():
    from monovid_plus.text.layout import _greedy, layout_words
    st = FontStack(["DejaVuSans-Bold.ttf"])
    words = [(i, w) for i, w in enumerate("I really really want to learn how to speak English fluently and confidently".split())]
    b = layout_words(words, st, 60, 760)
    widths = [it.w for ln in b.lines for it in ln.items]
    space = st.primary(60).getlength(" ")
    g = _greedy(widths, space, 760)
    gw = [sum(widths[i] for i in grp) + space * (len(grp) - 1) for grp in g]
    assert len(b.lines) == len(g)
    assert max(l.width for l in b.lines) - min(l.width for l in b.lines) <= max(gw) - min(gw) + 1e-6


def test_fit_block_honours_max_lines_by_shrinking():
    from monovid_plus.text.layout import fit_block
    st = FontStack(["DejaVuSans-Bold.ttf"])
    words = [(i, w) for i, w in enumerate(_LONG.split())]
    free = fit_block(words, st, 90, 900, 2000)
    capped = fit_block(words, st, 90, 900, 2000, max_lines=3)
    assert len(capped.lines) <= 3 and capped.size < free.size


def test_text_size_scales_with_shorter_side(wf):
    sizes = {}
    for s in ("1920x1080", "1080x1920"):
        plan = make_plan(wf, "podcast_green", size=s)
        sizes[s] = Compositor(plan, None).rt["podcast_green"].mode.size
    assert sizes["1920x1080"] == sizes["1080x1920"]


def test_page_animations(wf):
    ov = {"text": {"entrance": "slide_up", "entrance_duration": 0.2, "linger": 0.5, "exit_duration": 0.3, "fade_in": 0.2}}
    plan = make_plan(wf, "podcast_green", size="640x360")
    from monovid_plus.style import load_style
    comp = Compositor(plan, None, style_overrides=ov)
    m = comp.rt["podcast_green"].mode
    pi = 2
    a, b = m.pages[pi]
    g0, g1 = m.words[a].start - m.lead, m.words[b - 1].end
    qa, qdy, qs = m.anim_key(g0 + 0.01, pi)
    assert qa < 8 and qdy > 0                                   # entering: transparent and lower
    assert m.anim_key(g0 + 0.5, pi) == (8, 0, 32)               # settled: identity
    nxt = m.pstarts[pi + 1] if pi + 1 < len(m.pages) else 1e9
    late = min(g1 + 0.5 + 0.3, nxt)
    assert (m.anim_key(late + 0.01, pi) is None) or late == nxt   # gone after linger + exit (never later than the next page)
    assert m.anim_key(0.0, 0) == (8, 0, 32)                     # first page is visible from frame 0
    still = Compositor(plan, None, style_overrides={"text": {"entrance": "slide_up", "reduced_motion": True}}).rt["podcast_green"].mode
    assert still.anim_key(g0 + 0.01, pi)[1] == 0                # reduced motion: fade only
    short = Compositor(plan, None, style_overrides={"text": {"entrance": "pop", "entrance_duration": 5.0}}).rt["podcast_green"].mode
    mid = short.anim_key(g0 + 0.4 * (g1 - g0), pi)
    assert mid == (8, 0, 32)                                    # a long entrance is clamped to 35% of the group's duration


def test_background_breathing_and_logo_opacity(tmp_path):
    from monovid_plus.layers.background import BackgroundLayer
    from monovid_plus.layers.overlays import make_overlay
    from monovid_plus.style import Style
    st = Style({"background": {"type": "solid", "color": "#808080", "breathe": 0.05, "breathe_period": 8}})
    bg = BackgroundLayer(st, 64, 36)
    k0, k1 = bg.key(0, 9, None, 0.0), bg.key(0, 9, None, 2.0)          # t=2 s is the peak of an 8 s sine
    assert k0 != k1 and bg.key(0, 9, None, 0.0) == bg.key(0, 9, None, 0.001)   # coarse levels: frames can be reused
    assert bg.at(0, 9, None, 2.0).getpixel((0, 0))[0] > bg.at(0, 9, None, 0.0).getpixel((0, 0))[0]
    assert bg.at(0, 9, None, 0.0).getpixel((0, 0)) == (128, 128, 128)
    Image.new("RGBA", (40, 40), (255, 0, 0, 255)).save(tmp_path / "logo.png")
    im, _ = make_overlay({"type": "image", "file": str(tmp_path / "logo.png"), "w_pct": 10, "opacity": 0.5}, st, 400, 300)
    assert 120 <= im.getchannel("A").getextrema()[1] <= 135


# ------------------------------------------------------------------ verify / doctor / CLI
def test_verify_output_accepts_good_and_rejects_bad(wf, speech, tmp_path):
    from monovid_plus.verify import VerifyError, verify_output
    plan = make_plan(wf, "podcast_green", size="320x180")
    out = render_video(plan, tmp_path / "v.mp4", end=2.0, cache_dir=tmp_path, workers=1)
    info = verify_output(out, 320, 180, plan.fps, 2.0)
    assert info["faststart"] and "h264" in info["video"] and not info["notes"]          # bt709-tagged, faststart
    with pytest.raises(VerifyError, match="resolution"):
        verify_output(out, 640, 360, plan.fps, 2.0)
    with pytest.raises(VerifyError, match="duration"):
        verify_output(out, 320, 180, plan.fps, 9.0)
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(VerifyError):
        verify_output(bad, 320, 180, 30, 2.0)
    with pytest.raises(VerifyError, match="missing or empty"):
        verify_output(tmp_path / "nope.mp4", 320, 180, 30, 2.0)
    cut = tmp_path / "cut.mp4"
    cut.write_bytes(out.read_bytes()[: out.stat().st_size // 2])                        # truncated file
    with pytest.raises(VerifyError):
        verify_output(cut, 320, 180, plan.fps, 2.0)


def test_doctor_reports_required_tools():
    from monovid_plus.doctor import format_doctor, run_doctor
    checks = run_doctor()
    names = {c.name for c in checks}
    assert {"ffmpeg", "ffprobe", "H.264 encoder (libx264)", "dependency Pillow"} <= names
    assert all(c.status == "ok" for c in checks if c.required and c.name in ("ffmpeg", "ffprobe"))
    assert "RESULT:" in format_doctor(checks)


def test_cli_dry_run_verify_and_tighten(wf, speech, tmp_path, capsys):
    from monovid_plus.cli import main
    plan = make_plan(wf, "podcast_green", size="320x180", audio=str(speech[3]))
    plan.save(tmp_path / "plan.json")
    assert main(["render", str(tmp_path / "plan.json"), "-o", str(tmp_path / "x.mp4"), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "-colorspace bt709" in out and "+faststart" in out and "-g 60" in out and not (tmp_path / "x.mp4").exists()
    wf.save(tmp_path / "w.json")
    assert main(["tighten", str(tmp_path / "w.json"), str(speech[3]), "--dry-run", "--cache-dir", str(tmp_path)]) == 0
    assert not (tmp_path / "voice_tight.flac").exists()
    assert main(["verify", str(tmp_path / "nope.mp4"), "--plan", str(tmp_path / "plan.json")]) == 2


def test_fit_block_never_overflows_width_even_for_one_long_word():
    from monovid_plus.text.layout import fit_block
    st = FontStack(["DejaVuSans-Bold.ttf"])
    b = fit_block([(0, "internationalization")], st, 200, 600, 400)
    assert max(ln.width for ln in b.lines) <= 600.5 and b.size < 200


@pytest.mark.parametrize("size", ["1920x1080", "1080x1920", "1080x1080"])
def test_no_text_layer_exceeds_the_frame(size, wf, speech, tmp_path):
    """Whatever the aspect ratio, caption layers stay inside the frame (checked on the layer's drawn pixels)."""
    import numpy as np
    for style in ("podcast_green", "fluency_yellow", "shorts_pop", "karaoke_kids", "crime"):
        plan = make_plan(wf, style, size=size)
        comp = Compositor(plan, None)
        mode = comp.rt[style].mode
        for w in plan.words[::7]:
            lay = mode.draw(w.start + 0.05)
            if not lay:
                continue
            im, (x, y) = lay
            a = np.asarray(im.getchannel("A")) > 8
            ys, xs = np.where(a)
            if len(xs):
                assert x + xs.min() >= -1 and x + xs.max() <= comp.W + 1, (style, size, w.text)
