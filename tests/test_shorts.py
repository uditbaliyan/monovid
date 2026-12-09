"""Shorts: segmenter, series splitter, safe zones, progress bar, CLI, one real render."""
import json

import pytest
import yaml
from PIL import Image

from synth import make_speech
from monovid_plus import shorts as sh
from monovid_plus.align import align_script
from monovid_plus.data import WordsFile, WordTiming
from monovid_plus.parser2 import parse_script
from monovid_plus.planner import make_plan
from monovid_plus.render import Compositor


def mk_words(sentences, wps=2.5, gap=0.5, start=0.2):
    """Synthetic timings: every sentence is a run of words, `gap` seconds between sentences."""
    ws, t, idx = [], start, 0
    for si, s in enumerate(sentences):
        for tok in s.split():
            ws.append(WordTiming(idx, tok, round(t, 3), round(t + 1 / wps * 0.9, 3), "", 0, si, 0))
            t += 1 / wps
            idx += 1
        t += gap
    return ws


STORY = ["Nobody knew why the lights went out at the old gas station.", "He walked inside and the door shut behind him.",
         "What was that sound coming from the freezer?", "It was almost midnight and the road was empty.",
         "The clerk never looked up from the counter.", "She said the cameras had been broken since Tuesday.",
         "Then the radio turned on by itself.", "Last Tuesday the same thing happened at 3 a.m.",
         "They found the keys but never found the owner.", "Do you really want to know what happened next?"] * 6


def test_hook_pace_closure_scoring():
    en = sh.HOOK_OPENERS["en"]
    assert sh.hook_score("What was that?", "en", en) == 1.0
    assert sh.hook_score("Nobody knew why the lights went out.", "en", en) == 0.9
    assert sh.hook_score("Last Tuesday it happened.", "en", en) == 0.9
    assert sh.hook_score("At 3 a.m. it rang.", "en", en) == 0.8
    assert sh.hook_score("He walked inside.", "en", en) == 0.3
    hi = sh.HOOK_OPENERS["hi"]
    assert sh.hook_score("कोई नहीं जानता था।", "hi", hi) == 0.9 and sh.hook_score("क्या था वह?", "hi", hi) == 1.0
    assert sh.pace_score(150, 60) == 1.0 and sh.pace_score(60, 60) < 0.1 and sh.pace_score(300, 60) == 0.0
    assert sh.closure_score("Who was it?") == 1.0 and sh.closure_score("Gone.") == 0.9
    assert sh.closure_score("It was a long and quiet evening in the town.") == 0.4


def test_language_detection():
    assert sh.detect_lang(mk_words(["यह एक रात की कहानी है।"])) == "hi"
    assert sh.detect_lang(mk_words(["Hello world."])) == "en"


def test_candidates_start_and_end_on_sentence_boundaries_and_respect_limits():
    ws = mk_words(STORY)
    starts = {a for a, _ in sh.sentence_spans(ws)}
    ends = {b for _, b in sh.sentence_spans(ws)}
    cands = sh.find_candidates(ws, 15, 55)
    assert cands
    for c in cands:
        assert c.first in starts and c.last in ends
        assert 15 <= c.duration <= 55
        assert c.start <= ws[c.first].start and c.end >= ws[c.last].end
        if c.first > 0:
            assert c.start >= ws[c.first - 1].end                   # padding never reaches into the previous sentence's speech
    with pytest.raises(ValueError):
        sh.find_candidates(ws, 10, 200)


def test_dependency_penalty_for_unresolved_pronoun_starts():
    ws = mk_words(["He walked inside and looked around the dark room for a long while.",
                   "Nobody walked inside and looked around the dark room for a long while."] * 3)
    cands = sh.find_candidates(ws, 4, 12)
    he = [c for c in cands if ws[c.first].text == "He"]
    no = [c for c in cands if ws[c.first].text == "Nobody"]
    assert all("dependency_penalty" in c.parts for c in he)
    assert max(c.score for c in no) > max(c.score for c in he)


def test_pick_top_is_non_overlapping_sorted_and_supports_a_custom_ranker():
    ws = mk_words(STORY)
    top = sh.pick_top(sh.find_candidates(ws, 15, 40), 4)
    assert len(top) == 4
    assert [w.start for w in top] == sorted(w.start for w in top)
    assert all(a.end <= b.start for a, b in zip(top, top[1:]))
    cands = sh.find_candidates(ws, 15, 40)
    last = sh.pick_top(cands, 1, rank_fn=lambda cs: [c.start for c in cs])[0]      # ranker prefers the latest start
    assert last.start == max(c.start for c in cands)
    with pytest.raises(ValueError):
        sh.pick_top(cands, 1, rank_fn=lambda cs: [1.0])


def test_series_parts_are_contiguous_balanced_and_end_differently():
    ws = mk_words(STORY)
    parts = sh.split_series(ws, 3)
    assert len(parts) == 3
    assert parts[0].first == 0 and parts[-1].last == len(ws) - 1
    assert all(b.first == a.last + 1 for a, b in zip(parts, parts[1:]))              # no gaps, no overlap
    ideal = (ws[-1].end - ws[0].start) / 3
    assert all(0.6 * ideal <= p.duration <= 1.4 * ideal for p in parts)
    lasts = [ws[p.last].text + str(ws[p.last].sentence) for p in parts]
    assert len(set(lasts)) == 3
    with pytest.raises(ValueError):
        sh.split_series(mk_words(["One.", "Two."]), 3)
    with pytest.raises(ValueError):
        sh.split_series(ws, 1)


def test_series_prefers_a_question_cliffhanger_near_the_ideal_cut():
    sents = ["It was a quiet evening in the little town by the river."] * 5 + ["Who was standing behind the door?"] + \
            ["It was a quiet evening in the little town by the river."] * 5
    ws = mk_words(sents)
    p = sh.split_series(ws, 2)
    assert ws[p[0].last].sentence == 5                                                # cut right after the question


def test_series_part_over_the_limit_is_refused():
    ws = mk_words(["word " * 30] * 12, wps=2.0)                                       # ~ 200 s
    with pytest.raises(ValueError, match="more --series parts"):
        sh.split_series(ws, 2, max_s=60)


def test_safe_zones_clamp_text_and_reject_impossible_layouts():
    ov, cfg = sh.shorts_overrides("podcast_green")
    r = ov["text"]["region"]
    assert r["y"] >= 0.12 - 1e-9 and r["y"] + r["h"] <= 1 - 0.20 + 1e-9
    assert ov["size"] == "1080x1920" and ov["fps"] == 30
    cfg2 = json.loads(json.dumps(sh.SHORTS_DEFAULTS))
    cfg2["text"]["region"] = {"x": 0.1, "y": 0.0, "w": 0.8, "h": 1.0}
    r2 = sh.shorts_overrides("podcast_green", cfg=cfg2)[0]["text"]["region"]
    assert r2["y"] == 0.12 and abs(r2["h"] - 0.68) < 1e-6                            # pushed inside the bands
    cfg2["safe_zones"] = {"top": 0.5, "bottom": 0.5}
    with pytest.raises(ValueError):
        sh.shorts_overrides("podcast_green", cfg=cfg2)


def test_rendered_text_region_stays_out_of_the_safe_bands(tmp_path):
    ws = mk_words(STORY[:3])
    wf = WordsFile(ws, ws[-1].end + 0.5)
    plan = make_plan(wf, "story", size="1080x1920", fps=30)
    ov, _ = sh.shorts_overrides("story")
    comp = Compositor(plan, None, ov, clip=(0, plan.duration))
    mode = comp.rt["story"].mode
    assert mode.ry >= 0.12 * comp.H - 1 and mode.ry + mode.rh <= 0.80 * comp.H + 1
    top_band, bottom_band = int(0.12 * comp.H), int(0.80 * comp.H)
    for t in (1.0, 2.5, 4.0):
        layer = mode.draw(t)
        if layer:
            img, (x, y) = layer
            box = img.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
            if box:
                assert y + box[1] >= top_band - 2 and y + box[3] <= bottom_band + 2, (t, y + box[1], y + box[3])


def test_progress_bar_grows_with_the_clip_and_changes_the_frame_key():
    ws = mk_words(STORY[:3])
    plan = make_plan(WordsFile(ws, ws[-1].end + 0.5), "story", size="1080x1920", fps=30)
    ov, cfg = sh.shorts_overrides("story")
    comp = Compositor(plan, None, ov, clip=(1.0, 5.0))
    y = comp.progress.y + 2
    def bar_px(t):
        im = comp.frame(t, post=False)
        return sum(1 for x in range(0, comp.W, 4) if im.getpixel((x, y))[:3] == (0xff, 0x3b, 0x4e))
    a, b, c = bar_px(0.5), bar_px(3.0), bar_px(5.5)
    assert a == 0 and 0.4 * comp.W / 4 < b < 0.6 * comp.W / 4 and c >= comp.W / 4 - 1
    assert comp.state_key(2.0) != comp.state_key(2.5)
    plain = Compositor(plan, None, ov)                       # no clip -> no bar
    assert plain.progress.key(3.0) is None


def test_title_slug_and_part_overlay():
    assert sh.title_suggestion("Nobody knew why the lights went out at the old gas station, and nobody ever asked.") .endswith("\u2026")
    assert len(sh.title_suggestion("x " * 100)) <= 61 and sh.title_suggestion("Short one.") == "Short one"
    assert sh.title_suggestion("कोई नहीं जानता था।") == "कोई नहीं जानता था"
    assert sh.slugify("My Story: Part 1!") == "my-story-part-1" and sh.slugify("!!!") == "short"
    o = sh.part_overlay(2, 3, {"safe_zones": {"top": 0.12}}, "भाग {n}/{N}")
    assert o["text"] == "भाग 2/3" and o["y"] > 0.12


def test_native_mode_refuses_videos_longer_than_180s():
    ws = mk_words(["word " * 20] * 14, wps=1.2)
    plan = make_plan(WordsFile(ws, ws[-1].end + 0.5), "story")
    assert plan.duration > 180
    with pytest.raises(ValueError, match="at most 180"):
        sh.plan_windows(plan, mode="A")


@pytest.fixture(scope="module")
def short_plan(tmp_path_factory):
    d = tmp_path_factory.mktemp("sh")
    p = parse_script("Nobody knew why the lights went out. He walked inside and the door shut. What was that sound? Run.")
    make_speech(p.words, d / "v.wav")
    wf = align_script(p, d / "v.wav", aligner="vad", cache_dir=d, log=lambda *a: None)
    return make_plan(wf, "shorts_pop", audio=str(d / "v.wav")), d


def test_cli_dry_run_prints_windows_and_vertical_command(short_plan, capsys):
    from monovid_plus.cli import main
    plan, d = short_plan
    plan.save(d / "plan.json")
    assert main(["shorts", "--from", str(d / "plan.json"), "--count", "1", "--target", "3-20", "--dry-run",
                 "--out-dir", str(d / "o")]) == 0
    out = capsys.readouterr().out
    assert "1080x1920" in out and "-crf 26" in out and "-b:a 128k" in out and "+faststart" in out
    assert not (d / "o").exists()                                   # dry run writes nothing
    assert main(["shorts", "--from", str(d / "plan.json"), "--target", "30-20"]) == 2     # bad range -> clean error


def test_real_render_is_1080x1920_verified_and_has_a_manifest(short_plan):
    plan, d = short_plan
    wins = sh.plan_windows(plan, mode="A")
    man = sh.render_shorts(plan, wins, d / "real", slug="demo", mode="A", workers=1, cover=True, tags=["#horror"])
    m = man[0]
    assert m["verified"]["video"].startswith("h264 1080x1920 30fps yuv420p") and m["duration"] <= 180
    assert m["hashtags"] == ["#Shorts", "#horror"] and m["title_suggestion"].startswith("Nobody knew")
    assert Image.open(m["cover"]).size == (2160, 3840)
    assert json.loads((d / "real" / "shorts_manifest.json").read_text(encoding="utf-8"))[0]["file"] == m["file"]
