"""Hindi / Devanagari: sentence ends, grapheme clusters, matras, typewriter + karaoke, doctor."""
import unicodedata

import pytest
import yaml

from synth import make_speech
from monovid_plus.align import align_script
from monovid_plus.data import WordsFile
from monovid_plus.fonts import FontStack, resolve
from monovid_plus.parser2 import parse_script
from monovid_plus.planner import make_plan
from monovid_plus.render import Compositor
from monovid_plus.text.grouping import build_pages
from monovid_plus.text.script import (graphemes, normalize, split_runs, strip_nonword, ends_sentence)

GLYPHS = "क्षत्रिय श्रद्धा ज्ञान द्वार कृष्ण पुस्तक।"
HI = "वह घर आया।उसने कहा, नहीं! क्षत्रिय श्रद्धा से बोला। Hello दोस्तों, कृष्ण पुस्तक पढ़ रहा था॥"

needs_font = pytest.mark.skipif(not resolve("FreeSerifBold.ttf") and not resolve("NotoSansDevanagari-Bold.ttf"),
                                reason="no Devanagari font installed")


def test_danda_ends_a_sentence_even_without_a_space():
    p = parse_script("वह घर आया।उसने कहा। Hello world.")
    assert p.words[:5] == ["वह", "घर", "आया।", "उसने", "कहा।"]
    assert p.sentence == [0, 0, 0, 1, 1, 2, 2]
    assert ends_sentence("है॥") and ends_sentence("है।\u201d") and not ends_sentence("है,")


def test_graphemes_never_start_with_a_mark_and_keep_conjuncts():
    gs = graphemes(GLYPHS)
    assert "".join(gs) == GLYPHS
    assert all(unicodedata.category(g[0])[0] != "M" for g in gs)
    for conj in ("क्ष", "त्रि", "श्र", "द्धा", "ज्ञा", "ष्ण"):
        assert conj in gs


def test_graphemes_match_unicode_X_when_regex_is_installed():
    regex = pytest.importorskip("regex")
    assert graphemes(GLYPHS) == regex.findall(r"\X", GLYPHS)


def test_matras_survive_word_cleaning_and_vocab_cards(tmp_path):
    assert strip_nonword("नहीं।") == "नहीं"                    # re's \w gave 'नह'
    p = parse_script("मैं {नहीं=no} जाऊँगा।")
    assert p.vocab == {1: "no"}
    truth, dur = make_speech(p.words, tmp_path / "v.wav")
    wf = align_script(p, tmp_path / "v.wav", aligner="vad", cache_dir=tmp_path, log=lambda *a: None)
    plan = make_plan(wf, "podcast_green")
    assert [c["text"] for c in plan.cards if c["kind"] == "vocab"] == ["नहीं"]


def test_nfc_and_nukta_forms_are_unified_and_digits_mapped():
    assert normalize("\u095b") == normalize("\u091c\u093c")           # precomposed ज़ == ज + nukta
    assert parse_script("ज\u093cरूर है।").words[0] == "\u091c\u093c\u0930\u0942\u0930"
    assert parse_script("साल 2026 में।", digits="devanagari").words[1] == "२०२६"
    assert parse_script("साल २०२६ में।", digits="western").words[1] == "2026"
    with pytest.raises(ValueError):
        normalize("x", digits="roman")


def test_split_runs_for_hinglish_tokens():
    assert [s for s, _ in split_runs("Hello,नमस्ते!")] == ["latin", "deva"]
    assert "".join(r for _, r in split_runs("मैंwent,घर।")) == "मैंwent,घर।"


@needs_font
def test_hinglish_words_pick_a_font_that_covers_them():
    from monovid_plus.fonts import _cmap
    st = FontStack(["Poppins-Bold.ttf", "FreeSerifBold.ttf"])
    for w in ("Hello", "नमस्ते", "क्षत्रिय", "घर।"):
        f = st.pick(w, 40)
        assert {ord(c) for c in w if c.isalnum() or unicodedata.category(c)[0] == "M"} <= _cmap(f.path), w


class W:
    def __init__(self, text, start, end, i=0):
        self.text, self.start, self.end, self.sentence, self.speaker, self.paragraph, self.index = text, start, end, 0, "", 0, i


def test_pages_do_not_end_on_hindi_postpositions():
    words = [W(t, i * 0.4, i * 0.4 + 0.3, i) for i, t in enumerate("राम का घर बहुत बड़ा है और सुंदर भी है".split())]
    for a, b in build_pages(words, max_words=3, min_words=1)[:-1]:
        assert words[b - 1].text not in ("का", "और"), (a, b)


def _hindi_plan(tmp_path, mode):
    p = parse_script(HI)
    make_speech(p.words, tmp_path / "v.wav")
    wf = align_script(p, tmp_path / "v.wav", aligner="vad", cache_dir=tmp_path, log=lambda *a: None)
    sty = tmp_path / "hi.yaml"
    sty.write_text(yaml.safe_dump({"extends": "podcast_green", "name": "hi", "text": {
        "mode": mode, "font": ["FreeSerifBold.ttf", "NotoSansDevanagari-Bold.ttf", "Poppins-Bold.ttf"], "size_pct": 7.0}}),
        encoding="utf-8")
    return make_plan(wf, str(sty), size="640x360"), wf


@needs_font
def test_typewriter_cuts_only_at_cluster_boundaries(tmp_path):
    plan, wf = _hindi_plan(tmp_path, "typewriter")
    comp = Compositor(plan)
    mode = comp.rt[plan.style].mode
    cuts = []
    orig = mode.draw_block

    def spy(d, block, oy, fills, pill_idx=None, upto=None):
        for idx, n in (upto or {}).items():
            cuts.append(plan.words[idx].text[:n])           # exactly what gets drawn
        return orig(d, block, oy, fills, pill_idx, upto)
    mode.draw_block = spy
    for w in plan.words:
        for k in range(1, 12):
            comp.frame(w.start + (w.end - w.start) * k / 12)
    boundaries = {"".join(graphemes(w.text)[:k]) for w in plan.words for k in range(len(graphemes(w.text)) + 1)}
    assert cuts and all(c in boundaries for c in cuts), [c for c in cuts if c not in boundaries][:5]
    assert all(not c or unicodedata.combining(c[-1]) != 9 for c in cuts)            # never ends on a virama
    assert any(len(c) > 1 and unicodedata.category(c[-1])[0] == "M" for c in cuts)  # matras do get revealed


@needs_font
def test_karaoke_wipe_edge_snaps_between_clusters():
    from monovid_plus.text.modes import cluster_snap
    f = FontStack(["FreeSerifBold.ttf"]).pick("क्षत्रिय", 60)
    text, total = "क्षत्रिय", f.getlength("क्षत्रिय")
    edges = {f.getlength("".join(graphemes(text)[:k])) / total for k in range(len(graphemes(text)) + 1)}
    for q in range(1, 20):
        snapped = cluster_snap(f, text, q / 20)
        assert snapped <= q / 20 + 1e-6 and any(abs(snapped - e) < 1e-9 for e in edges)
    assert cluster_snap(f, "Hello", 0.5) <= 0.5


@needs_font
def test_karaoke_draws_hindi_frames(tmp_path):
    plan, wf = _hindi_plan(tmp_path, "karaoke")
    comp = Compositor(plan)
    for t in (0.5, plan.duration * 0.5):
        assert comp.frame(t).size == (comp.W, comp.H)


def test_doctor_hindi_flag_makes_raqm_and_font_required(monkeypatch):
    from PIL import features
    from monovid_plus.doctor import run_doctor
    monkeypatch.setattr(features, "check", lambda name, *a, **k: False if name == "raqm" else True)
    soft = {c.name: c for c in run_doctor()}
    hard = {c.name: c for c in run_doctor(hindi=True)}
    k = "Pillow libraqm (Hindi/Arabic shaping)"
    assert soft[k].status == "warn" and not soft[k].required
    assert hard[k].status == "fail" and hard[k].required and "libraqm0" in hard[k].detail
