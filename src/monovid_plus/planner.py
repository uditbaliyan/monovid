"""Rule-based planner: words.json + style pack -> editable scene_plan.json. No AI.

Rules: new scene at paragraph / speaker change / @style switch; visual refresh in long pauses;
split very long scenes at sentence ends; vocab cards (annotated + word-list matches, never closer than
`min_gap`); title cards from #card; intended (pause N) checked against the real audio.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

from .data import Plan, WordsFile
from .style import load_style
from .text.script import strip_nonword


def _norm(w: str) -> str:
    return strip_nonword(w.lower(), "'")


def sentences_of(words) -> List[dict]:
    out, a = [], 0
    for i in range(1, len(words) + 1):
        if i == len(words) or words[i].sentence != words[a].sentence:
            out.append({"index": words[a].sentence, "start": words[a].start, "end": words[i - 1].end,
                        "first_word": a, "last_word": i - 1,
                        "text": " ".join(w.text for w in words[a:i]), "translation": ""})
            a = i
    return out


def load_translations(path, sentences: List[dict]) -> int:
    """JSON: a list (in sentence order), or a dict keyed by sentence index or by exact sentence text."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    n = 0
    for k, s in enumerate(sentences):
        if isinstance(data, list):
            tr = data[k] if k < len(data) else ""
        else:
            tr = data.get(str(s["index"])) or data.get(s["text"]) or data.get(_norm(s["text"])) or ""
        if tr:
            s["translation"] = tr
            n += 1
    return n


def make_plan(wf: WordsFile, style: str, *, translations: Optional[str] = None, wordlist: Optional[str] = None,
              size: Optional[str] = None, fps: Optional[int] = None, audio: Optional[str] = None) -> Plan:
    st = load_style(style)
    words, dur = wf.words, wf.duration
    speakers = {w.speaker for w in words if w.speaker}
    rules = st.get("rules", {}) or {}
    on_speaker = bool(rules.get("scene_on_speaker", len(speakers) > 1))
    still_gap = float(rules.get("still_gap", 3.0))
    max_scene = float(rules.get("max_scene_seconds", 0) or 0)
    switches = {int(s["index"]): s["style"] for s in wf.meta.get("style_switches", [])}

    # --- scene boundaries: (word index, start time, reason)
    cuts = [(0, 0.0, "start")]
    for i in range(1, len(words)):
        p, c = words[i - 1], words[i]
        if i in switches:
            cuts.append((i, max(c.start - 0.1, p.end), "style"))
        elif c.paragraph != p.paragraph:
            cuts.append((i, max(c.start - 0.15, p.end), "paragraph"))
        elif on_speaker and c.speaker != p.speaker:
            cuts.append((i, max(c.start - 0.15, p.end), "speaker"))
        elif c.start - p.end > still_gap:
            cuts.append((i, p.end + (c.start - p.end) * 0.5, "long_pause"))
    if max_scene > 0:
        extra, bounds = [], cuts + [(len(words), dur, "end")]
        for (a, t0, _), (b, t1, _) in zip(bounds, bounds[1:]):
            last = t0
            for i in range(a + 1, b):
                if words[i].sentence != words[i - 1].sentence and words[i].start - last >= max_scene:
                    extra.append((i, words[i].start - 0.1, "max_length"))
                    last = words[i].start
        cuts = sorted(cuts + extra, key=lambda c: c[0])
    scenes, cur_style = [], style
    for k, (i, t0, why) in enumerate(cuts):
        if i in switches or (i == 0 and 0 in switches):
            cur_style = switches[i]
        j = cuts[k + 1][0] if k + 1 < len(cuts) else len(words)
        t1 = cuts[k + 1][1] if k + 1 < len(cuts) else dur
        scenes.append({"id": k, "start": round(t0, 3), "end": round(t1, 3), "first_word": i, "last_word": j - 1,
                       "paragraph": words[i].paragraph, "speaker": words[i].speaker, "style": cur_style,
                       "bg": k, "reason": why})

    # --- cards
    vc = st.get("features.vocab_cards", {}) or {}
    cards: List[dict] = []
    if vc.get("enabled", True):
        hold, delay, gap = float(vc.get("hold", 2.5)), float(vc.get("delay", 0.2)), float(vc.get("min_gap", 8.0))
        for idx, meaning in sorted((int(k), v) for k, v in wf.meta.get("vocab", {}).items()):
            if idx < len(words):
                s = words[idx].end + delay
                cards.append({"kind": "vocab", "start": round(s, 3), "end": round(min(s + hold, dur), 3),
                              "text": strip_nonword(words[idx].text, "'-"), "meaning": meaning, "word": idx,
                              "source": "annotation"})
        wl = {}
        wl_path = wordlist or vc.get("wordlist")
        if wl_path and Path(wl_path).exists():
            wl = {k.lower(): v for k, v in json.loads(Path(wl_path).read_text(encoding="utf-8")).items()}
        last_t = -1e9
        for c in sorted(cards, key=lambda c: c["start"]):
            last_t = max(last_t, c["start"])
        if wl:
            used = [c["start"] for c in cards]
            for w in words:
                m = wl.get(_norm(w.text))
                s = w.end + delay
                if m and all(abs(s - u) >= gap for u in used):
                    cards.append({"kind": "vocab", "start": round(s, 3), "end": round(min(s + hold, dur), 3),
                                  "text": _norm(w.text), "meaning": m, "word": w.index, "source": "wordlist"})
                    used.append(s)
    th = float((st.get("features.title_cards", {}) or {}).get("hold", 3.0))
    for c in wf.meta.get("cards", []):
        i = c["index"]
        s = words[i].start - 0.1 if i < len(words) else words[-1].end
        cards.append({"kind": "title", "start": round(max(s, 0), 3), "end": round(min(s + th, dur), 3),
                      "text": c["text"], "source": "annotation"})
    cards.sort(key=lambda c: c["start"])
    for k, c in enumerate(cards):
        c["id"] = k

    for c in wf.meta.get("cues", []):                  # <<scene ...>>: explicit image query for the scene holding that word
        if c.get("kind") == "scene" and c.get("args"):
            i = min(int(c["index"]), len(words) - 1)
            for sc in scenes:
                if sc["first_word"] <= i <= sc["last_word"]:
                    sc.setdefault("queries", []).append(c["args"])
                    break
    sents = sentences_of(words)
    warns: List[str] = []
    if translations:
        n = load_translations(translations, sents)
        if n < len(sents):
            warns.append(f"translations: {n}/{len(sents)} sentences have a translation")
    for idx, secs in wf.meta.get("pauses", {}).items():
        i = int(idx)
        if i + 1 < len(words):
            actual = words[i + 1].start - words[i].end
            if actual < secs * 0.6:
                warns.append(f"intended pause {secs}s after word {i} ({words[i].text!r}) is only {actual:.2f}s in the audio")
    w, h = st.size()
    return Plan(style=style, size=size or f"{w}x{h}", fps=fps or int(st.get("fps", 30)), duration=dur,
                audio=audio or wf.audio, words=words, scenes=scenes, cards=cards, sentences=sents, warnings=warns,
                meta={"aligner": wf.aligner, "coverage": wf.coverage, "cues": wf.meta.get("cues", [])})
