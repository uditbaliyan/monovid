"""YouTube Shorts: vertical 9:16 renders, a rule-based clip segmenter, and a cliffhanger-aware series splitter.

Three modes (all rule based, no AI; an optional ranking function can be supplied from Python):
  A  native short   the whole script is the short (must be <= max_seconds)
  B  cut from long  pick the best N non-overlapping windows from a long video's words
  C  series         split at sentence ends into N parts ("Part n/N"), preferring cliffhanger endings

Layout lives in the style pack's optional `shorts:` block (see SHORTS_DEFAULTS); it is merged over the style as an
override, so any style becomes a Short without a second pack. Clips are rendered from the ORIGINAL plan timeline
(frames at absolute times, audio cut by ffmpeg), so words/scenes never need re-timing.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .data import Plan
from .style import _merge, load_style
from .text.script import is_devanagari

MAX_SECONDS = 180.0
PAD_BEFORE, PAD_AFTER = 0.25, 0.40

SHORTS_DEFAULTS: dict = {
    "size": "1080x1920",
    "fps": 30,
    "text": {"region": {"x": 0.07, "y": 0.50, "w": 0.86, "h": 0.22}, "size_pct": 9.0, "max_words": 4},
    "safe_zones": {"top": 0.12, "bottom": 0.20},          # fractions of the height with no text (verify on a phone)
    "progress_bar": {"height_px": 8, "color": "#ff3b4e"},
    "hashtags": ["#Shorts"],
}

# ------------------------------------------------------------------ lexicons (editable: pass hooks=[...])
HOOK_OPENERS = {
    "en": ["nobody", "no one", "never", "always", "everyone", "imagine", "last", "once", "one night", "what if", "the truth",
           "did you", "have you", "stop", "listen", "wait"],
    "hi": ["कोई नहीं", "कभी", "क्या", "क्यों", "कैसे", "सोचो", "एक रात", "पिछले", "आखिर", "सच", "सुनो", "रुको"],
}
DEPENDENT_STARTS = {
    "en": {"he", "she", "it", "this", "they", "that", "his", "her", "him", "them", "these", "those", "then", "so", "but", "and"},
    "hi": {"वह", "वो", "यह", "ये", "उसने", "उसकी", "उसका", "उसके", "उसे", "उन्होंने", "उनकी", "इसने", "इसकी", "तब", "फिर", "लेकिन", "और"},
}


def detect_lang(words) -> str:
    letters = [c for w in words for c in w.text if c.isalpha()]
    if not letters:
        return "en"
    return "hi" if sum(is_devanagari(c) for c in letters) / len(letters) > 0.3 else "en"


def _norm(t: str) -> str:
    return " ".join("".join(c for c in t.lower() if c == "'" or c.isspace() or unicodedata.category(c)[0] in "LMN").split())


# ------------------------------------------------------------------ segmenter
@dataclass
class Window:
    first: int                  # first / last word index (inclusive)
    last: int
    start: float                # clip times, padded into the neighbouring silence
    end: float
    score: float = 0.0
    parts: Dict[str, float] = field(default_factory=dict)
    hook_text: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start


def sentence_spans(words) -> List[Tuple[int, int]]:
    """[(first, last)] inclusive word indices per sentence."""
    out, a = [], 0
    for i in range(1, len(words) + 1):
        if i == len(words) or words[i].sentence != words[a].sentence:
            out.append((a, i - 1))
            a = i
    return out


def clip_times(words, a: int, b: int) -> Tuple[float, float]:
    """Clip bounds around words a..b, padded into the silence but never into the neighbours' speech."""
    start = words[a].start - PAD_BEFORE
    if a > 0:
        start = max(start, (words[a - 1].end + words[a].start) / 2)
    end = words[b].end + PAD_AFTER
    if b + 1 < len(words):
        end = min(end, (words[b].end + words[b + 1].start) / 2)
    return max(start, 0.0), end


def _text(words, a: int, b: int) -> str:
    return " ".join(w.text for w in words[a:b + 1])


def hook_score(first_sentence: str, lang: str, openers: Sequence[str]) -> float:
    s = first_sentence.strip()
    if s.endswith("?") or s.endswith("\uff1f"):
        return 1.0
    head = " ".join(_norm(s).split()[:2])
    if any(head == _norm(o) or head.startswith(_norm(o) + " ") or head.split(" ")[0] == _norm(o) for o in openers):
        return 0.9
    if any(c.isdigit() for c in s):
        return 0.8
    return 0.3


def pace_score(n_words: int, speech_seconds: float) -> float:
    wpm = n_words / max(speech_seconds, 1e-3) * 60.0
    if 130 <= wpm <= 170:
        return 1.0
    return max(0.0, 1.0 - (130 - wpm if wpm < 130 else wpm - 170) / 50.0)


def closure_score(last_sentence: str) -> float:
    s = last_sentence.strip()
    n = len(s.split())
    if s.endswith("?") or s.endswith("\uff1f"):
        return 1.0
    if s.endswith("\u2026") or s.endswith("..."):
        return 0.9
    if n <= 6:
        return 0.9
    if s.endswith("!"):
        return 0.7
    return 0.4


def find_candidates(words, min_s: float = 15.0, max_s: float = 55.0, *, lang: Optional[str] = None,
                    hooks: Optional[Sequence[str]] = None) -> List[Window]:
    """Every window that starts at a sentence start and ends at a sentence end, scored 0..1 (higher = better)."""
    if not 0 < min_s <= max_s <= MAX_SECONDS:
        raise ValueError(f"need 0 < min <= max <= {MAX_SECONDS:.0f} seconds, got {min_s}-{max_s}")
    lang = lang or detect_lang(words)
    openers = list(HOOK_OPENERS.get(lang, [])) + list(hooks or [])
    dep = DEPENDENT_STARTS.get(lang, set())
    sp = sentence_spans(words)
    mid = (min_s + max_s) / 2
    out: List[Window] = []
    for i, (a, _) in enumerate(sp):
        for j in range(i, len(sp)):
            b = sp[j][1]
            t0, t1 = clip_times(words, a, b)
            if t1 - t0 > max_s:
                break
            if t1 - t0 < min_s:
                continue
            first_s, last_s = _text(words, *sp[i]), _text(words, *sp[j])
            speech = sum(words[k].end - words[k].start for k in range(a, b + 1)) + 0.2 * (b - a)
            parts = {"hook": hook_score(first_s, lang, openers),
                     "pace": pace_score(b - a + 1, speech),
                     "closure": closure_score(last_s),
                     "fit": 1.0 - min(abs((t1 - t0) - mid) / max(mid, 1e-6), 1.0)}
            score = 0.35 * parts["hook"] + 0.20 * parts["pace"] + 0.30 * parts["closure"] + 0.15 * parts["fit"]
            if _norm(words[a].text) in dep:
                parts["dependency_penalty"] = 0.30
                score -= 0.30
            out.append(Window(a, b, t0, t1, round(score, 4), {k: round(v, 3) for k, v in parts.items()}, first_s[:90]))
    return out


def pick_top(cands: Sequence[Window], count: int, rank_fn: Optional[Callable[[List[Window]], Sequence[float]]] = None
             ) -> List[Window]:
    """Best `count` non-overlapping windows, returned in time order. rank_fn(cands) -> scores replaces the rule score."""
    pool = list(cands)
    if rank_fn:
        scores = list(rank_fn(pool))
        if len(scores) != len(pool):
            raise ValueError("rank_fn must return one score per candidate")
        for w, s in zip(pool, scores):
            w.score = float(s)
    chosen: List[Window] = []
    for w in sorted(pool, key=lambda w: (-w.score, w.start)):
        if len(chosen) == count:
            break
        if all(w.end <= c.start or w.start >= c.end for c in chosen):
            chosen.append(w)
    return sorted(chosen, key=lambda w: w.start)


def split_series(words, parts: int, max_s: float = MAX_SECONDS) -> List[Window]:
    """Split the whole script into `parts` clips at sentence ends, near-equal length, preferring cliffhanger endings."""
    sp = sentence_spans(words)
    if parts < 2:
        raise ValueError("--series needs at least 2 parts")
    if parts > len(sp):
        raise ValueError(f"cannot make {parts} parts from {len(sp)} sentences")
    t_start, t_end = clip_times(words, 0, len(words) - 1)
    ideal = (t_end - t_start) / parts
    cut_after: List[int] = []                           # index into sp of each part's last sentence
    prev = -1
    for k in range(1, parts):
        target = t_start + k * ideal
        best, best_s = None, -1e9
        for si in range(prev + 1, len(sp) - (parts - k)):
            dt = (words[sp[si][1]].end - target) / ideal
            if abs(dt) > 0.35 and best is not None:
                continue
            sc = closure_score(_text(words, *sp[si])) - 1.5 * abs(dt)
            if sc > best_s:
                best, best_s = si, sc
        cut_after.append(best)
        prev = best
    spans, a = [], 0
    for si in cut_after + [len(sp) - 1]:
        spans.append((sp[a][0], sp[si][1]))
        a = si + 1
    out = []
    for a_, b_ in spans:
        t0, t1 = clip_times(words, a_, b_)
        if t1 - t0 > max_s:
            raise ValueError(f"a part is {t1 - t0:.0f}s (> {max_s:.0f}s): use more --series parts")
        first = next(sp_ for sp_ in sp if sp_[0] == a_)
        last = next(sp_ for sp_ in sp if sp_[1] == b_)
        out.append(Window(a_, b_, t0, t1, closure_score(_text(words, *last)), {}, _text(words, *first)[:90]))
    return out


# ------------------------------------------------------------------ layout
def shorts_config(style_name: str) -> dict:
    """SHORTS_DEFAULTS deep-merged with the style's own `shorts:` block."""
    st = load_style(style_name)
    return _merge(SHORTS_DEFAULTS, st.get("shorts", {}) or {})


def clamp_region(region: dict, top: float, bottom: float) -> dict:
    r = dict(region)
    y = max(float(r["y"]), top)
    h = min(float(r["h"]), 1.0 - bottom - y)
    if h < 0.05:
        raise ValueError(f"text region y={r['y']} h={r['h']} leaves no room between the safe zones ({top}, {bottom})")
    r["y"], r["h"] = round(y, 4), round(h, 4)
    return r


def shorts_overrides(style_name: str, extra_overlays: Sequence[dict] = (), cfg: Optional[dict] = None) -> Tuple[dict, dict]:
    """-> (style overrides for the Compositor, merged shorts config)."""
    cfg = copy.deepcopy(cfg or shorts_config(style_name))
    st = load_style(style_name)
    zones = cfg.get("safe_zones", {}) or {}
    top, bottom = float(zones.get("top", 0.0)), float(zones.get("bottom", 0.0))
    base_region = _merge(st.get("text.region", {}) or {}, cfg["text"].get("region", {}) or {})
    base_region.setdefault("x", 0.07); base_region.setdefault("w", 0.86)
    base_region.setdefault("y", 0.5); base_region.setdefault("h", 0.22)
    text = dict(cfg["text"])
    text["region"] = clamp_region(base_region, top, bottom)
    ov: dict = {"size": cfg["size"], "fps": cfg["fps"], "text": text, "shorts": cfg}
    overlays = list(cfg["overlays"]) if "overlays" in cfg else list(st.get("overlays", []) or [])
    if "overlays" in cfg or extra_overlays:
        ov["overlays"] = overlays + list(extra_overlays)
    return ov, cfg


def part_overlay(n: int, total: int, cfg: dict, label: str = "Part {n}/{N}") -> dict:
    top = float((cfg.get("safe_zones") or {}).get("top", 0.12))
    return {"type": "text", "text": label.format(n=n, N=total), "size_pct": 3.2, "color": "#ffffff", "stroke": 3,
            "x": 0.5, "y": top + 0.04}


def title_suggestion(hook: str, limit: int = 60) -> str:
    t = hook.strip().rstrip(".\u0964\u0965!\u2026 ")
    if len(t) <= limit:
        return t
    cut = t[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(",;:- ") + "\u2026"


def slugify(text: str) -> str:
    s = re.sub(r"[^\w]+", "-", text.lower(), flags=re.UNICODE).strip("-")
    return s[:40] or "short"


# ------------------------------------------------------------------ orchestration
def plan_windows(plan: Plan, *, mode: str, count: int = 5, target: Tuple[float, float] = (25.0, 55.0), series: int = 0,
                 lang: Optional[str] = None, hooks: Optional[Sequence[str]] = None,
                 rank_fn: Optional[Callable] = None, max_s: float = MAX_SECONDS) -> List[Window]:
    words = plan.words
    if mode == "A":
        t0, t1 = 0.0, plan.duration
        if t1 > max_s:
            raise ValueError(f"the video is {t1:.0f}s; a Short is at most {max_s:.0f}s. Use --series N or --count N")
        return [Window(0, len(words) - 1, t0, t1, 1.0, {}, _text(words, *sentence_spans(words)[0])[:90])]
    if mode == "B":
        cands = find_candidates(words, target[0], target[1], lang=lang, hooks=hooks)
        if not cands:
            raise ValueError(f"no window of {target[0]:.0f}-{target[1]:.0f}s starts and ends on sentence boundaries")
        return pick_top(cands, count, rank_fn)
    if mode == "C":
        return split_series(words, series, max_s)
    raise ValueError(f"unknown mode {mode!r}")


def render_shorts(plan: Plan, windows: Sequence[Window], out_dir, *, slug: str = "short", mode: str = "A",
                  style_name: Optional[str] = None, tags: Sequence[str] = (), part_label: str = "Part {n}/{N}",
                  crf: int = 26, workers: Optional[int] = None, cover: bool = False, dry_run: bool = False,
                  cache_dir=".monovid_cache", progress=None, log=lambda *a: None) -> List[dict]:
    from .render import Compositor, load_env, render_video
    from .verify import verify_output
    style_name = style_name or plan.style
    ov0, cfg = shorts_overrides(style_name)
    W, H = (int(x) for x in cfg["size"].lower().split("x"))
    vplan = dataclasses.replace(plan, size=cfg["size"], fps=int(cfg["fps"]))
    out_dir = Path(out_dir)
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    env = None if dry_run else load_env(plan, cache_dir)
    tags = list(dict.fromkeys(list(cfg.get("hashtags", [])) + list(tags)))
    manifest: List[dict] = []
    for k, w in enumerate(windows, 1):
        ov = ov0
        if mode == "C":
            ov, _ = shorts_overrides(style_name, [part_overlay(k, len(windows), cfg, part_label)], cfg)
        path = out_dir / f"{slug}_{k:02d}.mp4"
        if w.duration > MAX_SECONDS + 1e-6:
            raise ValueError(f"{path.name} would be {w.duration:.0f}s (> {MAX_SECONDS:.0f}s)")
        log(f"{path.name}: {w.start:.1f}-{w.end:.1f}s ({w.duration:.1f}s) score {w.score}")
        render_video(vplan, path, env=env, start=w.start, end=w.end, workers=workers, crf=crf, abitrate="128k",
                     dry_run=dry_run, progress=progress, style_overrides=ov, clip=(w.start, w.end), cache_dir=cache_dir)
        entry = {"file": str(path), "start": round(w.start, 3), "end": round(w.end, 3), "duration": round(w.duration, 3),
                 "hook_text": w.hook_text, "score": w.score, "score_parts": w.parts,
                 "title_suggestion": title_suggestion(w.hook_text) + (f" (Part {k}/{len(windows)})" if mode == "C" else ""),
                 "hashtags": tags}
        if not dry_run:
            info = verify_output(path, W - W % 2, H - H % 2, vplan.fps, w.duration)
            entry["verified"] = {"video": info["video"], "audio": info["audio"], "size_mb": info["size_mb"]}
            if cover:
                big = dataclasses.replace(vplan, size="2160x3840")
                comp = Compositor(big, env, {**ov, "size": "2160x3840"}, (w.start, w.end))
                png = path.with_suffix(".cover.png")
                comp.frame(min(w.start + 1.5, w.start + w.duration / 3)).save(png)
                entry["cover"] = str(png)
        manifest.append(entry)
    if not dry_run:
        (out_dir / "shorts_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest
