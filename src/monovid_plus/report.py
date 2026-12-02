"""Pre-publish engagement report, computed only from files we already have (words, scenes, audio)."""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from .analysis import Envelope
from .data import Plan
from .style import load_style


@dataclass
class Flag:
    kind: str
    start: float
    end: float
    msg: str
    severity: str = "warn"      # info | warn


@dataclass
class Report:
    duration: float
    flags: List[Flag] = field(default_factory=list)
    wpm_series: List[tuple] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    blocks: List[dict] = field(default_factory=list)
    scene_marks: List[float] = field(default_factory=list)


def _ts(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _merge(flags: List[Flag], kind: str, gap: float = 11.0) -> List[Flag]:
    out, mine = [], sorted((f for f in flags if f.kind == kind), key=lambda f: f.start)
    for f in mine:
        if out and f.start - out[-1].end <= gap:
            out[-1].end = max(out[-1].end, f.end)
        else:
            out.append(Flag(f.kind, f.start, f.end, f.msg, f.severity))
    return out


def analyse(plan: Plan, env: Optional[Envelope] = None, wordlist: Optional[str] = None, comp=None) -> Report:
    st = load_style(plan.style)
    rules = st.get("rules", {}) or {}
    words, dur = plan.words, plan.duration
    R = Report(dur, scene_marks=[s["start"] for s in plan.scenes])
    lo, hi = (rules.get("wpm_range") or [90, 175])
    # --- speech rate: rolling 30 s window, step 10 s
    raw: List[Flag] = []
    starts = np.array([w.start for w in words])
    for t0 in np.arange(0, max(dur - 5, 1), 10.0):
        t1 = min(t0 + 30, dur)
        n = int(((starts >= t0) & (starts < t1)).sum())
        wpm = n / max((t1 - t0) / 60, 1e-6)
        R.wpm_series.append((float(t0), wpm))
        if t1 - t0 >= 20 and n > 0 and not (lo <= wpm <= hi):
            raw.append(Flag("speech_rate", t0, t1, f"{wpm:.0f} wpm (target {lo}-{hi})"))
    R.flags += _merge(raw, "speech_rate")
    # --- visual stillness + pauses (sampled at 10 Hz from the real compositor keys)
    max_static = float(rules.get("max_static_seconds", 8))
    if comp is None:
        from .render import Compositor
        comp = Compositor(plan, env)
    last, since, still = None, 0.0, []
    for k in range(int(dur * 10)):
        t = k / 10
        key = comp.state_key(t, visual_only=True)
        if key != last:
            if last is not None and t - since > max_static:
                still.append(Flag("stillness", since, t, f"nothing on screen changed for {t - since:.1f}s (limit {max_static:g}s)"))
            last, since = key, t
    if dur - since > max_static:
        still.append(Flag("stillness", since, dur, f"nothing on screen changed for {dur - since:.1f}s (limit {max_static:g}s)"))
    R.flags += still
    pause_thr = float(rules.get("pause_flag", 2.5))
    for a, b in zip(words, words[1:]):
        if b.start - a.end >= pause_thr:
            quiet = not any(f.start < b.start and f.end > a.end + 0.5 for f in still) and True
            R.flags.append(Flag("pause", a.end, b.start, f"{b.start - a.end:.1f}s pause" +
                                (" with no visual change" if not quiet else ""), "info" if quiet else "warn"))
    # --- hook
    first = [w for w in words if w.start < 30]
    lead = words[0].start if words else 0
    hook_wpm = len(first) / 0.5 if first else 0
    text30 = " ".join(w.text for w in first)
    has_q, has_num = "?" in text30, bool(re.search(r"\d", text30))
    R.summary["hook"] = {"lead_silence_s": round(lead, 2), "wpm_first_30s": round(hook_wpm), "question": has_q,
                         "number": has_num}
    if lead > 2.0:
        R.flags.append(Flag("hook", 0, lead, f"{lead:.1f}s of silence before the first word (> 2 s)"))
    if hook_wpm and hook_wpm < lo:
        R.flags.append(Flag("hook", 0, 30, f"slow start: {hook_wpm:.0f} wpm in the first 30 s"))
    if not has_q and not has_num:
        R.flags.append(Flag("hook", 0, 30, "no question or concrete number in the first 30 s", "info"))
    # --- energy
    if env is not None:
        db, hop = env.db, env.hop
        spd = np.percentile(db, 60)
        raw = []
        for t0 in np.arange(0, max(dur - 20, 1), 10.0):
            seg = db[int(t0 / hop):int((t0 + 20) / hop)]
            seg = seg[seg > spd - 12]
            if len(seg) > 50 and float(np.std(seg)) < 2.0:
                raw.append(Flag("flat_energy", t0, t0 + 20, f"flat delivery (loudness varies only {np.std(seg):.1f} dB)"))
        R.flags += [f for f in _merge(raw, "flat_energy") if f.end - f.start >= 40]
    # --- vocabulary difficulty
    if wordlist and Path(wordlist).exists():
        known = {w.strip().lower() for w in Path(wordlist).read_text(encoding="utf-8").split() if w.strip()}
        norm = lambda w: re.sub(r"[^a-z']", "", w.lower())
        unk = np.array([1 if (len(norm(w.text)) >= 4 and norm(w.text) not in known) else 0 for w in words])
        raw = []
        for t0 in np.arange(0, max(dur - 30, 1), 30.0):
            m = (starts >= t0) & (starts < t0 + 60)
            if m.sum() > 20 and unk[m].mean() * 100 > float(rules.get("max_unknown_pct", 18)):
                raw.append(Flag("vocab", t0, t0 + 60, f"{unk[m].mean() * 100:.0f}% words outside the word list"))
        R.flags += _merge(raw, "vocab", 31.0)
        R.summary["unknown_word_pct"] = round(float(unk.mean() * 100), 1)
    R.summary.update(words=len(words), minutes=round(dur / 60, 1), avg_wpm=round(len(words) / max(dur / 60, 1e-6)),
                     scenes=len(plan.scenes), flags=len(R.flags))
    R.flags.sort(key=lambda f: f.start)
    if dur > 600:                                     # long-form: one row per 5 minutes
        for t0 in np.arange(0, dur, 300.0):
            t1 = min(t0 + 300, dur)
            n = int(((starts >= t0) & (starts < t1)).sum())
            R.blocks.append({"range": f"{_ts(t0)}-{_ts(t1)}", "wpm": round(n / max((t1 - t0) / 60, 1e-6)),
                             "flags": sum(1 for f in R.flags if f.start < t1 and f.end > t0 and f.severity == "warn")})
    return R


def to_markdown(R: Report, title: str = "Pre-publish report") -> str:
    s = R.summary
    out = [f"# {title}", "", f"{s['minutes']} min · {s['words']} words · avg {s['avg_wpm']} wpm · {s['scenes']} scenes · "
           f"**{sum(f.severity == 'warn' for f in R.flags)} warnings**, {sum(f.severity == 'info' for f in R.flags)} notes", ""]
    h = s["hook"]
    out += ["## Hook (first 30 s)", f"- leading silence {h['lead_silence_s']} s · {h['wpm_first_30s']} wpm · "
            f"question: {'yes' if h['question'] else 'no'} · number: {'yes' if h['number'] else 'no'}", ""]
    if R.blocks:
        out += ["## Long-form pace (per 5 min)", "", "| minutes | wpm | warnings |", "|---|---|---|"]
        out += [f"| {b['range']} | {b['wpm']} | {b['flags']} |" for b in R.blocks] + [""]
    out += ["## Flags", ""]
    if not R.flags:
        out.append("None.")
    for f in R.flags:
        out.append(f"- **{_ts(f.start)}-{_ts(f.end)}** `{f.kind}` {'(note) ' if f.severity == 'info' else ''}{f.msg}")
    return "\n".join(out) + "\n"


_COL = {"speech_rate": "#f59e0b", "stillness": "#ef4444", "pause": "#3b82f6", "hook": "#a855f7",
        "flat_energy": "#14b8a6", "vocab": "#ec4899"}


def to_html(R: Report, title: str = "Pre-publish report") -> str:
    strip = "".join(f'<div class="f" title="{html.escape(f.kind + ": " + f.msg)}" style="left:{f.start / R.duration * 100:.3f}%;'
                    f'width:{max((f.end - f.start) / R.duration * 100, 0.25):.3f}%;background:{_COL.get(f.kind, "#888")};'
                    f'top:{["speech_rate", "stillness", "pause", "hook", "flat_energy", "vocab"].index(f.kind) * 14}px"></div>'
                    for f in R.flags)
    ticks = "".join(f'<i style="left:{t / R.duration * 100:.3f}%"></i>' for t in R.scene_marks)
    legend = "".join(f'<span><b style="background:{c}"></b>{k}</span>' for k, c in _COL.items())
    md = html.escape(to_markdown(R, title))
    return (f"<!doctype html><meta charset=utf-8><title>{html.escape(title)}</title><style>"
            "body{font:14px system-ui;max-width:980px;margin:24px auto;padding:0 12px}"
            ".strip{position:relative;height:96px;background:#eee;border-radius:6px;overflow:hidden}"
            ".f{position:absolute;height:12px;border-radius:2px;opacity:.9}.strip i{position:absolute;top:0;bottom:0;width:1px;background:#0002}"
            ".lg span{margin-right:14px}.lg b{display:inline-block;width:10px;height:10px;margin-right:4px}"
            "pre{white-space:pre-wrap;background:#f7f7f7;padding:12px;border-radius:6px}</style>"
            f"<h2>{html.escape(title)}</h2><div class=strip>{ticks}{strip}</div><p class=lg>{legend}</p><pre>{md}</pre>")
