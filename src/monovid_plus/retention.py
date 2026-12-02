"""Map a YouTube audience-retention curve back onto the scene plan.

Accepts (a) CSV with a relative-time column and an audience-watch-ratio column - header names are
matched loosely (e.g. elapsedVideoTimeRatio / audienceWatchRatio from the Analytics API, or a Studio
export) - or (b) the Analytics API JSON response ({columnHeaders, rows}). Fetching from the API itself
needs OAuth and is intentionally not built in; export the report and point this at the file."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np

from .data import Plan


def load_curve(path) -> List[Tuple[float, float]]:
    p = Path(path)
    if p.suffix.lower() == ".json":
        d = json.loads(p.read_text(encoding="utf-8"))
        heads = [h["name"] if isinstance(h, dict) else h for h in d["columnHeaders"]]
        rows = d["rows"]
    else:
        with open(p, newline="", encoding="utf-8-sig") as f:
            r = list(csv.reader(f))
        heads, rows = r[0], [[float(x.strip().rstrip("%")) if x.strip() else float("nan") for x in row] for row in r[1:] if row]
    low = [h.lower() for h in heads]
    ti = next((i for i, h in enumerate(low) if "time" in h or "elapsed" in h), 0)
    ri = next((i for i, h in enumerate(low) if "watch" in h or "retention" in h or "audience" in h), 1)
    curve = sorted((float(r[ti]), float(r[ri])) for r in rows)
    mx = max(c[0] for c in curve)
    if mx > 1.5:                                  # percentages -> ratios
        curve = [(a / 100.0, b) for a, b in curve]
    if max(c[1] for c in curve) > 3:              # watch ratio given as percent
        curve = [(a, b / 100.0) for a, b in curve]
    return curve


def map_to_scenes(plan: Plan, curve) -> List[dict]:
    xs = np.array([c[0] for c in curve]) * plan.duration
    ys = np.array([c[1] for c in curve])
    at = lambda t: float(np.interp(t, xs, ys))
    rows = []
    for s in plan.scenes:
        a, b = at(s["start"]), at(s["end"])
        text = " ".join(w.text for w in plan.words[s["first_word"]:min(s["first_word"] + 8, s["last_word"] + 1)])
        rows.append({"scene": s["id"], "start": s["start"], "end": s["end"], "ret_start": a, "ret_end": b,
                     "drop": a - b, "style": s["style"], "reason": s["reason"], "text": text})
    return rows


def to_markdown(rows, duration: float, top: int = 10) -> str:
    n = len(rows)
    out = [f"# Retention by scene ({n} scenes, {duration / 60:.1f} min)", "",
           "Treat small differences as noise unless the same pattern repeats across several videos.", "",
           "| scene | time | retention start -> end | drop | why scene starts | first words |", "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["drop"])[:top]:
        out.append(f"| {r['scene']} | {int(r['start'] // 60)}:{int(r['start'] % 60):02d} | {r['ret_start']:.0%} -> {r['ret_end']:.0%} "
                   f"| **{r['drop'] * 100:.1f} pts** | {r['reason']} | {r['text']} |")
    by: dict = {}
    for r in rows:
        by.setdefault(r["reason"], []).append(r["drop"] / max(r["end"] - r["start"], 1) * 60)
    out += ["", "## Average drop per minute by scene type", ""] + [f"- {k}: {np.mean(v) * 100:.1f} pts/min over {len(v)} scenes"
                                                                  for k, v in sorted(by.items())]
    return "\n".join(out) + "\n"
