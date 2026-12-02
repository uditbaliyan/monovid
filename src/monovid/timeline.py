"""Stage 4: combine word timestamps with topic spans into a time table."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from .align import Times
from .parser import ParsedScript


@dataclass
class Segment:
    query: str
    start: float
    end: float
    paragraph: int
    image: Optional[Path] = None


def fill_missing(times: Times, duration: float) -> List[tuple]:
    """Interpolate words the aligner couldn't place."""
    n = len(times)
    out = list(times)
    known = [i for i, t in enumerate(times) if t is not None]
    if not known:
        step = duration / max(n, 1)
        return [(i * step, (i + 1) * step) for i in range(n)]

    def spread(lo, hi, t0, t1):
        t1 = max(t0, t1)
        k = hi - lo
        for m in range(k):
            out[lo + m] = (t0 + (t1 - t0) * m / k, t0 + (t1 - t0) * (m + 1) / k)

    spread(0, known[0], 0.0, times[known[0]][0])
    for a, b in zip(known, known[1:]):
        if b - a > 1:
            spread(a + 1, b, times[a][1], times[b][0])
    spread(known[-1] + 1, n, times[known[-1]][1], duration)
    return out


def build_timeline(parsed: ParsedScript, word_times: Times, duration: float,
                   image_for: Callable[[str], Optional[Path]]) -> List[Segment]:
    wt = fill_missing(word_times, duration)
    spans = []  # merge adjacent spans with the same topic in the same paragraph
    for sp in parsed.spans:
        if spans and spans[-1].paragraph == sp.paragraph and spans[-1].query.lower() == sp.query.lower():
            spans[-1].end_word = sp.end_word
        else:
            spans.append(type(sp)(sp.query, sp.start_word, sp.end_word, sp.paragraph, sp.line))

    starts = []
    prev = 0.0
    for i, sp in enumerate(spans):
        s = 0.0 if i == 0 else max(prev, wt[sp.start_word][0])
        starts.append(min(s, duration))
        prev = starts[-1]

    segs = []
    for i, sp in enumerate(spans):
        end = starts[i + 1] if i + 1 < len(spans) else duration
        segs.append(Segment(sp.query, starts[i], end, sp.paragraph, image_for(sp.query)))
    return segs
