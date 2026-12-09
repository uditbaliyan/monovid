"""Caption grouping with scored break points (idea from storyframe, adapted to monovid+ words).

Pages are contiguous slices of the timed word list; timestamps are never modified. A segment (one
sentence / speaker turn / paragraph, cut at real pauses) that does not fit the limits is split into the
fewest balanced chunks, choosing each cut by score:
  + a comma/semicolon/dash before the cut   + a real pause at the cut
  - ending a page on a function word ("the", "of", "to" ...)   - a 1-word orphan page
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

_WEAK = ",;:\u2014\u2013-"
_CLOSERS = "\"'\u201d\u2019)]}\u00bb"
FUNCTION_WORDS = {"a", "an", "the", "of", "to", "in", "on", "at", "for", "and", "but", "or", "with", "by",
                  "from", "as", "my", "your", "his", "her", "our", "their", "that", "this", "is", "are", "was",
                  "so", "if", "than", "into", "about",
                  # Hindi postpositions / conjunctions: the phrase continues on the next page
                  "\u0915\u093e", "\u0915\u0940", "\u0915\u0947", "\u092e\u0947\u0902", "\u092a\u0930", "\u0938\u0947",
                  "\u0915\u094b", "\u0928\u0947", "\u0914\u0930", "\u0915\u093f", "\u092f\u093e"}

PRESETS = {
    "phrase": dict(max_words=7, max_chars=44, max_duration=4.5, break_gap=0.6),
    "sentence": dict(max_words=16, max_chars=96, max_duration=9.0, break_gap=0.9),
    "short_form": dict(max_words=4, max_chars=26, max_duration=2.8, break_gap=0.45),
    "word": dict(max_words=1, max_chars=40, max_duration=None, break_gap=10.0),
}


def ends_weak(text: str) -> bool:
    t = text.rstrip(_CLOSERS)
    return bool(t) and t[-1] in _WEAK


def _bare(text: str) -> str:
    return text.lower().strip(".,;:!?\"'\u201c\u201d\u2018\u2019()")


def _chars(ws: Sequence) -> int:
    return sum(len(w.text) for w in ws) + len(ws) - 1


def _fits(ws, max_words, max_chars, max_duration) -> bool:
    if len(ws) <= 1:
        return True
    if len(ws) > max_words:
        return False
    if max_chars and _chars(ws) > max_chars:
        return False
    return not max_duration or (ws[-1].end - ws[0].start) <= max_duration


def _choose_cuts(ws, k: int, cum: List[int], max_words: int) -> List[int]:
    n, total = len(ws), cum[-1]
    cuts, prev = [], 0
    for j in range(1, k):
        ideal = total * j / k
        best, best_score = None, math.inf
        for c in range(prev + 1, n - (k - j) + 1):
            score = abs(cum[c] - ideal) / (total / k) * 2.0
            last = ws[c - 1].text
            if ends_weak(last):
                score -= 1.5
            if _bare(last) in FUNCTION_WORDS:
                score += 1.5
            if max_words > 1 and (c - prev < 2 or (j == k - 1 and n - c < 2)):
                score += 2.0
            score -= min(max(ws[c].start - ws[c - 1].end, 0.0), 0.5) * 4.0
            if score < best_score:
                best, best_score = c, score
        cuts.append(best)
        prev = best
    return cuts


def _split(ws, max_words, max_chars, max_duration) -> List[Tuple[int, int]]:
    n = len(ws)
    if _fits(ws, max_words, max_chars, max_duration):
        return [(0, n)]
    if max_words == 1:
        return [(i, i + 1) for i in range(n)]
    cum = [0]
    for w in ws:
        cum.append(cum[-1] + len(w.text) + 1)
    k = max(2, math.ceil(n / max_words))
    if max_chars:
        k = max(k, math.ceil(_chars(ws) / max_chars))
    if max_duration:
        k = max(k, math.ceil((ws[-1].end - ws[0].start) / max_duration))
    while k < n:
        cuts = [0] + _choose_cuts(ws, k, cum, max_words) + [n]
        spans = list(zip(cuts, cuts[1:]))
        if all(_fits(ws[a:b], max_words, max_chars, max_duration) for a, b in spans):
            return spans
        k += 1
    return [(i, i + 1) for i in range(n)]


def build_pages(words, max_words: int = 6, break_gap: float = 0.6, by_sentence: bool = True,
                by_speaker: bool = True, by_paragraph: bool = True, min_words: int = 2,
                max_chars: Optional[int] = None, max_duration: Optional[float] = None) -> List[Tuple[int, int]]:
    """-> [(first_index, last_index_exclusive)] covering all words, in order."""
    n = len(words)
    segs, a = [], 0
    for i in range(1, n + 1):
        cut = i == n
        if not cut:
            p, c, size = words[i - 1], words[i], i - a
            cut = ((by_sentence and c.sentence != p.sentence and size >= min_words)
                   or (c.start - p.end > break_gap and size >= min_words)
                   or (by_speaker and c.speaker != p.speaker)
                   or (by_paragraph and c.paragraph != p.paragraph))
        if cut:
            segs.append((a, i))
            a = i
    pages: List[Tuple[int, int]] = []
    for a, b in segs:
        for x, y in _split(words[a:b], max_words, max_chars, max_duration):
            pages.append((a + x, a + y))
    return pages
