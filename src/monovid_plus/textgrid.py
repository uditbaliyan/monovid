"""Import an alignment you made elsewhere (MFA TextGrid) instead of installing MFA here.

Idea from storyframe's adapter: robust word-tier selection, strict interval validation, actionable errors,
and a diff against the script when the two disagree. Timestamps are never invented or shifted silently:
the only shift is an explicit --time-offset.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from monovid.align import Times, _norm

from .align import AlignmentError

SILENCE = frozenset({"", "sil", "sp", "silence", "<eps>", "<sil>", "{sil}", "<p:>", "#"})
_PHONE = re.compile(r"phone|phoneme|phn", re.I)
_WORD = re.compile(r"(^|[\s\-_:/])words?$", re.I)
_EPS = 1e-6
UNK = "<unk>"


class TextGridError(AlignmentError):
    pass


@dataclass
class TGWords:
    words: List[Tuple[str, float, float]]
    tier: str
    xmin: float
    xmax: float
    warnings: List[str] = field(default_factory=list)


def _open(path: Path):
    try:
        from praatio import textgrid
    except ImportError as e:
        raise TextGridError("TextGrid import needs praatio: pip install praatio") from e
    try:
        return textgrid.openTextgrid(str(path), includeEmptyIntervals=True)
    except Exception as e:                       # praatio raises several unrelated types on malformed input
        raise TextGridError(f"cannot parse TextGrid {path}: {type(e).__name__}: {e}") from e


def select_word_tier(tier_names: List[str], interval_tiers: List[str], explicit: Optional[str]):
    listing = ", ".join(repr(n) for n in tier_names) or "(none)"
    if explicit is not None:
        if explicit in interval_tiers:
            return explicit, []
        ci = [n for n in interval_tiers if n.lower() == explicit.lower()]
        if len(ci) == 1:
            return ci[0], []
        if explicit in tier_names:
            raise TextGridError(f"tier {explicit!r} is not an interval tier. Interval tiers: {interval_tiers}")
        raise TextGridError(f"word tier {explicit!r} not found. Tiers in file: {listing}")
    if not interval_tiers:
        raise TextGridError(f"TextGrid has no interval tiers. Tiers in file: {listing}")
    named = [n for n in interval_tiers if _WORD.search(n.strip())]
    if len(named) == 1:
        return named[0], []
    if len(named) > 1:
        raise TextGridError(f"ambiguous word tier: several tiers look like word tiers ({named}), e.g. one per speaker. "
                            "Choose one with --textgrid-tier.")
    non_phone = [n for n in interval_tiers if not _PHONE.search(n)]
    if len(interval_tiers) == 1 and len(non_phone) == 1:
        return non_phone[0], [f"tier {non_phone[0]!r} is the only interval tier; assuming it holds words"]
    raise TextGridError(f"cannot identify the word tier safely. Interval tiers: {interval_tiers}. "
                        "Expected a tier named 'words' (or '<speaker> - words'). Choose one with --textgrid-tier.")


def read_textgrid(path, tier: Optional[str] = None, silence: Optional[Iterable[str]] = None) -> TGWords:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"TextGrid not found: {path}")
    tg = _open(path)
    interval = [n for n in tg.tierNames if tg.getTier(n).tierType == "IntervalTier"]
    name, warns = select_word_tier(list(tg.tierNames), interval, tier)
    sil = {s.strip().lower() for s in (SILENCE if silence is None else silence)}
    xmin, xmax = float(tg.minTimestamp), float(tg.maxTimestamp)
    words, prev_end, prev_label = [], None, None
    for iv in tg.getTier(name).entries:
        s, e, label = float(iv.start), float(iv.end), (iv.label or "").strip()
        if e < s:
            raise TextGridError(f"interval {label!r} ends before it starts ({s:.3f}s > {e:.3f}s) in tier {name!r}")
        if s < xmin - _EPS or e > xmax + _EPS:
            raise TextGridError(f"interval {label!r} [{s:.3f}, {e:.3f}] lies outside the TextGrid bounds [{xmin:.3f}, {xmax:.3f}]")
        if prev_end is not None and s < prev_end - _EPS:
            raise TextGridError(f"intervals overlap or are out of order: {prev_label!r} ends at {prev_end:.3f}s "
                                f"but {label!r} starts at {s:.3f}s")
        prev_end, prev_label = e, label
        if label.lower() in sil:
            continue
        if e - s <= 0:
            warns.append(f"dropped zero-length word {label!r} at {s:.3f}s")
            continue
        words.append((label, s, e))
    if not words:
        raise TextGridError(f"tier {name!r} contains no spoken words after removing silence labels")
    n_unk = sum(1 for w in words if w[0] == UNK)
    if n_unk:
        warns.append(f"{n_unk} '<unk>' labels (words unknown to the MFA dictionary): their times are used, "
                     "the text is taken from your script")
    return TGWords(words, name, xmin, xmax, warns)


def diff_report(script_words: List[str], hyp: List[str], hyp_t: List[Tuple[float, float]], limit: int = 15) -> List[str]:
    """Human-readable differences between the script and the aligned words, with times."""
    a = [_norm(w) for w in script_words]
    sm = difflib.SequenceMatcher(None, a, hyp, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        when = hyp_t[min(j1, len(hyp_t) - 1)][0] if hyp_t else 0.0
        kind = {"replace": "differs", "delete": "in script only", "insert": "in TextGrid only"}[tag]
        out.append(f"near {when:.2f}s [{kind}]: script={' '.join(script_words[i1:i2]) or '(nothing)'!r} "
                   f"textgrid={' '.join(hyp[j1:j2]) or '(nothing)'!r}")
    return out[:limit] + ([f"(+{len(out) - limit} more)"] if len(out) > limit else [])


def match_with_unk(script_words: List[str], hyp: List[str], hyp_t) -> Times:
    """Sequence-match script words to TextGrid words; `<unk>` stretches of equal length map one-to-one."""
    a = [_norm(w) for w in script_words]
    sm = difflib.SequenceMatcher(None, a, hyp, autojunk=False)
    out: Times = [None] * len(script_words)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                out[i1 + k] = hyp_t[j1 + k]
        elif tag == "replace" and (i2 - i1) == (j2 - j1) and all(h in ("unk", "") for h in hyp[j1:j2]):
            for k in range(i2 - i1):
                out[i1 + k] = hyp_t[j1 + k]
    return out


class TextGridAligner:
    name = "textgrid"

    def __init__(self, path, tier: Optional[str] = None, offset: float = 0.0, tolerance: float = 0.5, log=print):
        self.path, self.tier, self.offset, self.tol, self.log = Path(path), tier, offset, tolerance, log
        self.diffs: List[str] = []

    def align(self, words: List[str], audio_path, duration: float) -> Times:
        tg = read_textgrid(self.path, self.tier)
        for w in tg.warnings:
            self.log("textgrid:", w)
        ws = [(t, s + self.offset, e + self.offset) for t, s, e in tg.words]
        bad = next((w for w in ws if w[1] < 0), None)
        if bad:
            raise TextGridError(f"time offset {self.offset:+.3f}s moves word {bad[0]!r} before 0s; the offset is wrong for this audio")
        last = ws[-1][2]
        if last > duration + self.tol:
            raise TextGridError(f"last word ends at {last:.3f}s but the audio is only {duration:.3f}s long (tolerance {self.tol}s). "
                                "Wrong audio file, or a time offset is needed (--time-offset)")
        if abs(tg.xmax + self.offset - duration) > max(self.tol, 1.0):
            self.log(f"textgrid: warning: TextGrid length {tg.xmax + self.offset:.1f}s differs from the audio ({duration:.1f}s); "
                     "are they from the same recording?")
        hyp = [_norm(t) for t, _, _ in ws]
        hyp_t = [(s, e) for _, s, e in ws]
        res = match_with_unk(words, hyp, hyp_t)
        if sum(r is not None for r in res) < len(words):
            self.diffs = diff_report(words, hyp, hyp_t)
        return res
