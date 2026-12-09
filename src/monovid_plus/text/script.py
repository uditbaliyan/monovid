"""Script-aware text helpers (Devanagari first, safe for every script).

* ``graphemes``       - user-perceived characters. Dependency-free: a base letter plus its marks
                        (matras, nukta, anusvara ...), and virama-joined conjuncts (क्ष, श्र) stay whole.
* ``normalize``       - NFC (merges ज + ़ and the precomposed ज़ into one form) and optional digit mapping.
* ``strip_nonword``   - removes punctuation but KEEPS combining marks. ``re``'s ``\\w`` drops matras and
                        viramas, which turned ``नहीं`` into ``नह``.
* ``split_runs``      - splits a token into runs of one script, so Hinglish glued together renders both scripts.
"""
from __future__ import annotations

import unicodedata
from typing import List, Tuple

SENT_END_CHARS = ".!?\u2026\u0964\u0965"          # . ! ? ... + danda and double danda
_ZW = {"\u200c", "\u200d"}                          # ZWNJ / ZWJ keep a cluster together
_DIGIT_MAP = str.maketrans("0123456789", "\u0966\u0967\u0968\u0969\u096a\u096b\u096c\u096d\u096e\u096f")
_WESTERN = {ord(c): str(i) for i, c in enumerate("\u0966\u0967\u0968\u0969\u096a\u096b\u096c\u096d\u096e\u096f")}


def is_devanagari(ch: str) -> bool:
    return "\u0900" <= ch <= "\u097f" or "\ua8e0" <= ch <= "\ua8ff"


def needs_clusters(text: str) -> bool:
    """True when the text has combining marks / joiners, i.e. code points != visible characters."""
    return any(unicodedata.category(c)[0] == "M" or c in _ZW for c in text)


def graphemes(text: str) -> List[str]:
    out: List[str] = []
    join_next = False
    for ch in text:
        glue = unicodedata.category(ch)[0] == "M" or ch in _ZW
        if out and (glue or join_next):
            out[-1] += ch
        else:
            out.append(ch)
        join_next = unicodedata.combining(ch) == 9 or ch == "\u200d"      # virama / ZWJ: next letter joins
    return out


def normalize(text: str, digits: str = "keep") -> str:
    """NFC; digits = keep | devanagari | western."""
    t = unicodedata.normalize("NFC", text)
    if digits == "devanagari":
        t = t.translate(_DIGIT_MAP)
    elif digits == "western":
        t = t.translate(_WESTERN)
    elif digits != "keep":
        raise ValueError(f"digits must be keep|devanagari|western, got {digits!r}")
    return t


def strip_nonword(text: str, keep: str = "'") -> str:
    """Drop punctuation/symbols/spaces; keep letters, digits, combining marks and `keep`."""
    return "".join(c for c in text if c in keep or unicodedata.category(c)[0] in "LMN" or c in _ZW)


def run_script(ch: str) -> str:
    if is_devanagari(ch) or ch in _ZW:
        return "deva"
    cat = unicodedata.category(ch)
    if cat[0] == "L" or cat[0] == "M":
        return "latin"                                   # any other letter: first font that covers it
    return ""                                            # digits, punctuation, spaces: take the neighbour's


def split_runs(text: str) -> List[Tuple[str, str]]:
    """[(script, run)] - neutral characters join the run before them (or the first run)."""
    runs: List[Tuple[str, str]] = []
    pending = ""
    for g in graphemes(text):
        s = run_script(g[0])
        if not s:
            if runs:
                runs[-1] = (runs[-1][0], runs[-1][1] + g)
            else:
                pending += g
            continue
        if runs and runs[-1][0] == s:
            runs[-1] = (s, runs[-1][1] + pending + g)
        else:
            runs.append((s, pending + g))
        pending = ""
    if pending:
        runs.append(("", pending))
    return runs


def ends_sentence(token: str, closers: str = "\"')]\u201d\u2019") -> bool:
    t = token.rstrip(closers)
    return bool(t) and t[-1] in SENT_END_CHARS
