"""Font stack: ordered font list; each word picks the first font that covers its characters.

Names are resolved against: the style pack's own dir, $MONOVID_FONT_DIR, ./fonts, and system font dirs
(case-insensitive, extension-insensitive). Latin text can use the brand font while Devanagari/Arabic
fall back automatically to a font that has those glyphs. Complex scripts need Pillow built with libraqm.
"""
from __future__ import annotations

import os
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from PIL import ImageFont, features

_SYS_DIRS = ["/usr/share/fonts", "/usr/local/share/fonts", str(Path.home() / ".fonts"),
             str(Path.home() / ".local/share/fonts"), "/System/Library/Fonts", "/Library/Fonts",
             "C:/Windows/Fonts"]
_EXT = (".ttf", ".otf", ".ttc")
HAS_RAQM = features.check("raqm")
_DEFAULT_TAIL = ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "FreeSansBold.ttf", "FreeSans.ttf",
                 "NotoSansDevanagari-Bold.ttf", "NotoSerifDevanagari-Bold.ttf", "NotoSansDevanagari-Regular.ttf",
                 "NotoSansDevanagari.ttf", "NotoSerifDevanagari-Regular.ttf", "FreeSerifBold.ttf", "FreeSerif.ttf",
                 "NirmalaB.ttf", "Nirmala.ttf", "mangal.ttf", "DevanagariMT.ttc",   # Windows / macOS names (not verified here)
                 "NotoSansArabic-Bold.ttf", "Arial.ttf", "Helvetica.ttc"]


@lru_cache(maxsize=1)
def _index(extra: tuple) -> Dict[str, str]:
    idx: Dict[str, str] = {}
    dirs = list(extra) + [os.environ.get("MONOVID_FONT_DIR", ""), "fonts"] + _SYS_DIRS
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            for f in files:
                if f.lower().endswith(_EXT):
                    idx.setdefault(f.lower(), os.path.join(root, f))
    return idx


def resolve(name: str, extra_dirs: Sequence[str] = ()) -> Optional[str]:
    if os.path.isfile(name):
        return name
    idx = _index(tuple(extra_dirs))
    low = name.lower()
    if low in idx:
        return idx[low]
    stem = os.path.splitext(low)[0]
    for ext in _EXT:
        if stem + ext in idx:
            return idx[stem + ext]
    return None


@lru_cache(maxsize=256)
def _cmap(path: str) -> frozenset:
    try:
        from fontTools.ttLib import TTFont, TTCollection
        f = TTCollection(path).fonts[0] if path.lower().endswith(".ttc") else TTFont(path, lazy=True)
        return frozenset(f.getBestCmap().keys())
    except Exception:
        return frozenset()


@lru_cache(maxsize=512)
def _font(path: str, size: int):
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM if HAS_RAQM else ImageFont.Layout.BASIC)


def _needed(text: str):
    return {ord(c) for c in text if not c.isspace() and unicodedata.category(c)[0] in "LNM"} or {ord("a")}


class FontStack:
    def __init__(self, names: Sequence[str], extra_dirs: Sequence[str] = ()):
        paths: List[str] = []
        for n in list(names) + _DEFAULT_TAIL:
            p = resolve(n, extra_dirs)
            if p and p not in paths:
                paths.append(p)
        if not paths:
            raise RuntimeError("no usable fonts found; set MONOVID_FONT_DIR or put fonts in ./fonts")
        self.paths = paths
        self.primary_path = paths[0]

    def primary(self, size: int):
        return _font(self.primary_path, int(round(size)))

    def pick(self, text: str, size: int):
        need = _needed(text)
        for p in self.paths:
            cm = _cmap(p)
            if not cm or need <= cm:
                return _font(p, int(round(size)))
        best = max(self.paths, key=lambda p: len(need & _cmap(p)))   # partial cover: take the best one
        return _font(best, int(round(size)))

    def metrics(self, size: int):
        return self.primary(size).getmetrics()   # (ascent, descent)
