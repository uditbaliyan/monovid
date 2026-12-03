"""Text layout using the fonts' real metrics (fixes F2: no character-count clipping, no misaligned pills).

Coordinates inside a Block are relative to the text region's top-left. Every word is drawn separately
at a computed x with a shared baseline, so highlight boxes line up exactly with the glyphs.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..fonts import FontStack


@dataclass
class Placed:
    idx: int            # global word index
    text: str
    x: float
    w: float
    font: object


@dataclass
class Line:
    items: List[Placed]
    width: float
    baseline: float     # y of baseline inside the block
    top: float          # y of the line box top


@dataclass
class Block:
    lines: List[Line]
    width: float
    height: float
    size: int
    ascent: int
    descent: int
    ink_asc: float = 0.0       # real glyph ink above / below the baseline (tight highlight boxes)
    ink_desc: float = 0.0

    def find(self, idx: int):
        for ln in self.lines:
            for it in ln.items:
                if it.idx == idx:
                    return ln, it
        return None, None


def _greedy(widths: Sequence[float], space: float, max_w: float) -> List[List[int]]:
    lines, cur, cw = [], [], 0.0
    for i, w in enumerate(widths):
        add = w if not cur else space + w
        if cur and cw + add > max_w:
            lines.append(cur)
            cur, cw = [i], w
        else:
            cur.append(i)
            cw += add
    if cur:
        lines.append(cur)
    return lines


def _balanced_dp(widths: Sequence[float], space: float, n_lines: int, max_w: float):
    """Exactly n_lines contiguous lines minimising squared deviation from the mean line width."""
    m = len(widths)
    if n_lines > m:
        return None
    pre = [0.0]
    for w in widths:
        pre.append(pre[-1] + w)
    lw = lambda i, j: pre[j] - pre[i] + space * (j - i - 1)
    target = lw(0, m) / n_lines
    INF = float("inf")
    dp = [[INF] * (m + 1) for _ in range(n_lines + 1)]
    back = [[0] * (m + 1) for _ in range(n_lines + 1)]
    dp[0][0] = 0.0
    for l in range(1, n_lines + 1):
        for j in range(l, m + 1):
            for i in range(l - 1, j):
                w = lw(i, j)
                if w > max_w + 1e-6 or dp[l - 1][i] == INF:
                    continue
                c = dp[l - 1][i] + (w - target) ** 2
                if c < dp[l][j]:
                    dp[l][j], back[l][j] = c, i
    if dp[n_lines][m] == INF:
        return None
    spans, j = [], m
    for l in range(n_lines, 0, -1):
        i = back[l][j]
        spans.append(list(range(i, j)))
        j = i
    return spans[::-1]


def wrap_balanced(widths: Sequence[float], space: float, max_w: float, balance: bool = True) -> List[List[int]]:
    lines = _greedy(widths, space, max_w)
    if not balance or len(lines) < 2 or len(widths) > 60:
        return lines
    return _balanced_dp(widths, space, len(lines), max_w) or lines


@lru_cache(maxsize=512)
def _ink(path: str, size: int):
    f = ImageFont.truetype(path, size)
    return float(-f.getbbox("\u00c1Hdlfbk", anchor="ls")[1]), float(f.getbbox("gjpqy,", anchor="ls")[3])


def ink_extent(font) -> Tuple[float, float]:
    """(ascent, descent) of real glyph ink for typical Latin text, from the font itself."""
    try:
        return _ink(font.path, font.size)
    except Exception:
        a, d = font.getmetrics()
        return float(a), float(d)


def layout_words(words: Sequence[Tuple[int, str]], stack: FontStack, size: int, region_w: float,
                 align: str = "center", line_spacing: float = 1.25, balance: bool = True,
                 gap_before: Sequence[float] = ()) -> Block:
    """words = [(global_index, text)]. gap_before[k] adds extra vertical space before line k."""
    prim = stack.primary(size)
    asc, desc = prim.getmetrics()
    space = prim.getlength(" ")
    fonts = [stack.pick(t, size) for _, t in words]
    widths = [f.getlength(t) for f, (_, t) in zip(fonts, words)]
    groups = wrap_balanced(widths, space, region_w, balance) if words else []
    lh = (asc + desc) * line_spacing
    lines: List[Line] = []
    y = 0.0
    for li, g in enumerate(groups):
        lw = sum(widths[i] for i in g) + space * (len(g) - 1)
        x0 = {"left": 0.0, "right": region_w - lw}.get(align, (region_w - lw) / 2)
        x, items = x0, []
        for i in g:
            items.append(Placed(words[i][0], words[i][1], x, widths[i], fonts[i]))
            x += widths[i] + space
        extra = gap_before[li] if li < len(gap_before) else 0.0
        top = y + extra
        lines.append(Line(items, lw, top + (lh - (asc + desc)) / 2 + asc, top))
        y = top + lh
    ia, idd = ink_extent(prim)
    return Block(lines, region_w, y, int(size), asc, desc, ia, idd)


def fit_block(words, stack, size, region_w, region_h, min_size=14, max_lines: Optional[int] = None, **kw) -> Block:
    """Largest font size (<= size) whose block fits the region height and the line limit; never clips."""
    s = size
    while True:
        b = layout_words(words, stack, int(s), region_w, **kw)
        widest = max((ln.width for ln in b.lines), default=0.0)          # a single long word can exceed the region
        if (b.height <= region_h and widest <= region_w + 0.5 and (not max_lines or len(b.lines) <= max_lines)) or s <= min_size:
            return b
        s *= 0.94


# ---------------------------------------------------------------- drawing helpers
def draw_word(draw: ImageDraw.ImageDraw, x, baseline, text, font, fill, stroke=0, stroke_fill=(0, 0, 0, 255)):
    draw.text((x, baseline), text, font=font, fill=fill, anchor="ls",
              stroke_width=int(stroke), stroke_fill=stroke_fill if stroke else None)


def add_shadow(layer: Image.Image, radius: float = 6, offset=(0, 4), opacity: float = 0.55,
               color=(0, 0, 0)) -> Image.Image:
    """Soft drop shadow beneath a transparent text layer (layer needs margin for the blur)."""
    if radius <= 0 and tuple(offset) == (0, 0):
        return layer
    sh = Image.new("RGBA", layer.size, (*color, 0))
    sh.putalpha(layer.getchannel("A").point(lambda v: int(v * opacity)))
    if radius > 0:
        sh = sh.filter(ImageFilter.GaussianBlur(radius))
    moved = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    moved.paste(sh, (int(offset[0]), int(offset[1])))
    return Image.alpha_composite(moved, layer)


def word_box(line: Line, it: Placed, block: Block, pad: float = 10) -> Tuple[float, float, float, float]:
    """Highlight box: exact horizontal extent; vertical extent = real glyph ink for Latin text,
    full font metrics for scripts with tall marks (Devanagari, Arabic ...)."""
    latin = all(ord(c) < 0x250 for c in it.text)
    asc = (block.ink_asc or block.ascent) if latin else block.ascent
    desc = (block.ink_desc or block.descent) if latin else block.descent
    return (it.x - pad, line.baseline - asc - pad * 0.35, it.x + it.w + pad, line.baseline + desc + pad * 0.35)


def ease_out(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


from .grouping import build_pages  # noqa: E402,F401  (scored grouping; kept importable from here)
