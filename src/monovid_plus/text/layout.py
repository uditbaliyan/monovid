"""Text layout using the fonts' real metrics (fixes F2: no character-count clipping, no misaligned pills).

Coordinates inside a Block are relative to the text region's top-left. Every word is drawn separately
at a computed x with a shared baseline, so highlight boxes line up exactly with the glyphs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFilter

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


def wrap_balanced(widths: Sequence[float], space: float, max_w: float, balance: bool = True) -> List[List[int]]:
    lines = _greedy(widths, space, max_w)
    if not balance or len(lines) < 2:
        return lines
    lo, hi = max(widths), max_w
    for _ in range(18):                      # narrowest width that keeps the same number of lines
        mid = (lo + hi) / 2
        if len(_greedy(widths, space, mid)) <= len(lines):
            hi = mid
        else:
            lo = mid
    return _greedy(widths, space, hi)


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
    return Block(lines, region_w, y, int(size), asc, desc)


def fit_block(words, stack, size, region_w, region_h, min_size=14, **kw) -> Block:
    """Shrink the font until the block fits the region height."""
    s = size
    while True:
        b = layout_words(words, stack, int(s), region_w, **kw)
        if b.height <= region_h or s <= min_size:
            return b
        s *= 0.92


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
    """Highlight box for a word: exact horizontal extent, full ascent..descent vertically."""
    return (it.x - pad, line.baseline - block.ascent - pad * 0.35,
            it.x + it.w + pad, line.baseline + block.descent + pad * 0.35)


def ease_out(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


# ---------------------------------------------------------------- pages
def build_pages(words, max_words: int = 6, break_gap: float = 0.6, by_sentence: bool = True,
                by_speaker: bool = True, by_paragraph: bool = True, min_words: int = 2) -> List[Tuple[int, int]]:
    """Group words into pages: break at sentence ends, long gaps, speaker/paragraph changes or max_words.
    A 1-word leftover page is merged into its predecessor when they share a sentence."""
    pages, a, n = [], 0, len(words)
    for i in range(1, n + 1):
        cut = i == n
        if not cut:
            prev, cur, size = words[i - 1], words[i], i - a
            cut = (size >= max_words
                   or (by_sentence and cur.sentence != prev.sentence and size >= min_words)
                   or (cur.start - prev.end > break_gap and size >= min_words)
                   or (by_speaker and cur.speaker != prev.speaker)
                   or (by_paragraph and cur.paragraph != prev.paragraph))
        if cut:
            pages.append((a, i))
            a = i
    out: List[Tuple[int, int]] = []
    for p in pages:
        if (out and p[1] - p[0] < min_words and words[p[0]].sentence == words[out[-1][0]].sentence
                and words[p[0]].speaker == words[out[-1][0]].speaker and p[1] - out[-1][0] <= max_words + 2):
            out[-1] = (out[-1][0], p[1])
        else:
            out.append(p)
    return out
