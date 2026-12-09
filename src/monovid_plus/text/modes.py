"""Text modes. All read the same words; only the drawing differs.

Each mode implements:  key(t) -> hashable | None   (identical key => identical pixels, frame is reused)
                       draw(t) -> (RGBA image, (x, y)) | None
"""
from __future__ import annotations

import math
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageChops, ImageDraw

from ..fonts import FontStack
from ..style import Style, color
from .grouping import PRESETS as GROUP_PRESETS
from .script import graphemes, needs_clusters
from .layout import (Block, add_shadow, build_pages, draw_word, ease_out, fit_block, layout_words, word_box)

MARGIN = 28


def cos_interp(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return (1 - math.cos(math.pi * x)) / 2


def rand01(seed: int, n: int) -> float:
    x = (n * 374761393 + seed * 668265263) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((x ^ (x >> 16)) & 0xFFFFFFFF) / 2 ** 32


def scale_alpha(img: Image.Image, a: float) -> Image.Image:
    if a >= 0.999:
        return img
    out = img.copy()
    out.putalpha(img.getchannel("A").point(lambda v: int(v * a)))
    return out


def with_alpha(c, a):
    return (c[0], c[1], c[2], int(c[3] * a))


@dataclass
class Ctx:
    words: list
    style: Style
    stack: FontStack
    W: int
    H: int
    fps: int = 30
    sentences: List[dict] = field(default_factory=list)


class Mode:
    name = "base"

    def __init__(self, ctx: Ctx):
        self.c, self.s = ctx, ctx.style
        self.words = ctx.words
        self.starts = [w.start for w in ctx.words]
        rg = self.s.get("text.region", {}) or {}
        self.rx = int(rg.get("x", 0.06) * ctx.W)
        self.ry = int(rg.get("y", 0.25) * ctx.H)
        self.rw = int(rg.get("w", 0.88) * ctx.W)
        self.rh = int(rg.get("h", 0.50) * ctx.H)
        self.align = rg.get("align", "center")
        self.valign = rg.get("valign", "center")
        self.unit = min(ctx.W, ctx.H) / 1080          # sizes scale with the SHORTER side (portrait == landscape look)
        self.size = int(self.o("size_pct", 7.0) / 100 * min(ctx.W, ctx.H))
        self.col = self.s.color("text.color", "#ffffff")
        self.dim = self.s.color("text.dim_color", "#ffffff88")
        self.stroke = int(self.o("stroke", 0) * self.unit)
        self.stroke_col = self.s.color("text.stroke_color", "#000000")
        self.shadow = self.o("shadow", True)
        self.line_spacing = float(self.o("line_spacing", 1.22))
        self.balance = bool(self.o("balance", True))
        self.lead = float(self.o("lead", 0.05))
        hl = self.s.get("text.highlight", {}) or {}
        if isinstance(hl, str):
            hl = {"type": "color", "color": hl}
        self.hl_type = hl.get("type", "color")
        self.hl_col = color(hl.get("color", "#FFD84D"))
        self.hl_fill = color(hl.get("fill", "#FFFFFF"))
        self.hl_text = color(hl["text_color"]) if "text_color" in hl else None
        self.hl_pad = float(hl.get("pad", 12)) * self.unit
        self.hl_radius = float(hl.get("radius", 16)) * self.unit
        self.fade_in = float(self.o("fade_in", 0.08))
        self._cache: "OrderedDict" = OrderedDict()

    # --- style helpers
    def o(self, k, d=None):
        return self.s.get("text." + k, d)

    def cur(self, t: float) -> int:
        """Index of the word being spoken (last word that has started); -1 before the first."""
        return bisect_right(self.starts, t) - 1

    def progress(self, i: int, t: float) -> float:
        w = self.words[i]
        return min(max((t - w.start) / max(w.end - w.start, 1e-3), 0.0), 1.0)

    def new_layer(self, w=None, h=None):
        w, h = (w or self.rw) + 2 * MARGIN, (h or self.rh) + 2 * MARGIN
        im = Image.new("RGBA", (int(w), int(h)), (0, 0, 0, 0))
        return im, ImageDraw.Draw(im)

    def finish(self, im: Image.Image, x=None, y=None):
        if self.shadow:
            im = add_shadow(im, radius=max(2, self.size * 0.06), offset=(0, max(2, int(self.size * 0.05))), opacity=0.5)
        return im, ((self.rx if x is None else x) - MARGIN, (self.ry if y is None else y) - MARGIN)

    def y0(self, block_h: float) -> float:
        return {"top": 0.0, "bottom": self.rh - block_h}.get(self.valign, (self.rh - block_h) / 2)

    def memo(self, key, fn):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        v = fn()
        self._cache[key] = v
        if len(self._cache) > 400:
            self._cache.popitem(last=False)
        return v

    def key(self, t):  # pragma: no cover
        raise NotImplementedError

    def draw(self, t):  # pragma: no cover
        raise NotImplementedError

    def draw_block(self, d: ImageDraw.ImageDraw, block: Block, oy: float, fills, pill_idx: Optional[int] = None,
                   upto: Optional[Dict[int, int]] = None):
        """Draw a block. fills(idx)->RGBA or None to skip. upto: {idx: nchars} partial words."""
        if pill_idx is not None and self.hl_type == "pill":
            ln, it = block.find(pill_idx)
            if it is not None:
                x0, y0, x1, y1 = word_box(ln, it, block, self.hl_pad)
                d.rounded_rectangle([MARGIN + x0, MARGIN + oy + y0, MARGIN + x1, MARGIN + oy + y1],
                                    radius=self.hl_radius, fill=self.hl_fill)
        for ln in block.lines:
            for it in ln.items:
                f = fills(it.idx)
                if f is None:
                    continue
                txt = it.text if not upto or it.idx not in upto else it.text[:upto[it.idx]]
                if txt:
                    draw_word(d, MARGIN + it.x, MARGIN + oy + ln.baseline, txt, it.font, f, self.stroke, self.stroke_col)
        if pill_idx is not None and self.hl_type == "underline":
            ln, it = block.find(pill_idx)
            if it is not None:
                yb = MARGIN + oy + ln.baseline + block.descent * 0.55
                th = max(3, int(block.size * 0.07))
                d.rectangle([MARGIN + it.x, yb, MARGIN + it.x + it.w, yb + th], fill=self.hl_col)

    def active_fill(self, active: int, base=None):
        base = base or self.col
        if self.hl_type == "color":
            hi = self.hl_col
        else:
            hi = self.hl_text or base
        return lambda idx: hi if idx == active else base


# =============================================================== page based modes
class PageMode(Mode):
    page_defaults: dict = {}

    def __init__(self, ctx):
        super().__init__(ctx)
        pd = {"max_words": 6, "break_gap": 0.6, "by_sentence": True, "max_chars": None, "max_duration": 6.0,
              **self.page_defaults, **GROUP_PRESETS.get(self.o("grouping"), {})}      # text.grouping: phrase|sentence|short_form|word
        self.pages = build_pages(
            ctx.words, int(self.o("max_words", pd["max_words"])), float(self.o("break_gap", pd["break_gap"])),
            bool(self.o("page_by_sentence", pd["by_sentence"])), by_speaker=True, by_paragraph=True,
            max_chars=self.o("max_chars", pd["max_chars"]), max_duration=self.o("max_duration", pd["max_duration"]))
        self.max_lines = int(self.o("max_lines", 3))
        self.pstarts = [ctx.words[a].start for a, _ in self.pages]
        self.word_page = {}
        for pi, (a, b) in enumerate(self.pages):
            for i in range(a, b):
                self.word_page[i] = pi

    def page_at(self, t: float) -> int:
        i = self.cur(t + self.lead)
        return self.word_page[max(i, 0)] if self.words else 0

    def block(self, pi: int) -> Block:
        a, b = self.pages[pi]
        return self.memo(("blk", pi), lambda: fit_block(
            [(i, self.words[i].text) for i in range(a, b)], self.c.stack, self.size, self.rw, self.rh,
            max_lines=self.max_lines, align=self.align, line_spacing=self.line_spacing, balance=self.balance))

    def fade_step(self, t: float, pi: int) -> int:
        if self.fade_in <= 0:
            return 4
        return int(min(max((t - (self.pstarts[pi] - self.lead)) / self.fade_in, 0), 1) * 4)

    # ---- page animation: entrance (fade | slide_up | pop | none) and optional linger + exit fade
    def _anim(self, t: float, pi: int):
        """-> (alpha, dy_px, scale) or None when the page is hidden. Never changes which word is active."""
        a, b = self.pages[pi]
        g0, g1 = self.words[a].start - self.lead, self.words[b - 1].end
        if pi == 0 and t < g0:
            return 1.0, 0.0, 1.0                         # first page is on screen from frame 0 (hook)
        kind = str(self.o("entrance", "fade"))
        dur = max(g1 - g0, 1e-3)
        d_in = 0.0 if kind == "none" else min(float(self.o("entrance_duration", self.fade_in if kind == "fade" else 0.18)),
                                               0.35 * dur)
        alpha, dy, sc = 1.0, 0.0, 1.0
        if d_in > 0 and t < g0 + d_in:
            p = min(max((t - g0) / d_in, 0.0), 1.0)
            p = 1 - (1 - p) ** 2
            alpha = p
            if not self.o("reduced_motion", False):
                if kind == "slide_up":
                    dy = (1 - p) * float(self.o("slide_distance", 0.035)) * min(self.c.W, self.c.H)
                elif kind == "pop":
                    ps = float(self.o("pop_start_scale", 0.9))
                    sc, alpha = ps + (1 - ps) * p, min(1.0, p * 1.6)
        linger = self.o("linger", None)
        if linger is not None:                           # text leaves after `linger`, never later than the next page
            ex = float(self.o("exit_duration", 0.25))
            nxt = self.pstarts[pi + 1] if pi + 1 < len(self.pages) else float("inf")
            vis_end = min(g1 + float(linger) + ex, nxt)
            if t >= vis_end:
                return None
            out_start = vis_end - min(ex, max(vis_end - g1, 1e-3))
            if t > out_start:
                alpha *= 1 - (t - out_start) / max(vis_end - out_start, 1e-3)
        return alpha, dy, sc

    def anim_key(self, t: float, pi: int):
        st = self._anim(t, pi)
        if st is None:
            return None
        return (int(st[0] * 8), round(st[1]), round(st[2] * 32))

    def animate(self, layer, q):
        """Apply a quantised animation state to a cached (RGBA, (x, y)) layer."""
        im, (x, y) = layer
        qa, qdy, qs = q
        if qs != 32:
            w, h = im.size
            nw, nh = max(1, round(w * qs / 32)), max(1, round(h * qs / 32))
            im, x, y = im.resize((nw, nh), Image.BILINEAR), x + (w - nw) // 2, y + (h - nh) // 2
        if qa < 8:
            im = scale_alpha(im, qa / 8)
        return im, (x, y + qdy)


class PhraseMode(PageMode):
    name = "phrase"

    def key(self, t):
        pi = self.page_at(t)
        q = self.anim_key(t, pi)
        return None if q is None else (pi, q)

    def draw(self, t):
        pi = self.page_at(t)
        q = self.anim_key(t, pi)
        if q is None:
            return None

        def mk():
            blk = self.block(pi)
            im, d = self.new_layer()
            self.draw_block(d, blk, self.y0(blk.height), lambda i: self.col)
            return self.finish(im)
        return self.animate(self.memo(("p", pi), mk), q)


class CardMode(PhraseMode):
    name = "card"
    page_defaults = {"max_words": 40, "by_sentence": True, "break_gap": 5.0, "max_duration": None}


class ActiveWordMode(PageMode):
    name = "active_word"

    def _act(self, t, pi):
        """Active word, or -1 while the page is already showing but its first word has not started."""
        a, b = self.pages[pi]
        raw = self.cur(t)
        return raw if a <= raw < b else (b - 1 if raw >= b else -1)

    def key(self, t):
        pi = self.page_at(t)
        q = self.anim_key(t, pi)
        return None if q is None else (pi, self._act(t, pi), q)

    def draw(self, t):
        pi = self.page_at(t)
        q = self.anim_key(t, pi)
        if q is None:
            return None
        act = self._act(t, pi)

        def mk():
            blk = self.block(pi)
            im, d = self.new_layer()
            self.draw_block(d, blk, self.y0(blk.height), self.active_fill(act), pill_idx=act)
            return self.finish(im)
        return self.animate(self.memo(("a", pi, act), mk), q)


def cluster_snap(font, text: str, frac: float) -> float:
    """Largest fraction <= frac whose edge sits between two grapheme clusters (so a conjunct is never cut)."""
    total = font.getlength(text)
    if total <= 0:
        return frac
    best, acc = 0.0, ""
    for g in graphemes(text):
        acc += g
        f = font.getlength(acc) / total
        if f > frac + 1e-6:
            break
        best = f
    return best


class KaraokeMode(PageMode):
    """Per page the dim base (with shadow) and the filled layer are built once; each frame only builds a
    small mask, so it stays fast."""
    name = "karaoke"
    STEPS = 20

    def _q(self, t, act):
        return int(self.progress(act, t) * self.STEPS) if act >= 0 else 0

    def _act(self, t, pi):
        a, b = self.pages[pi]
        return min(max(self.cur(t), a), b - 1)

    def key(self, t):
        pi = self.page_at(t)
        act = self._act(t, pi)
        return (pi, act, self._q(t, act))

    def _page(self, pi):
        def mk():
            blk = self.block(pi)
            oy = self.y0(blk.height)
            im, d = self.new_layer()
            self.draw_block(d, blk, oy, lambda i: self.dim)
            base = self.finish(im)
            fill, fd = self.new_layer()
            hi = self.hl_col if self.hl_type == "color" else (self.hl_text or self.col)
            self.draw_block(fd, blk, oy, lambda i: hi)
            return base, fill, blk, oy
        return self.memo(("kp", pi), mk)

    def draw(self, t):
        pi = self.page_at(t)
        act = self._act(t, pi)
        q = self._q(t, act)
        (base, xy), fill, blk, oy = self._page(pi)
        mask = Image.new("L", fill.size, 0)
        md = ImageDraw.Draw(mask)
        lh = (blk.ascent + blk.descent) * self.line_spacing
        for ln in blk.lines:
            for w in ln.items:
                frac = 1.0 if w.idx < act else (q / self.STEPS if w.idx == act else 0.0)
                if 0.0 < frac < 1.0 and needs_clusters(w.text):
                    frac = cluster_snap(w.font, w.text, frac)
                if frac > 0:
                    md.rectangle([MARGIN + w.x - 4, MARGIN + oy + ln.top - 6, MARGIN + w.x + w.w * frac + 4,
                                  MARGIN + oy + ln.top + lh + 6], fill=255)
        f = fill.copy()
        f.putalpha(ImageChops.multiply(fill.getchannel("A"), mask))
        out = base.copy()
        out.alpha_composite(f)
        return out, xy


class TypewriterMode(PageMode):
    name = "typewriter"
    cursor_default = False

    def _state(self, t):
        pi = self.page_at(t)
        a, b = self.pages[pi]
        act = min(max(self.cur(t), a), b - 1)
        w = self.words[act]
        if t < w.start:
            n = 0
        else:
            n = max(1, math.ceil(len(graphemes(w.text)) * min(1.0, (t - w.start) / max((w.end - w.start) * 0.85, 1e-3))))
        blink = int(t * 2) % 2 if self.o("cursor", self.cursor_default) else 0
        return pi, act, n, blink

    def key(self, t):
        return self._state(t)

    def draw(self, t):
        pi, act, n, blink = self._state(t)

        def mk():
            blk = self.block(pi)
            im, d = self.new_layer()
            ln0, it0 = blk.find(act)
            cut = len("".join(graphemes(it0.text)[:n])) if it0 is not None else n      # n counts clusters, slicing needs code points
            self.draw_block(d, blk, self.y0(blk.height), lambda i: self.col if i <= act else None, upto={act: cut})
            if blink:
                ln, it = blk.find(act)
                cx = MARGIN + it.x + it.font.getlength(it.text[:cut])
                top = MARGIN + self.y0(blk.height) + ln.baseline
                d.rectangle([cx + 3, top - blk.ascent, cx + 3 + max(3, blk.size * 0.09), top + blk.descent * 0.6], fill=self.col)
            return self.finish(im)
        return self.memo(("t", pi, act, n, blink), mk)


class TerminalMode(TypewriterMode):
    name = "terminal"
    cursor_default = True


class WordPopMode(Mode):
    name = "word_pop"

    def _state(self, t):
        i = max(self.cur(t), 0)
        step = int(ease_out((t - self.words[i].start) / max(float(self.o("pop_time", 0.12)), 1e-3)) * 6)
        return i, step

    def key(self, t):
        return self._state(t)

    def draw(self, t):
        i, step = self._state(t)

        def mk():
            sc = 0.72 + 0.28 * step / 6
            size = max(8, int(self.size * float(self.o("pop_scale", 1.6)) * sc))
            blk = fit_block([(i, self.words[i].text)], self.c.stack, size, self.rw, self.rh, align="center",
                            line_spacing=self.line_spacing)
            im, d = self.new_layer()
            hi = self.hl_col if self.hl_type == "color" else self.col
            self.draw_block(d, blk, self.y0(blk.height), lambda k: hi)
            return self.finish(im)
        return self.memo(("w", i, step), mk)


class FadeFlickerMode(PageMode):
    """Horror: sparse lines that fade in, flicker, then vanish. Seeded => identical on every render."""
    name = "fade_flicker"
    page_defaults = {"max_words": 9, "by_sentence": True, "break_gap": 1.2}

    def _window(self, pi):
        a, b = self.pages[pi]
        t0 = self.words[a].start - 0.1
        nxt = self.pstarts[pi + 1] - 0.05 if pi + 1 < len(self.pages) else 1e9
        t1 = min(self.words[b - 1].end + float(self.o("hold", 1.2)), nxt)
        return t0, max(t1, t0 + 0.3)

    def _alpha(self, t, pi):
        t0, t1 = self._window(pi)
        if t < t0 or t > t1:
            return None
        fi, fo = float(self.o("fade_in", 0.5)), float(self.o("fade_out", 0.6))
        a = min(1.0, (t - t0) / max(fi, 1e-3), (t1 - t) / max(fo, 1e-3))
        step = int(t * float(self.o("flicker_hz", 14)))
        if rand01(int(self.o("seed", 7)), step) < float(self.o("flicker", 0.07)):
            a *= 0.2
        return a

    def key(self, t):
        pi = self.page_at(t)
        a = self._alpha(t, pi)
        return None if a is None else (pi, int(a * 16))

    def draw(self, t):
        pi = self.page_at(t)
        a = self._alpha(t, pi)
        if a is None:
            return None
        qa = int(a * 16)                 # draw with the quantised value so the cache never depends on frame order

        def mk():
            blk = self.block(pi)
            im, d = self.new_layer()
            self.draw_block(d, blk, self.y0(blk.height), lambda i: self.col)
            return self.finish(scale_alpha(im, qa / 16))
        return self.memo(("f", pi, qa), mk)


# =============================================================== teleprompter
class TeleprompterMode(Mode):
    name = "teleprompter"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.focus = float(self.o("focus", 0.42))
        self.trans = float(self.o("transition", 0.45))
        self.lead = float(self.o("lead", 0.15))
        self.future = self.s.color("text.future_color", "#ffffff99")
        # lay out paragraph by paragraph, stack into one tall column
        self.lines = []   # dict(top, base, line, first, start)
        y, para_start = 0.0, 0
        words = ctx.words
        for a, b in self._paragraphs():
            blk = layout_words([(i, words[i].text) for i in range(a, b)], ctx.stack, self.size, self.rw,
                               align=self.align, line_spacing=self.line_spacing, balance=False)
            for ln in blk.lines:
                self.lines.append({"y": y + ln.baseline, "line": ln, "first": ln.items[0].idx,
                                   "start": words[ln.items[0].idx].start - self.lead})
            y += blk.height + self.size * float(self.o("paragraph_gap", 0.7))
            self.asc, self.desc = blk.ascent, blk.descent
        self.lstarts = [l["start"] for l in self.lines]
        self.lh = (self.asc + self.desc) * self.line_spacing

    def _paragraphs(self):
        w, a = self.words, 0
        for i in range(1, len(w) + 1):
            if i == len(w) or w[i].paragraph != w[a].paragraph:
                yield a, i
                a = i

    def _scroll(self, t):
        k = max(bisect_right(self.lstarts, t) - 1, 0)
        prev = max(k - 1, 0)
        p = cos_interp((t - self.lstarts[k]) / self.trans) if k > 0 else 1.0
        return k, self.lines[prev]["y"] + (self.lines[k]["y"] - self.lines[prev]["y"]) * p

    def key(self, t):
        k, y = self._scroll(t)
        return (k, round(y / 2), self.cur(t))

    def draw(self, t):
        k, yf = self._scroll(t)
        act = self.cur(t)
        top_off = self.focus * self.rh          # screen y of the focus baseline
        im, d = self.new_layer()
        reach = self.rh * 0.62
        for j, L in enumerate(self.lines):
            sy = top_off + (L["y"] - yf)
            if sy < -self.lh or sy > self.rh + self.lh:
                continue
            fade = max(0.0, 1.0 - abs(sy - top_off) / reach) ** 0.8
            if j == k:
                fill = lambda i, a=1.0: self.hl_col if (i == act and self.hl_type == "color") else self.col
                alpha = 1.0
            elif j < k:
                fill, alpha = (lambda i: self.dim), 0.35 + 0.65 * fade
            else:
                fill, alpha = (lambda i: self.future), 0.35 + 0.65 * fade
            ln = L["line"]
            if j == k and self.hl_type == "pill":
                it = next((x for x in ln.items if x.idx == act), None)
                if it is not None:
                    blk = Block([ln], self.rw, 0, self.size, self.asc, self.desc)
                    x0, y0, x1, y1 = word_box(ln, it, blk, self.hl_pad)
                    dy = sy - ln.baseline
                    d.rounded_rectangle([MARGIN + x0, MARGIN + dy + y0, MARGIN + x1, MARGIN + dy + y1],
                                        radius=self.hl_radius, fill=self.hl_fill)
            line_im = Image.new("RGBA", im.size, (0, 0, 0, 0))
            ld = ImageDraw.Draw(line_im)
            for it in ln.items:
                f = fill(it.idx)
                if j == k and self.hl_type == "pill" and it.idx == act and self.hl_text:
                    f = self.hl_text
                draw_word(ld, MARGIN + it.x, MARGIN + sy, it.text, it.font, f, self.stroke, self.stroke_col)
            im = Image.alpha_composite(im, scale_alpha(line_im, alpha * (fade ** 0.3)))
            d = ImageDraw.Draw(im)
        return self.finish(im)


# =============================================================== bilingual card
class BilingualCardMode(Mode):
    """One card per sentence: translation line(s) on top, the spoken sentence below. Needs translations."""
    name = "bilingual_card"

    def __init__(self, ctx):
        super().__init__(ctx)
        words = ctx.words
        self.sents = []
        a = 0
        for i in range(1, len(words) + 1):
            if i == len(words) or words[i].sentence != words[a].sentence:
                self.sents.append((a, i, words[a].sentence))
                a = i
        self.sstarts = [words[a].start - self.lead for a, _, _ in self.sents]
        tr = {s["index"]: s.get("translation", "") for s in ctx.sentences}
        self.tr = tr
        self.lines_cfg = self.o("lines", None) or [{"lang": "tr"}, {"lang": "en"}]

    def _si(self, t):
        return max(bisect_right(self.sstarts, t) - 1, 0)

    def key(self, t):
        return self._si(t)

    def draw(self, t):
        si = self._si(t)

        def mk():
            a, b, sid = self.sents[si]
            english = " ".join(self.words[i].text for i in range(a, b))
            texts = []
            for cfg in self.lines_cfg:
                txt = english if cfg.get("lang", "en") == "en" else self.tr.get(sid, "")
                if txt:
                    texts.append((cfg, txt))
            im, d = self.new_layer()
            blocks, total = [], 0.0
            gap = self.size * float(self.o("card_gap", 0.55))
            for cfg, txt in texts:
                stack = FontStack(cfg["font"], self.s.font_dirs()) if cfg.get("font") else self.c.stack
                sz = int(cfg.get("size_pct", self.o("size_pct", 7.0)) / 100 * min(self.c.W, self.c.H))
                blk = fit_block([(k, w) for k, w in enumerate(txt.split())], stack, sz, self.rw, self.rh / 2,
                                align="center", line_spacing=self.line_spacing)
                blocks.append((cfg, blk))
                total += blk.height
            total += gap * (len(blocks) - 1)
            y = self.y0(total)
            for cfg, blk in blocks:
                c = color(cfg.get("color"), self.col)
                self.draw_block(d, blk, y, lambda i, c=c: c)
                y += blk.height + gap
            return self.finish(im)
        return self.memo(("bc", si), mk)


# =============================================================== chat
class ChatMode(Mode):
    name = "chat"

    def __init__(self, ctx):
        super().__init__(ctx)
        words = ctx.words
        self.max_msg_words = int(self.o("max_message_words", 22))
        self.msgs = []     # dict(a,b,side,speaker)
        order: List[str] = []
        a = 0
        for i in range(1, len(words) + 1):
            if i == len(words):
                cut = True
            else:
                p, c = words[i - 1], words[i]
                cut = (c.speaker != p.speaker or (c.paragraph != p.paragraph and not c.speaker)
                       or (c.sentence != p.sentence and i - a >= self.max_msg_words))
            if cut:
                spk = words[a].speaker or f"P{words[a].paragraph % 2}"
                if spk not in order:
                    order.append(spk)
                self.msgs.append({"a": a, "b": i, "speaker": spk, "side": order.index(spk) % 2})
                a = i
        self.mstarts = [words[m["a"]].start for m in self.msgs]
        self.bsize = int(self.o("bubble_size_pct", self.o("size_pct", 4.2)) / 100 * min(ctx.W, ctx.H))
        self.bw = int(self.rw * float(self.o("bubble_width", 0.66)))
        self.pad = int(self.bsize * 0.55)
        self.typing = float(self.o("typing_time", 0.7))
        self.lc = self.s.color("text.chat.left_color", "#2A3A36")
        self.rc = self.s.color("text.chat.right_color", "#1F6F54")
        self.tc = self.s.color("text.chat.text_color", "#FFFFFF")
        for m in self.msgs:
            m["blk"] = layout_words([(i, words[i].text) for i in range(m["a"], m["b"])], ctx.stack, self.bsize,
                                    self.bw - 2 * self.pad, align="left", line_spacing=1.2, balance=False)
            m["h"] = m["blk"].height + 2 * self.pad
            m["w"] = max(l.width for l in m["blk"].lines) + 2 * self.pad if m["blk"].lines else self.pad * 2
        self.gap = int(self.bsize * 0.6)

    def _state(self, t):
        k = max(bisect_right(self.mstarts, t) - 1, 0)
        nxt = k + 1
        typing = 0
        if nxt < len(self.msgs):
            dt = self.mstarts[nxt] - t
            if 0 < dt <= self.typing:
                typing = 1 + int(t * 3) % 3
        return k, self.cur(t), typing

    def key(self, t):
        return self._state(t)

    def draw(self, t):
        k, act, typing = self._state(t)
        im, d = self.new_layer()
        show = list(range(k + 1)) + ([k + 1] if typing else [])
        heights = {j: (self.msgs[j]["h"] if j <= k else self.bsize * 1.8 + 2 * self.pad * 0.6) for j in show}
        first, tot = show[-1], 0.0
        for j in reversed(show):
            if tot + heights[j] > self.rh and j != show[-1]:
                break
            tot += heights[j] + self.gap
            first = j
        y = 0.0
        for j in range(first, show[-1] + 1):
            if j > k:    # typing indicator bubble
                nxt = self.msgs[j]
                side, bw, bh = nxt["side"], self.bsize * 3.2, heights[j]
                x0 = 0 if side == 0 else self.rw - bw
                d.rounded_rectangle([MARGIN + x0, MARGIN + y, MARGIN + x0 + bw, MARGIN + y + bh], radius=bh / 2,
                                    fill=self.lc if side == 0 else self.rc)
                for q in range(3):
                    on = q + 1 == typing
                    r = self.bsize * (0.16 if on else 0.12)
                    cx, cy = MARGIN + x0 + bw * (0.3 + 0.2 * q), MARGIN + y + bh / 2
                    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=self.tc if on else with_alpha(self.tc, 0.5))
            else:
                m = self.msgs[j]
                x0 = 0 if m["side"] == 0 else self.rw - m["w"]
                d.rounded_rectangle([MARGIN + x0, MARGIN + y, MARGIN + x0 + m["w"], MARGIN + y + m["h"]],
                                    radius=self.pad * 0.9, fill=self.lc if m["side"] == 0 else self.rc)
                blk = m["blk"]
                for ln in blk.lines:
                    for it in ln.items:
                        if it.idx <= act or j < k:
                            draw_word(d, MARGIN + x0 + self.pad + it.x, MARGIN + y + self.pad + ln.baseline, it.text,
                                      it.font, self.tc)
            y += heights[j] + self.gap
        return im, (self.rx - MARGIN, self.ry - MARGIN)


MODES = {m.name: m for m in (PhraseMode, CardMode, ActiveWordMode, KaraokeMode, TypewriterMode, TerminalMode,
                             WordPopMode, FadeFlickerMode, TeleprompterMode, BilingualCardMode, ChatMode)}


def make_mode(name: str, ctx: Ctx) -> Mode:
    if name not in MODES:
        raise ValueError(f"unknown text mode {name!r}; available: {', '.join(sorted(MODES))}")
    return MODES[name](ctx)
