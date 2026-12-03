"""Vocabulary cards, title cards and the translation line."""
from __future__ import annotations

from bisect import bisect_right
from typing import List, Optional

from PIL import Image, ImageDraw

from ..fonts import FontStack
from ..style import Style, color
from ..text.layout import add_shadow, draw_word, fit_block, layout_words
from ..text.modes import MARGIN, scale_alpha


class CardLayer:
    """cards: [{id, kind: vocab|title, start, end, text, meaning}]"""

    def __init__(self, cards: List[dict], style: Style, stack: FontStack, W: int, H: int):
        self.cards = sorted(cards, key=lambda c: c["start"])
        self.starts = [c["start"] for c in self.cards]
        self.s, self.stack, self.W, self.H = style, stack, W, H
        self._cache = {}
        v = style.get("features.vocab_cards", {}) or {}
        self.v_fill = color(v.get("fill", "#FFFFFF"))
        self.v_word = color(v.get("word_color", "#C2185B"))
        self.v_text = color(v.get("text_color", "#222222"))
        self.v_y = float(v.get("position", 0.10))
        self.v_size = float(v.get("size_pct", 4.6)) / 100 * min(W, H)
        t = style.get("features.title_cards", {}) or {}
        self.t_fill = color(t.get("fill", "#000000cc"))
        self.t_col = color(t.get("color", "#FFFFFF"))
        self.t_size = float(t.get("size_pct", 9)) / 100 * min(W, H)

    def _active(self, t: float) -> Optional[int]:
        i = bisect_right(self.starts, t) - 1
        for j in (i, i - 1):                    # a card may still be showing while the next one starts
            if 0 <= j < len(self.cards) and self.cards[j]["start"] <= t <= self.cards[j]["end"]:
                return j
        return None

    def _fade(self, c, t):
        return min(1.0, (t - c["start"]) / 0.25, (c["end"] - t) / 0.25)

    def key(self, t):
        j = self._active(t)
        return None if j is None else (j, int(max(self._fade(self.cards[j], t), 0) * 6))

    def draw(self, t):
        j = self._active(t)
        if j is None:
            return None
        c = self.cards[j]
        f = int(max(self._fade(c, t), 0) * 6)
        if (j, f) not in self._cache:
            self._cache[(j, f)] = scale_alpha(self._render(c)[0], f / 6), self._render(c)[1]
            if len(self._cache) > 120:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[(j, f)]

    def _render(self, c):
        W, H = self.W, self.H
        if c["kind"] == "title":
            im = Image.new("RGBA", (W, H), self.t_fill)
            blk = fit_block([(k, w) for k, w in enumerate(c["text"].split())], self.stack, int(self.t_size), W * 0.8,
                            H * 0.6, align="center")
            d = ImageDraw.Draw(im)
            y0 = (H - blk.height) / 2
            for ln in blk.lines:
                for it in ln.items:
                    draw_word(d, it.x + W * 0.1, y0 + ln.baseline, it.text, it.font, self.t_col)
            return im, (0, 0)
        # vocabulary card
        sz = int(self.v_size)
        wb = fit_block([(0, c["text"])], self.stack, int(sz * 1.25), W * 0.7, H * 0.2, align="left")
        mb = fit_block([(k, w) for k, w in enumerate((c.get("meaning") or "").split())], self.stack, sz, W * 0.7,
                       H * 0.3, align="left", line_spacing=1.15)
        pw = int(max(wb.lines[0].width if wb.lines else 0, max((l.width for l in mb.lines), default=0)) + sz * 1.6)
        ph = int(wb.height + mb.height + sz * 1.0)
        im = Image.new("RGBA", (pw + 2 * MARGIN, ph + 2 * MARGIN), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([MARGIN, MARGIN, MARGIN + pw, MARGIN + ph], radius=int(sz * 0.6), fill=self.v_fill)
        for ln in wb.lines:
            for it in ln.items:
                draw_word(d, MARGIN + sz * 0.8 + it.x, MARGIN + sz * 0.4 + ln.baseline, it.text, it.font, self.v_word)
        for ln in mb.lines:
            for it in ln.items:
                draw_word(d, MARGIN + sz * 0.8 + it.x, MARGIN + sz * 0.5 + wb.height + ln.baseline, it.text, it.font, self.v_text)
        im = add_shadow(im, 10, (0, 6), 0.35)
        return im, (int((W - pw) / 2) - MARGIN, int(self.v_y * H) - MARGIN)


class TranslationLine:
    """Second-language line under the caption for the current sentence (dual language)."""

    def __init__(self, style: Style, sentences: List[dict], words, W: int, H: int):
        cfg = style.get("features.dual_language")
        self.on = bool(cfg) and any(s.get("translation") for s in sentences)
        if not self.on:
            return
        self.cfg, self.W, self.H = cfg, W, H
        self.stack = FontStack(cfg.get("font") or style.get("text.font") or ["DejaVuSans-Bold.ttf"], style.font_dirs())
        self.col = color(cfg.get("color", "#FFD84D"))
        self.size = int(float(cfg.get("size_pct", 4.2)) / 100 * min(W, H))
        self.y = float(cfg.get("position", 0.88))
        self.sent = {s["index"]: s for s in sentences}
        self.words = words
        self.starts = [w.start for w in words]
        self._cache = {}

    def _sid(self, t):
        i = bisect_right(self.starts, t + 0.05) - 1
        return self.words[max(i, 0)].sentence

    def key(self, t):
        return self._sid(t) if self.on else None

    def draw(self, t):
        if not self.on:
            return None
        sid = self._sid(t)
        txt = (self.sent.get(sid) or {}).get("translation", "")
        if not txt:
            return None
        if sid not in self._cache:
            blk = fit_block([(k, w) for k, w in enumerate(txt.split())], self.stack, self.size, self.W * 0.86,
                            self.H * 0.2, align="center")
            im = Image.new("RGBA", (int(blk.width) + 2 * MARGIN, int(blk.height) + 2 * MARGIN), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            for ln in blk.lines:
                for it in ln.items:
                    draw_word(d, MARGIN + it.x, MARGIN + ln.baseline, it.text, it.font, self.col, 3, (0, 0, 0, 255))
            self._cache[sid] = (add_shadow(im, 5, (0, 3), 0.5), (int(self.W * 0.07) - MARGIN, int(self.y * self.H) - MARGIN))
        return self._cache[sid]
