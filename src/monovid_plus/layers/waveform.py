"""Audio-reactive waveform layers drawn from the precomputed spectrum bands (F4).

styles: dots_bars       centred thin bars on a dotted baseline (podcast look)
        equalizer_bars  chunky bars, optionally mirrored left/right at the bottom corners
        line            smooth centred line
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from ..analysis import Envelope
from ..style import Style, color


class WaveformLayer:
    def __init__(self, style: Style, W: int, H: int, env: Optional[Envelope]):
        cfg = style.get("waveform")
        self.on = bool(cfg) and env is not None
        if not self.on:
            return
        self.env, self.W, self.H = env, W, H
        self.style = cfg.get("style", "dots_bars")
        self.col = color(cfg.get("color", "#ffffff"))
        self.gain = float(cfg.get("gain", 1.0))
        self.pos = cfg.get("position", 0.5)                       # y fraction of the centre line, or 'bottom'
        self.wpct = float(cfg.get("width_pct", 17 if self.style == "dots_bars" else 30)) / 100
        self.hpct = float(cfg.get("height_pct", 12 if self.style == "dots_bars" else 18)) / 100
        self.mirror = bool(cfg.get("mirror", False))
        self.bars = int(cfg.get("bars", 40 if self.style == "dots_bars" else 14))
        self.xc = float(cfg.get("x", 0.5))
        self.q = int(cfg.get("fps_quant", 30))

    def key(self, t):
        return int(t * self.q) if self.on else None

    def _vals(self, t, n):
        row = np.asarray(self.env.band_row(t), dtype=np.float32)
        idx = np.linspace(0, len(row) - 1, n)
        v = np.interp(idx, np.arange(len(row)), row)
        return np.clip(v * self.gain, 0, 1)

    def draw(self, t, canvas: Image.Image):
        if not self.on:
            return
        d = ImageDraw.Draw(canvas, "RGBA")
        W, H = self.W, self.H
        w, h = self.wpct * W, self.hpct * H
        if self.style == "dots_bars":
            n = self.bars
            v = self._vals(t, n // 2 + 1)
            half = np.concatenate([v[:0:-1], v])[:n]             # symmetric
            half = half * (0.35 + 0.65 * np.hanning(len(half) + 2)[1:-1])
            cy = (self.pos if isinstance(self.pos, (int, float)) else 0.5) * H
            cx = self.xc * W
            step = w / n
            bw = max(2, step * 0.38)
            for k, a in enumerate(half):
                x = cx - w / 2 + k * step
                bh = max(0.0, a * h)
                d.rectangle([x, cy - bh, x + bw, cy], fill=self.col)
                dy = max(2, bw * 0.9)       # dotted baseline
                d.rectangle([x, cy + dy, x + bw, cy + dy * 2], fill=(*self.col[:3], 170))
        elif self.style == "equalizer_bars":
            n = self.bars
            v = self._vals(t, n)
            bw_total = w
            step = bw_total / n
            bw = step * 0.62
            base_y = H * 0.985 if self.pos == "bottom" else float(self.pos) * H
            xs = [0.0, W - bw_total] if self.mirror else [self.xc * W - bw_total / 2]
            for side, x0 in enumerate(xs):
                for k in range(n):
                    a = v[k] if side == 0 else v[n - 1 - k]
                    bh = max(step * 0.5, a * h * 1.4)
                    x = x0 + k * step
                    d.rounded_rectangle([x, base_y - bh, x + bw, base_y], radius=bw * 0.2, fill=self.col)
        elif self.style == "line":
            n = 96
            v = self._vals(t, n // 2)
            amp = np.concatenate([v[::-1], v])
            cy = (self.pos if isinstance(self.pos, (int, float)) else 0.5) * H
            cx = self.xc * W
            pts = []
            for k, a in enumerate(amp):
                x = cx - w / 2 + w * k / (len(amp) - 1)
                sgn = 1 if k % 2 else -1
                pts.append((x, cy + sgn * a * h * 0.5 * math.sin(math.pi * k / (len(amp) - 1))))
            d.line(pts, fill=self.col, width=max(2, int(H * 0.004)), joint="curve")
        else:
            raise ValueError(f"unknown waveform style {self.style!r}")
