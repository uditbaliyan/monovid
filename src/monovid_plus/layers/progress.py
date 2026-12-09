"""Thin elapsed-time bar (Shorts). Drawn by the compositor only when a clip range is given."""
from __future__ import annotations

from typing import Optional, Tuple

from PIL import Image, ImageDraw

from ..style import color


class ProgressLayer:
    def __init__(self, cfg: Optional[dict], W: int, H: int, clip: Optional[Tuple[float, float]], default_y: float = 0.0):
        self.W, self.H = W, H
        self.active = bool(cfg) and clip is not None and clip[1] > clip[0]
        if not self.active:
            return
        self.t0, self.t1 = clip
        self.h = max(2, int(cfg.get("height_px", 8)))
        self.col = color(cfg.get("color", "#ff3b4e"))
        y = cfg.get("y", default_y)                       # fraction of the frame height, top edge of the bar
        self.y = min(max(int(float(y) * H), 0), H - self.h)

    def _frac(self, t: float) -> float:
        return min(max((t - self.t0) / (self.t1 - self.t0), 0.0), 1.0)

    def key(self, t: float):
        return int(self._frac(t) * (self.W // 2)) if self.active else None      # ~2 px steps

    def draw(self, t: float, canvas: Image.Image) -> None:
        if not self.active:
            return
        w = int(round(self._frac(t) * self.W))
        if w > 0:
            ImageDraw.Draw(canvas).rectangle([0, self.y, w - 1, self.y + self.h - 1], fill=self.col[:3])
