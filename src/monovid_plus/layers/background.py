"""Backgrounds: solid, gradient, splash (paint-splash look), parchment, image (cover-fit, optional slow
Ken Burns). `variants` (palette / files) rotate per scene with a crossfade, so style packs get
visual change without any code."""
from __future__ import annotations

import math
import random
from typing import List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from ..style import Style, color


def _grad(w, h, c0, c1, angle=90.0) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = math.radians(angle)
    t = (xx / w * math.cos(a) + yy / h * math.sin(a))
    t = (t - t.min()) / max(t.max() - t.min(), 1e-6)
    arr = np.stack([c0[i] + (c1[i] - c0[i]) * t for i in range(3)], -1)
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def splash(w, h, base, accents, seed=3) -> Image.Image:
    im = _grad(w, h, base[:3], tuple(int(x * 0.93) for x in base[:3]), 120).convert("RGBA")
    rnd = random.Random(seed)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for _ in range(11):
        cx, cy = rnd.uniform(0, w * 0.6), rnd.uniform(h * 0.78, h * 1.0)
        for _ in range(5):
            r = rnd.uniform(h * 0.012, h * 0.06)
            ox, oy = rnd.gauss(0, h * 0.09), rnd.gauss(0, h * 0.05)
            c = accents[rnd.randrange(len(accents))]
            d.ellipse([cx + ox - r, cy + oy - r, cx + ox + r, cy + oy + r], fill=(*c[:3], rnd.randint(200, 245)))
    layer = layer.filter(ImageFilter.GaussianBlur(h * 0.010))
    return Image.alpha_composite(im, layer).convert("RGB")


def parchment(w, h, seed=5) -> Image.Image:
    base = _grad(w, h, (236, 220, 188), (214, 192, 150), 45)
    rnd = np.random.default_rng(seed)
    n = rnd.normal(0, 6, (h // 4 + 1, w // 4 + 1, 1)).astype(np.float32)
    n = np.array(Image.fromarray(np.clip(n[..., 0] + 128, 0, 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)).astype(np.float32) - 128
    arr = np.clip(np.asarray(base).astype(np.float32) + n[..., None] * 0.8, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr, "RGB")
    vig = Image.radial_gradient("L").resize((w, h)).point(lambda v: int(v * 0.45))
    return Image.composite(Image.new("RGB", (w, h), (120, 90, 55)), im, vig)


class _LazyImages:
    """Background image files, loaded on first use with a small LRU.

    A 90-minute video can have 300+ scene images; decoding them all up front (as before) needs several GB.
    A crossfade needs two at once and Ken Burns re-reads the current one every frame, so keep a few."""

    def __init__(self, paths, loader, keep: int = 4):
        self.paths, self.loader, self.keep = list(paths), loader, keep
        self._lru: dict = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        i %= len(self.paths)
        if i in self._lru:
            self._lru[i] = self._lru.pop(i)            # mark most recently used
        else:
            self._lru[i] = self.loader(self.paths[i])
            while len(self._lru) > self.keep:
                self._lru.pop(next(iter(self._lru)))
        return self._lru[i]


class BackgroundLayer:
    def __init__(self, style: Style, W: int, H: int):
        self.W, self.H = W, H
        cfg = style.get("background", {}) or {}
        self.type = cfg.get("type", "solid")
        self.fade = float(cfg.get("fade", 0.6))
        self.kb = float(cfg.get("ken_burns", 0.0))
        self.kb_mode = str(cfg.get("kb_mode", "loop"))               # loop (60 s pan) | scene (zoom per scene, direction alternates)
        self.kb_period = max(float(cfg.get("kb_period", 8.0)), 0.5)  # scene mode: seconds for one full zoom
        if self.kb_mode not in ("loop", "scene"):
            raise ValueError(f"background.kb_mode must be loop|scene, got {self.kb_mode!r}")
        self.breathe = float(cfg.get("breathe", 0.0))               # slow brightness 'breathing' (cheap motion)
        self.breathe_period = float(cfg.get("breathe_period", 9.0))
        self.variants: List[Image.Image] = []
        pal = [color(c) for c in (cfg.get("palette") or [cfg.get("color", "#0B3B2E")])]
        c2 = color(cfg.get("color2", "#000000"))
        if self.type == "solid":
            self.variants = [Image.new("RGB", (W, H), c[:3]) for c in pal]
        elif self.type == "gradient":
            self.variants = [_grad(W, H, c[:3], (c2[:3] if len(pal) == 1 else pal[(k + 1) % len(pal)][:3]),
                                   float(cfg.get("angle", 90))) for k, c in enumerate(pal)]
        elif self.type == "splash":
            acc = [color(c) for c in cfg.get("accents", ["#F28C1C", "#E8641B", "#2B2B2B"])]
            self.variants = [splash(W, H, c, acc, seed=int(cfg.get("seed", 3)) + k) for k, c in enumerate(pal)]
        elif self.type == "parchment":
            self.variants = [parchment(W, H, int(cfg.get("seed", 5)) + k) for k in range(max(1, len(pal)))]
        elif self.type == "image":
            files = cfg.get("files") or [cfg["file"]]
            paths = [style.file(f) for f in files]               # missing files fail now, not mid-render
            scale, dim_ = 1 + self.kb, float(cfg.get("dim", 0.0))

            def _load(p, scale=scale, dim_=dim_):
                im = ImageOps.fit(Image.open(p).convert("RGB"), (int(W * scale), int(H * scale)), Image.LANCZOS)
                return Image.blend(im, Image.new("RGB", im.size, (0, 0, 0)), dim_) if dim_ else im
            self.variants = _LazyImages(paths, _load)
        else:
            raise ValueError(f"unknown background type {self.type!r}")
        dim = float(cfg.get("dim", 0.0))
        if dim and self.type != "image":
            self.variants = [Image.blend(v, Image.new("RGB", v.size, (0, 0, 0)), dim) for v in self.variants]
        self._mix = {}

    @property
    def n(self) -> int:
        return len(self.variants)

    def _scene_zoom(self, k: int, since: float, sid, end: bool = False) -> Image.Image:
        """Zoom between the full image and the frame-sized centre; odd scenes run backwards (zoom out)."""
        v = self.variants[k % self.n]
        p = 1.0 if end else min(max(since / self.kb_period, 0.0), 1.0)
        if (sid or 0) % 2:
            p = 1.0 - p
        cw = v.width / (1 + self.kb * p)
        ch = cw * self.H / self.W
        x, y = (v.width - cw) / 2, (v.height - ch) / 2
        return v.resize((self.W, self.H), Image.BILINEAR, box=(x, y, x + cw, y + ch))

    def _one(self, k: int, t: float, since: float = 0.0, sid=None, end: bool = False) -> Image.Image:
        v = self.variants[k % self.n]
        if self.type == "image" and self.kb > 0 and self.kb_mode == "scene":
            return self._scene_zoom(k, since, sid, end)
        if self.type == "image" and self.kb > 0:
            p = (t % 60) / 60.0
            p = 1 - abs(2 * p - 1)            # slow zoom in/out loop, 60 s period
            ex_w, ex_h = v.width - self.W, v.height - self.H
            x, y = int(ex_w * p), int(ex_h * (1 - p) * 0.5)
            return v.crop((x, y, x + self.W, y + self.H))
        return v

    def _lvl(self, t: float) -> int:
        """Quantised brightness level (512 = unchanged); coarse steps keep frame reuse working."""
        if self.breathe <= 0:
            return 512
        return int(round((1 + self.breathe * math.sin(2 * math.pi * t / self.breathe_period)) * 512))

    def key(self, bg_index: int, since: float, prev: Optional[int], t: float, sid=None):
        f = self._f(since, prev, bg_index)
        motion = 0
        if self.type == "image" and self.kb > 0:
            # scene mode only moves during the first kb_period seconds, so frames after that can be reused
            motion = (int(min(since, self.kb_period) * 30) + 100000 * ((sid or 0) % 2)) if self.kb_mode == "scene" else int(t * 30)
        return (bg_index % self.n, (prev or 0) % self.n if f < 1 else None, int(f * 8), motion, self._lvl(t))

    def _f(self, since, prev, idx):
        if prev is None or prev % self.n == idx % self.n or self.fade <= 0:
            return 1.0
        return min(max(since / self.fade, 0.0), 1.0)

    def at(self, bg_index: int, since: float, prev: Optional[int], t: float, sid=None) -> Image.Image:
        img = self._at(bg_index, since, prev, t, sid)
        lvl = self._lvl(t)
        if lvl != 512:
            g = lvl / 512
            img = img.point([min(255, int(v * g + 0.5)) for v in range(256)] * 3)
        return img

    def _at(self, bg_index: int, since: float, prev: Optional[int], t: float, sid=None) -> Image.Image:
        f = self._f(since, prev, bg_index)
        cur = self._one(bg_index, t, since, sid)
        if f >= 1.0:
            return cur
        mk = (bg_index % self.n, prev % self.n, int(f * 8), int(t * 30) if self.kb else 0)
        if mk not in self._mix:
            self._mix = {mk: Image.blend(self._one(prev, t, since, None if sid is None else sid - 1, end=True), cur, int(f * 8) / 8)}
        return self._mix[mk]
