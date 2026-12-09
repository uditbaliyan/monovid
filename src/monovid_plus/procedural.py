"""T0 backdrops: dark procedural stills (no download, no GenAI, deterministic per seed).

fog, dust, rain, scanlines, vhs. Pair them with the existing per-scene Ken Burns zoom and the style's `fx`
(grain, vignette, flicker) for movement. They are STILLS: looping background video is not built.

    from monovid_plus.procedural import procedural
    procedural("fog", (1080, 1920), seed=3).save("fog.jpg")
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

Size = Tuple[int, int]


def _noise(w: int, h: int, rng, octaves: Sequence[int] = (4, 8, 16, 32)) -> np.ndarray:
    """Sum of upsampled random grids -> smooth cloud noise in 0..1."""
    acc = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in octaves:
        gh, gw = max(2, h // (h // o or 1) if False else o), max(2, int(o * w / h) or 2)
        g = rng.random((gh, gw)).astype(np.float32)
        up = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32) / 255.0
        acc += up * amp
        tot += amp
        amp *= 0.55
    acc /= tot
    return (acc - acc.min()) / max(float(acc.max() - acc.min()), 1e-6)


def _vignette(arr: np.ndarray, strength: float = 0.75) -> np.ndarray:
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / math.sqrt(2)
    return arr * (1 - strength * np.clip(d, 0, 1) ** 1.6)[..., None]


def _to_img(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def fog(size: Size, seed: int = 0, tint=(46, 54, 62), base=(6, 7, 9)) -> Image.Image:
    w, h = size
    rng = np.random.default_rng(seed)
    n = _noise(w, h, rng) ** 1.4
    t, b = np.array(tint, np.float32), np.array(base, np.float32)
    arr = b + (t - b) * n[..., None]
    grad = np.linspace(0.55, 1.15, h, dtype=np.float32)[:, None, None]          # a bit lighter near the bottom (ground fog)
    return _to_img(_vignette(arr * grad))


def dust(size: Size, seed: int = 0, tint=(30, 28, 26), base=(5, 5, 6), specks: int = 420) -> Image.Image:
    w, h = size
    rng = np.random.default_rng(seed)
    n = _noise(w, h, rng, (2, 4))
    bg = np.array(base, np.float32) + (np.array(tint, np.float32) - np.array(base, np.float32)) * n[..., None]
    layer = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(layer)
    for _ in range(specks):
        x, y, r = rng.random() * w, rng.random() * h, 0.6 + rng.random() * 2.4 * (h / 1080)
        d.ellipse([x - r, y - r, x + r, y + r], fill=int(60 + rng.random() * 160))
    layer = layer.filter(ImageFilter.GaussianBlur(0.8))
    arr = bg + np.asarray(layer, np.float32)[..., None] * np.array([0.9, 0.85, 0.75], np.float32)
    return _to_img(_vignette(arr, 0.8))


def rain(size: Size, seed: int = 0, base=(8, 10, 14), streaks: int = 700) -> Image.Image:
    w, h = size
    rng = np.random.default_rng(seed)
    layer = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(layer)
    slant = 0.18
    for _ in range(streaks):
        x, y = rng.random() * (w + h * slant), rng.random() * h
        ln = (0.03 + rng.random() * 0.07) * h
        d.line([x, y, x - ln * slant, y + ln], fill=int(40 + rng.random() * 110), width=max(1, int(h / 900)))
    layer = layer.filter(ImageFilter.GaussianBlur(0.7))
    n = _noise(w, h, rng, (3, 6))
    arr = np.array(base, np.float32) + n[..., None] * 14 + np.asarray(layer, np.float32)[..., None] * np.array([0.55, 0.65, 0.8], np.float32)
    return _to_img(_vignette(arr, 0.7))


def scanlines(size: Size, seed: int = 0, base=(10, 14, 12), glow=(26, 44, 36), pitch: int = 4) -> Image.Image:
    w, h = size
    rng = np.random.default_rng(seed)
    n = _noise(w, h, rng, (2, 3))
    arr = np.array(base, np.float32) + (np.array(glow, np.float32) - np.array(base, np.float32)) * n[..., None]
    pitch = max(2, int(pitch * h / 1080))
    rows = (np.arange(h) % pitch < pitch / 2).astype(np.float32) * 0.55 + 0.45
    return _to_img(_vignette(arr * rows[:, None, None], 0.6))


def vhs(size: Size, seed: int = 0) -> Image.Image:
    w, h = size
    rng = np.random.default_rng(seed)
    arr = np.asarray(scanlines(size, seed, base=(14, 12, 20), glow=(40, 30, 54)), np.float32).copy()
    for _ in range(max(3, h // 220)):                                           # horizontal tear bands, shifted sideways
        y, bh = int(rng.random() * h), int(2 + rng.random() * h * 0.02)
        shift = int((rng.random() - 0.5) * w * 0.08)
        arr[y:y + bh] = np.roll(arr[y:y + bh], shift, axis=1) * 1.25
    arr[..., 0] = np.roll(arr[..., 0], max(2, w // 300), axis=1)               # red/blue fringing
    arr[..., 2] = np.roll(arr[..., 2], -max(2, w // 300), axis=1)
    return _to_img(arr + rng.normal(0, 4, arr.shape).astype(np.float32))


KINDS: Dict[str, Callable[..., Image.Image]] = {"fog": fog, "dust": dust, "rain": rain, "scanlines": scanlines, "vhs": vhs}


def procedural(kind: str, size: Size, seed: int = 0) -> Image.Image:
    if kind not in KINDS:
        raise ValueError(f"unknown procedural kind {kind!r}; choose from {', '.join(KINDS)}")
    return KINDS[kind](tuple(int(x) for x in size), int(seed))
