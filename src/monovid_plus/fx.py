"""Whole-frame effects.

Split by measured cost (see README, "Performance"):
  * PostFx (Python/Pillow, precomputed masks + noise pool, runs in C inside Pillow): grain, vignette, tint.
    FFmpeg's `noise` filter ran at ~9 fps at 1080p and `colorbalance` at ~15 fps, so these are not left to FFmpeg.
  * FFmpeg filter chain: grade, flicker, blur, fade (all fast).
"""
from __future__ import annotations

import subprocess
from typing import List, Optional

import numpy as np
from PIL import Image, ImageChops

PY_TYPES = {"grain", "vignette", "tint"}
FF_TYPES = {"grade", "flicker", "blur", "fade"}


def build_filter(fx: List[dict], fps: int = 30) -> str:
    """FFmpeg part of the chain (Python-side effects are skipped here)."""
    parts = []
    for e in fx or []:
        t = e.get("type")
        if t in PY_TYPES:
            continue
        if t == "grade":
            parts.append("eq=saturation={:.3f}:contrast={:.3f}:brightness={:.3f}:gamma={:.3f}".format(
                float(e.get("saturation", 1.0)), float(e.get("contrast", 1.0)),
                float(e.get("brightness", 0.0)), float(e.get("gamma", 1.0))))
        elif t == "flicker":
            amt, prob = float(e.get("amount", 0.06)), float(e.get("probability", 0.08))
            parts.append(f"eq=eval=frame:brightness='-{amt}*lt(random(0),{prob})'")
        elif t == "blur":
            parts.append(f"gblur=sigma={float(e.get('sigma', 1.0))}")
        elif t == "fade":
            parts.append(f"fade=t=in:st=0:d={float(e.get('in', 0.6))}")
        else:
            raise ValueError(f"unknown fx type {t!r}")
    return ",".join(parts)


class PostFx:
    """Vignette (multiply mask), tint + film grain (one add against a pool of noise frames). Deterministic."""
    POOL = 6

    def __init__(self, fx: List[dict], W: int, H: int, seed: int = 11):
        self.vig, self.pool = None, []
        grain = next((e for e in fx or [] if e.get("type") == "grain"), None)
        tint = next((e for e in fx or [] if e.get("type") == "tint"), None)
        vig = next((e for e in fx or [] if e.get("type") == "vignette"), None)
        for e in fx or []:
            if e.get("type") not in PY_TYPES | FF_TYPES:
                raise ValueError(f"unknown fx type {e.get('type')!r}")
        if vig:
            s = min(max(float(vig.get("strength", 0.5)), 0.0), 1.0)
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / np.sqrt(2)
            m = 1 - s * 0.9 * np.clip((r - 0.3) / 0.7, 0, 1) ** 1.7
            self.vig = Image.fromarray((m * 255).astype(np.uint8), "L").convert("RGB")
        if grain or tint:
            shift = np.array([float(x) for x in (tint or {}).get("rgb", [0, 0, 0])]) * 255 * 0.6
            std = float((grain or {}).get("amount", 0)) * 0.9
            rng = np.random.default_rng(seed)
            for _ in range(self.POOL if grain else 1):
                n = rng.normal(0, std, (H, W, 1)) if std else np.zeros((H, W, 1))
                arr = np.clip(128 + shift[None, None, :] + n, 0, 255).astype(np.uint8)
                self.pool.append(Image.fromarray(arr, "RGB"))

    @property
    def active(self) -> bool:
        return self.vig is not None or bool(self.pool)

    def key(self, frame_no: int):
        return (frame_no % len(self.pool)) if len(self.pool) > 1 else 0

    def apply(self, im: Image.Image, frame_no: int) -> Image.Image:
        if self.vig is not None:
            im = ImageChops.multiply(im, self.vig)
        if self.pool:
            im = ImageChops.add(im, self.pool[frame_no % len(self.pool)], 1.0, -128)
        return im


def apply_ffmpeg(im: Image.Image, vf: str) -> Image.Image:
    """Run one frame through the FFmpeg part of the chain (so `preview` matches the final video)."""
    if not vf:
        return im
    import io
    r = subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{im.width}x{im.height}",
                        "-i", "-", "-vf", vf, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                       input=im.tobytes(), capture_output=True)
    if r.returncode != 0 or not r.stdout:
        return im
    return Image.open(io.BytesIO(r.stdout)).convert("RGB")
