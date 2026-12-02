"""Stages 5+6: draw frames (Pillow) and pipe them into ffmpeg with the audio.

Layout: the current topic image sits in the centre; earlier images in the same
paragraph slide left, shrink and fade. Every image has a fractional "age"
(-1 = about to enter from the right, 0 = current, 3 = gone) and a pose is
interpolated between keyframes. Age changes with cosine easing, so everything
moves smoothly. A new paragraph pushes the old images out and shifts the
background colour.
"""
from __future__ import annotations

import math
import subprocess
from bisect import bisect_right
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageOps

from .fonts import load_font
from .images import placeholder
from .timeline import Segment

# age -> (x offset in half-widths from centre, scale, alpha)
_KEYS = [
    (-1.0, (1.20, 0.80, 0.00)),
    (0.0, (0.00, 1.00, 1.00)),
    (1.0, (-0.62, 0.55, 0.65)),
    (2.0, (-0.95, 0.38, 0.35)),
    (3.0, (-1.30, 0.30, 0.00)),
]
_PALETTE = [(24, 28, 38), (38, 24, 44), (20, 40, 40), (44, 34, 20), (22, 30, 52)]


@dataclass
class RenderConfig:
    width: int = 1280
    height: int = 720
    fps: int = 30
    transition: float = 0.45  # seconds
    lead: float = 0.15        # start moving this long before the phrase is spoken
    font_size: int = 34
    crf: int = 20


def cos_interp(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return (1 - math.cos(math.pi * x)) / 2


def pose(age: float) -> Tuple[float, float, float]:
    age = min(3.0, max(-1.0, age))
    for (a0, p0), (a1, p1) in zip(_KEYS, _KEYS[1:]):
        if age <= a1:
            f = (age - a0) / (a1 - a0)
            return tuple(u + (v - u) * f for u, v in zip(p0, p1))  # type: ignore
    return _KEYS[-1][1]


def _lerp(a, b, f):
    return tuple(int(x + (y - x) * f) for x, y in zip(a, b))


class Renderer:
    def __init__(self, segs: List[Segment], cfg: RenderConfig):
        self.segs, self.cfg = segs, cfg
        self.starts = [max(0.0, s.start - cfg.lead) for s in segs]
        self.box = (int(cfg.width * 0.56), int(cfg.height * 0.62))
        self.font = load_font(cfg.font_size)
        self._imgs: Dict[int, Image.Image] = {}
        self._last: Optional[Tuple[int, bytes]] = None

    def _image(self, j: int) -> Image.Image:
        if j not in self._imgs:
            seg = self.segs[j]
            im = Image.open(seg.image).convert("RGB") if seg.image else placeholder(seg.query)
            self._imgs[j] = ImageOps.contain(im, self.box, Image.LANCZOS)
            for old in [k for k in self._imgs if k < j - 5]:
                del self._imgs[old]
        return self._imgs[j]

    def _state_age(self, j: int, cur: int) -> float:
        if self.segs[j].paragraph != self.segs[cur].paragraph:
            return 3.0
        return float(min(cur - j, 3))

    def frame_bytes(self, t: float) -> bytes:
        cfg, segs = self.cfg, self.segs
        i = max(bisect_right(self.starts, t) - 1, 0)
        p = cos_interp((t - self.starts[i]) / cfg.transition)
        if p >= 1.0 and self._last and self._last[0] == i:
            return self._last[1]

        prev_para = segs[i - 1].paragraph if i > 0 else segs[i].paragraph
        bg = _lerp(_PALETTE[prev_para % len(_PALETTE)], _PALETTE[segs[i].paragraph % len(_PALETTE)], p)
        canvas = Image.new("RGB", (cfg.width, cfg.height), bg)
        draw = ImageDraw.Draw(canvas)

        items = []
        for j in range(max(0, i - 4), i + 1):
            before = -1.0 if j == i else self._state_age(j, i - 1)
            after = self._state_age(j, i)
            if i == 0:
                before = -1.0
            items.append((before + (after - before) * p, j))
        for age, j in sorted(items, reverse=True):  # oldest drawn first
            x, scale, alpha = pose(age)
            if alpha < 0.02:
                continue
            base = self._image(j)
            w, h = max(2, int(base.width * scale)), max(2, int(base.height * scale))
            im = base.resize((w, h), Image.BILINEAR)
            cx, cy = cfg.width / 2 + x * cfg.width / 2, cfg.height * 0.46
            pos = (int(cx - w / 2), int(cy - h / 2))
            canvas.paste(im, pos, Image.new("L", im.size, int(255 * alpha)))
            cap = segs[j].query[:42]
            tw = draw.textlength(cap, font=self.font) * (0.5 + 0.5 * scale)
            draw.text((cx - tw / 2, pos[1] + h + 14), cap, font=self.font,
                      fill=_lerp(bg, (245, 245, 245), alpha))
        data = canvas.tobytes()
        self._last = (i, data)
        return data


def render_video(segs: List[Segment], audio_path, out_path, duration: float,
                 cfg: Optional[RenderConfig] = None,
                 progress: Optional[Callable[[int, int], None]] = None) -> None:
    cfg = cfg or RenderConfig()
    cfg.width -= cfg.width % 2
    cfg.height -= cfg.height % 2
    r = Renderer(segs, cfg)
    n_frames = int(math.ceil(duration * cfg.fps))
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{cfg.width}x{cfg.height}",
           "-r", str(cfg.fps), "-i", "-", "-i", str(audio_path),
           "-c:v", "libx264", "-preset", "medium", "-crf", str(cfg.crf), "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for k in range(n_frames):
            proc.stdin.write(r.frame_bytes(k / cfg.fps))
            if progress and k % cfg.fps == 0:
                progress(k, n_frames)
        proc.stdin.close()
        err = proc.stderr.read().decode()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed:\n{err}")
    except BrokenPipeError:
        raise RuntimeError(f"ffmpeg exited early:\n{proc.stderr.read().decode()}")
