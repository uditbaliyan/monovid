"""Static overlays (logo/badge/button/text/watermark/image) and host frames with active-speaker glow."""
from __future__ import annotations

from bisect import bisect_right
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageOps

from ..fonts import FontStack
from ..style import Style, color

Item = Tuple[Image.Image, Tuple[int, int]]


def _anchor_xy(anchor, w, h, W, H, margin):
    ax = {"left": margin, "right": W - w - margin, "center": (W - w) // 2}
    ay = {"top": margin, "bottom": H - h - margin, "center": (H - h) // 2}
    if isinstance(anchor, (list, tuple)):          # explicit fractions of the frame: top-left corner of item
        return int(anchor[0] * W), int(anchor[1] * H)
    parts = str(anchor).replace("-", "_").split("_")
    v = next((p for p in parts if p in ("top", "bottom")), "center")
    hz = next((p for p in parts if p in ("left", "right")), "center")
    return ax[hz], ay[v]


def _stack(cfg, style, key="font"):
    return FontStack(cfg.get(key) or style.get("text.font") or ["DejaVuSans-Bold.ttf"], style.font_dirs())


def _text_img(lines, stack, size, fill, stroke=0, stroke_fill=(0, 0, 0, 255), spacing=1.1) -> Image.Image:
    f = stack.primary(size)
    asc, desc = f.getmetrics()
    widths = [stack.pick(l, size).getlength(l) for l in lines]
    pad = stroke + 4
    im = Image.new("RGBA", (int(max(widths)) + 2 * pad, int((asc + desc) * spacing * len(lines)) + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for k, l in enumerate(lines):
        d.text((pad + (max(widths) - widths[k]) / 2, pad + asc + k * (asc + desc) * spacing), l,
               font=stack.pick(l, size), fill=fill, anchor="ls", stroke_width=stroke,
               stroke_fill=stroke_fill if stroke else None)
    return im


def make_overlay(cfg: dict, style: Style, W: int, H: int) -> Item:
    typ, m = cfg.get("type", "image"), int(cfg.get("margin", 0.02) * H)
    anchor = cfg.get("anchor", "top_left")
    if typ == "image":
        im = Image.open(style.file(cfg["file"])).convert("RGBA")
        w = int(cfg.get("w_pct", 12) / 100 * W)
        im = im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)
        if float(cfg.get("opacity", 1.0)) < 1.0:                       # logo / watermark opacity
            im.putalpha(im.getchannel("A").point(lambda v: int(v * float(cfg["opacity"]))))
    elif typ == "badge":                       # round logo badge with text
        d_ = int(cfg.get("size_pct", 9) / 100 * H)
        im = Image.new("RGBA", (d_, d_), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        dr.ellipse([0, 0, d_ - 1, d_ - 1], fill=color(cfg.get("fill", "#F4F000")), outline=color(cfg.get("ring", "#2B2B2B")),
                   width=max(2, d_ // 22))
        lines = cfg.get("text", "LOGO").split("\n")
        t = _text_img(lines, _stack(cfg, style), max(8, int(d_ * 0.2)), color(cfg.get("color", "#222222")), spacing=1.0)
        t.thumbnail((int(d_ * 0.8), int(d_ * 0.8)))
        im.alpha_composite(t, ((d_ - t.width) // 2, (d_ - t.height) // 2))
    elif typ == "button":                      # e.g. a SUBSCRIBE pill
        sz = int(cfg.get("size_pct", 2.2) / 100 * H)
        t = _text_img([cfg.get("text", "SUBSCRIBE")], _stack(cfg, style), sz, color(cfg.get("color", "#ffffff")))
        pw, ph = int(t.width + sz * 1.4), int(t.height + sz * 0.5)
        im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        ImageDraw.Draw(im).rounded_rectangle([0, 0, pw - 1, ph - 1], radius=ph // 2, fill=color(cfg.get("fill", "#E11D2E")))
        im.alpha_composite(t, ((pw - t.width) // 2, (ph - t.height) // 2))
    elif typ in ("text", "watermark"):
        sz = int(cfg.get("size_pct", 5 if typ == "watermark" else 4) / 100 * H)
        col = color(cfg.get("color", "#000000" if typ == "watermark" else "#ffffff"))
        if typ == "watermark":
            col = (col[0], col[1], col[2], int(255 * float(cfg.get("opacity", 0.12))))
        im = _text_img(str(cfg.get("text", "")).split("\n"), _stack(cfg, style), sz, col,
                       stroke=int(cfg.get("stroke", 0)))
        if typ == "watermark":
            im = im.rotate(float(cfg.get("angle", -20)), expand=True, resample=Image.BICUBIC)
            anchor = cfg.get("anchor", "center")
    else:
        raise ValueError(f"unknown overlay type {typ!r}")
    x, y = _anchor_xy(anchor, im.width, im.height, W, H, m)
    if "x" in cfg:
        x = int(cfg["x"] * W - im.width / 2)
    if "y" in cfg:
        y = int(cfg["y"] * H - im.height / 2)
    return im, (x, y)


def portrait(size: int, label: str, tint, file: Optional[str], style: Style, radius: float) -> Image.Image:
    if file:
        im = ImageOps.fit(Image.open(style.file(file)).convert("RGB"), (size, size), Image.LANCZOS)
    else:                                         # placeholder: gradient + silhouette + initial
        im = Image.new("RGB", (size, size), tint[:3])
        d = ImageDraw.Draw(im)
        dark = tuple(int(c * 0.55) for c in tint[:3])
        d.ellipse([size * .32, size * .2, size * .68, size * .56], fill=dark)
        d.ellipse([size * .12, size * .6, size * .88, size * 1.3], fill=dark)
        f = FontStack(["DejaVuSans-Bold.ttf"]).primary(int(size * .22))
        d.text((size * .5, size * .38), label[:1].upper(), font=f, fill=(255, 255, 255), anchor="mm")
    out = im.convert("RGBA")
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size - 1, size - 1], radius=int(size * radius), fill=255)
    out.putalpha(mask)
    return out


class FramesLayer:
    """Host/avatar frames. The frame of whoever is speaking gets a glowing ring."""

    def __init__(self, style: Style, W: int, H: int, words):
        self.items = []
        self.words = words
        self.starts = [w.start for w in words]
        glow = color(style.get("frames_glow", "#FFD84D"))
        tints = [(184, 80, 66), (60, 110, 160), (90, 140, 90), (150, 110, 60)]
        for k, cfg in enumerate(style.get("frames", []) or []):
            size = int(cfg.get("size", 0.28) * H)
            rad = float(cfg.get("radius", 0.12))
            who = str(cfg.get("who", "ABCD"[k % 4]))
            img = portrait(size, cfg.get("label", who), color(cfg.get("tint", tints[k % 4])), cfg.get("file"), style, rad)
            pad = int(size * 0.18)
            variants = []
            for active in (False, True):
                v = Image.new("RGBA", (size + 2 * pad, size + 2 * pad), (0, 0, 0, 0))
                d = ImageDraw.Draw(v)
                bw = max(3, size // 36)
                if active:
                    g = Image.new("RGBA", v.size, (0, 0, 0, 0))
                    ImageDraw.Draw(g).rounded_rectangle([pad - bw, pad - bw, pad + size + bw, pad + size + bw],
                                                        radius=int(size * rad) + bw, outline=glow, width=bw * 3)
                    v.alpha_composite(g.filter(ImageFilter.GaussianBlur(size * 0.04)))
                d.rounded_rectangle([pad - bw, pad - bw, pad + size + bw - 1, pad + size + bw - 1],
                                    radius=int(size * rad) + bw, outline=glow if active else (255, 255, 255, 255), width=bw)
                v.alpha_composite(img, (pad, pad))
                variants.append(v)
            x = int(cfg.get("x", 0.02 + 0.8 * k) * W) - pad
            y = int(cfg.get("y", 0.03) * H) - pad
            self.items.append((who, variants, (x, y)))

    def _active(self, t):
        i = bisect_right(self.starts, t) - 1
        if i < 0:
            return ""
        w = self.words[i]
        return w.speaker if t <= w.end + 0.4 else ""

    def key(self, t):
        return self._active(t) if self.items else None

    def draw(self, t, canvas):
        act = self._active(t)
        for who, variants, xy in self.items:
            v = variants[1 if who == act else 0]
            canvas.paste(v, xy, v)


class OverlayLayer:
    def __init__(self, style: Style, W: int, H: int):
        self.items: List[Item] = [make_overlay(c, style, W, H) for c in (style.get("overlays", []) or [])]

    def draw(self, canvas: Image.Image):
        for im, xy in self.items:
            canvas.paste(im, xy, im)
