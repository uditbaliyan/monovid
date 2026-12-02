"""Rule-based thumbnail from a style pack's `thumbnail:` section (reference 4): parchment, serif headline,
short intro on the left, portrait on the right, red tag. No AI: you supply the portrait image."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageOps

from .fonts import FontStack
from .layers.background import BackgroundLayer
from .layers.overlays import portrait
from .style import color, load_style
from .text.layout import fit_block, draw_word


def make_thumbnail(style: str, title: str, out, *, text: str = "", tag: str = "", portrait_path: Optional[str] = None,
                   duration: str = "", size=(1280, 720)) -> Path:
    st = load_style(style)
    cfg = st.get("thumbnail", {}) or {}
    W, H = size
    bgcfg = {"background": cfg.get("background", st.get("background", {"type": "parchment"}))}
    from .style import Style
    canvas = BackgroundLayer(Style(bgcfg, st.base_dir), W, H).variants[0].copy().convert("RGBA")
    d = ImageDraw.Draw(canvas)
    ink = color(cfg.get("text_color", "#2a1d12"))
    head = FontStack(cfg.get("title_font") or st.get("text.font") or ["DejaVuSerif-Bold.ttf"], st.font_dirs())
    body = FontStack(cfg.get("body_font") or ["LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf"], st.font_dirs())
    # portrait on the right
    ps = int(H * 0.82)
    pimg = portrait(ps, title[:1], (150, 120, 90), portrait_path, st, 0.04)
    canvas.alpha_composite(pimg, (W - ps - int(W * 0.03), int(H * 0.12)))
    left_w = W - ps - int(W * 0.09)
    y = int(H * 0.06)
    if tag:
        tf = body.primary(int(H * 0.045))
        tw = tf.getlength(tag.upper())
        d.rectangle([int(W * 0.03), y, int(W * 0.03 + tw + 24), y + int(H * 0.075)], fill=color(cfg.get("tag_fill", "#C62828")))
        d.text((int(W * 0.03) + 12, y + int(H * 0.0375)), tag.upper(), font=tf, fill=(255, 255, 255), anchor="lm")
        y += int(H * 0.11)
    blk = fit_block([(i, w) for i, w in enumerate(title.split())], head, int(H * 0.13), left_w, H * 0.34, align="left",
                    line_spacing=1.05, balance=False)
    for ln in blk.lines:
        for it in ln.items:
            draw_word(d, int(W * 0.03) + it.x, y + ln.baseline, it.text, it.font, ink)
    y += blk.height + int(H * 0.03)
    d.rectangle([int(W * 0.03), y, int(W * 0.03) + int(left_w * 0.5), y + 5], fill=color(cfg.get("tag_fill", "#C62828")))
    y += int(H * 0.04)
    if text:
        tb = fit_block([(i, w) for i, w in enumerate(text.split())], body, int(H * 0.058), left_w, H * 0.9 - y, align="left",
                       line_spacing=1.2, balance=False)
        for ln in tb.lines:
            for it in ln.items:
                draw_word(d, int(W * 0.03) + it.x, y + ln.baseline, it.text, it.font, ink)
    if duration:
        f = body.primary(int(H * 0.05))
        w = f.getlength(duration) + 24
        d.rounded_rectangle([W - w - 16, H - int(H * 0.09) - 12, W - 16, H - 12], radius=8, fill=(0, 0, 0, 215))
        d.text((W - w / 2 - 16, H - int(H * 0.045) - 12), duration, font=f, fill=(255, 255, 255), anchor="mm")
    canvas.convert("RGB").save(out)
    return Path(out)
