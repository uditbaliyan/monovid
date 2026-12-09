"""`mvp doctor`: environment checks with plain-language fixes (idea from storyframe)."""
from __future__ import annotations

import importlib.metadata as md
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class Check:
    name: str
    status: str            # ok | warn | fail
    detail: str
    required: bool = True


def _ver(pkg: str):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def run_doctor(output_dir=None, hindi: bool = False) -> List[Check]:
    """hindi=True makes libraqm and a Devanagari font REQUIRED (they stay warnings otherwise)."""
    from PIL import features
    from .fonts import FontStack, resolve
    from .style import list_styles, load_style

    c: List[Check] = []
    v = sys.version_info
    c.append(Check("Python >= 3.9", "ok" if v >= (3, 9) else "fail", platform.python_version()))
    for pkg in ("Pillow", "numpy", "PyYAML", "fonttools", "requests"):
        ver = _ver(pkg)
        c.append(Check(f"dependency {pkg}", "ok" if ver else "fail", ver or "NOT INSTALLED (pip install -e .)"))
    ver = _ver("praatio")
    c.append(Check("praatio (TextGrid import)", "ok" if ver else "warn", ver or "not installed: `pip install praatio` for --textgrid", False))
    raqm = features.check("raqm")
    c.append(Check("Pillow libraqm (Hindi/Arabic shaping)", "ok" if raqm else ("fail" if hindi else "warn"),
                   "available" if raqm else "missing: conjuncts (क्ष, श्र) and matras render wrongly. Linux: apt install libraqm0 "
                   "then reinstall Pillow; Windows/macOS wheels may lack Raqm, so use a Pillow build or conda-forge pillow that has it", hindi))
    for tool in ("ffmpeg", "ffprobe"):
        exe = shutil.which(tool)
        if not exe:
            c.append(Check(tool, "fail", "not found on PATH. Install FFmpeg (apt install ffmpeg / brew install ffmpeg)"))
            continue
        out = subprocess.run([exe, "-version"], capture_output=True, text=True).stdout.splitlines()
        c.append(Check(tool, "ok", out[0] if out else exe))
    if shutil.which("ffmpeg"):
        enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        for name, label in (("libx264", "H.264 encoder (libx264)"), (" aac ", "AAC audio encoder")):
            c.append(Check(label, "ok" if name in enc else "fail", "available" if name in enc else "missing from this FFmpeg build"))
    # fonts: preferred font of each pack, and a Devanagari-capable font for the Hindi packs
    for sname in list_styles():
        st = load_style(sname)
        names = st.get("text.font") or []
        lines = (st.get("text.lines") or [])
        for ln in lines:
            names = list(names) + list(ln.get("font") or [])
        if not names:
            continue
        have = resolve(names[0], st.font_dirs())
        c.append(Check(f"font for style {sname}", "ok" if have else "warn",
                       Path(have).name if have else f"preferred '{names[0]}' not installed; fallback fonts will be used", False))
    try:
        from .fonts import _cmap
        names = ["NotoSansDevanagari-Bold.ttf", "NotoSerifDevanagari-Bold.ttf", "Poppins-Bold.ttf"]
        f = FontStack(names).pick("\u092e\u0941\u091d\u0938\u0947", 40)
        has = 0x0915 in _cmap(f.path)
        c.append(Check("a font with Devanagari glyphs", "ok" if has else ("fail" if hindi else "warn"),
                       Path(f.path).name if has else "none found: install Noto Sans/Serif Devanagari "
                       "(Linux: apt install fonts-noto-core; or put the .ttf in ./fonts or $MONOVID_FONT_DIR)", hindi))
    except Exception as e:  # pragma: no cover
        c.append(Check("a font with Devanagari glyphs", "fail", str(e)))
    for mod, label in (("faster_whisper", "faster-whisper (whisper aligner)"),):
        try:
            __import__(mod)
            c.append(Check(label, "ok", "installed", False))
        except ImportError:
            c.append(Check(label, "warn", "not installed (optional)", False))
    c.append(Check("MFA (mfa aligner)", "ok" if shutil.which("mfa") else "warn",
                   shutil.which("mfa") or "not on PATH (optional; or import a TextGrid with --textgrid)", False))
    d = Path(output_dir) if output_dir else Path.cwd()
    ok = d.is_dir() and os.access(d, os.W_OK)
    if ok:
        try:
            with tempfile.NamedTemporaryFile(dir=d):
                pass
        except OSError:
            ok = False
    c.append(Check(f"output directory writable ({d})", "ok" if ok else "fail", "writable" if ok else "not writable or missing"))
    return c


def format_doctor(checks: List[Check]) -> str:
    mark = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}
    lines = [f"[{mark[k.status]}] {k.name}: {k.detail}" for k in checks]
    bad = [k for k in checks if k.status == "fail" and k.required]
    lines.append("RESULT: " + ("all required checks passed" if not bad else f"{len(bad)} required check(s) FAILED"))
    return "\n".join(lines)
