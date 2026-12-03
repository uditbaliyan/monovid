"""Post-render verification (idea from storyframe): the file we hand to YouTube is what we think it is."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional


class VerifyError(RuntimeError):
    pass


def _fps(rate: str) -> float:
    n, _, d = (rate or "0/1").partition("/")
    return float(n) / float(d or 1)


def probe(path) -> dict:
    exe = shutil.which("ffprobe")
    if not exe:
        raise VerifyError("ffprobe not found on PATH (it ships with ffmpeg)")
    r = subprocess.run([exe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise VerifyError(f"ffprobe could not read {path}: {r.stderr.strip() or 'unknown error'}")
    return json.loads(r.stdout)


def verify_output(path, width: int, height: int, fps: float, expected_duration: float, *, duration_tol: float = 0.15,
                  decode: bool = True) -> dict:
    """Raises VerifyError listing every problem; returns a summary dict when the file is sound."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        raise VerifyError(f"output {p} is missing or empty")
    data = probe(p)
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    problems, notes = [], []
    if v is None:
        problems.append("no video stream")
    else:
        if (v.get("width"), v.get("height")) != (width, height):
            problems.append(f"resolution {v.get('width')}x{v.get('height')} != {width}x{height}")
        if v.get("codec_name") != "h264":
            problems.append(f"video codec {v.get('codec_name')} != h264")
        if v.get("pix_fmt") != "yuv420p":
            problems.append(f"pixel format {v.get('pix_fmt')} != yuv420p")
        if abs(_fps(v.get("r_frame_rate")) - fps) > 0.01:
            problems.append(f"frame rate {v.get('r_frame_rate')} != {fps:g}")
        if v.get("color_space") not in ("bt709", None):
            notes.append(f"colour matrix {v.get('color_space')} (expected bt709)")
        elif v.get("color_space") is None:
            notes.append("colour matrix is not tagged (colours may differ slightly between players)")
    if a is None:
        problems.append("no audio stream")
    dur = float(data.get("format", {}).get("duration") or 0)
    if abs(dur - expected_duration) > duration_tol + 1.0 / fps:
        problems.append(f"duration {dur:.3f}s differs from expected {expected_duration:.3f}s")
    if decode and not problems:
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "null", "-"], capture_output=True, text=True)
        if r.returncode != 0 or r.stderr.strip():
            problems.append(f"decode errors: {r.stderr.strip()[:300] or 'non-zero exit'}")
    if problems:
        raise VerifyError("output verification failed: " + "; ".join(problems))
    fmt = data.get("format", {})
    faststart = _faststart(p)
    if not faststart:
        notes.append("moov atom is at the end of the file (no +faststart): slower to start streaming")
    return {"video": f"{v['codec_name']} {v['width']}x{v['height']} {_fps(v['r_frame_rate']):g}fps {v['pix_fmt']}",
            "audio": f"{a.get('codec_name')} {a.get('sample_rate')}Hz x{a.get('channels')}", "duration": dur,
            "size_mb": round(p.stat().st_size / 1e6, 2), "bitrate_kbps": round(int(fmt.get("bit_rate") or 0) / 1000),
            "faststart": faststart, "notes": notes}


def _faststart(p: Path) -> bool:
    """True when the 'moov' atom comes before 'mdat' (progressive-download friendly MP4)."""
    try:
        with open(p, "rb") as f:
            head = f.read(1 << 16)
        m, d = head.find(b"moov"), head.find(b"mdat")
        return m != -1 and (d == -1 or m < d)
    except OSError:
        return False
