"""Compositor + renderer.

Per frame: background (cached) -> host frames -> waveform -> overlays -> translation -> text layer
-> cards. The text layer is cached by the mode's key(t); if the combined key equals the previous frame
the previous bytes are reused. Frames are piped to FFmpeg, which applies the style's FX chain."""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import shlex
import subprocess
import sys
import time
from collections import deque
from bisect import bisect_right
from pathlib import Path
from typing import Callable, Dict, Optional

from PIL import Image

from .analysis import Envelope, compute_envelope
from .data import Plan
from .fonts import FontStack
from .fx import PostFx, apply_ffmpeg, build_filter
from .layers.background import BackgroundLayer
from .layers.cards import CardLayer, TranslationLine
from .layers.overlays import FramesLayer, OverlayLayer
from .layers.progress import ProgressLayer
from .layers.waveform import WaveformLayer
from .style import Style, load_style
from .text.modes import Ctx, make_mode


class _Runtime:
    def __init__(self, style: Style, plan: Plan, env: Optional[Envelope], W: int, H: int):
        self.style = style
        self.stack = FontStack(style.get("text.font") or ["DejaVuSans-Bold.ttf"], style.font_dirs())
        self.bg = BackgroundLayer(style, W, H)
        self.wave = WaveformLayer(style, W, H, env)
        self.frames = FramesLayer(style, W, H, plan.words)
        self.overlays = OverlayLayer(style, W, H)
        ctx = Ctx(plan.words, style, self.stack, W, H, plan.fps, plan.sentences)
        self.mode = make_mode(style.get("text.mode", "phrase"), ctx)


class Compositor:
    def __init__(self, plan: Plan, env: Optional[Envelope] = None, style_overrides: Optional[dict] = None,
                 clip: Optional[tuple] = None):
        """clip=(t0, t1) is the part being rendered; it drives the Shorts progress bar (`shorts.progress_bar`)."""
        self.plan, self.env = plan, env
        W, H = (int(x) for x in plan.size.lower().split("x"))
        self.W, self.H = W - W % 2, H - H % 2
        ov = {"size": f"{self.W}x{self.H}", **(style_overrides or {})}
        self.main = load_style(plan.style, ov)
        names = {plan.style} | {s["style"] for s in plan.scenes}
        styles = {n: (self.main if n == plan.style else load_style(n, ov)) for n in names}
        self.rt: Dict[str, _Runtime] = {n: _Runtime(s, plan, env, self.W, self.H) for n, s in styles.items()}
        main_rt = self.rt[plan.style]
        self.cards = CardLayer(plan.cards, self.main, main_rt.stack, self.W, self.H)
        self.trans = TranslationLine(self.main, plan.sentences, plan.words, self.W, self.H)
        self.starts = [s["start"] for s in plan.scenes]
        self.post = PostFx(self.main.get("fx", []) or [], self.W, self.H)
        self.progress = ProgressLayer(self.main.get("shorts.progress_bar"), self.W, self.H, clip,
                                      float(self.main.get("shorts.safe_zones.top", 0.0)))
        self._last = None

    def _scene(self, t: float):
        k = max(bisect_right(self.starts, t) - 1, 0)
        sc = self.plan.scenes[k]
        prev = self.plan.scenes[k - 1] if k > 0 and self.plan.scenes[k - 1]["style"] == sc["style"] else None
        return sc, (prev["bg"] if prev else None)

    def state_key(self, t: float, visual_only: bool = False):
        """Cheap: identical key <=> identical frame. visual_only ignores the audio-reactive waveform
        (used by the stillness report: a bouncing waveform is not a scene change)."""
        sc, prev = self._scene(t)
        rt = self.rt[sc["style"]]
        return (sc["style"], rt.bg.key(sc["bg"], t - sc["start"], prev, t, sc["id"]), rt.frames.key(t),
                None if visual_only else rt.wave.key(t),
                rt.mode.key(t), self.trans.key(t), self.cards.key(t), self.progress.key(t))

    def frame(self, t: float, post: bool = True) -> Image.Image:
        sc, prev = self._scene(t)
        rt = self.rt[sc["style"]]
        canvas = rt.bg.at(sc["bg"], t - sc["start"], prev, t, sc["id"]).copy()
        if rt.frames.items:
            rt.frames.draw(t, canvas)
        rt.wave.draw(t, canvas)
        rt.overlays.draw(canvas)
        self.progress.draw(t, canvas)
        for layer in (self.trans.draw(t), rt.mode.draw(t), self.cards.draw(t)):
            if layer:
                img, xy = layer
                canvas.paste(img, xy, img)
        if post and self.post.active:
            canvas = self.post.apply(canvas, self._fno(t))
        return canvas

    def _fno(self, t: float) -> int:
        return int(math.floor(t * self.plan.fps + 1e-6))

    def frame_bytes(self, t: float) -> bytes:
        k = (self.state_key(t), self.post.key(self._fno(t)) if self.post.active else 0)
        if self._last and self._last[0] == k:
            return self._last[1]
        data = self.frame(t).tobytes()
        self._last = (k, data)
        return data


_W = None


def _w_init(plan, env, ov=None, clip=None):
    global _W
    _W = Compositor(plan, env, ov, clip)


def _w_gen(span):
    f0, n, fps = span              # absolute frame numbers; frame n is shown over [n/fps,(n+1)/fps) so it is sampled at its midpoint
    return [_W.frame_bytes((f0 + k + 0.5) / fps) for k in range(n)]


def iter_frames(plan: Plan, env, start: float, n: int, workers: int = 1, chunk: int = 10,
                style_overrides: Optional[dict] = None, clip: Optional[tuple] = None):
    """Yield n raw RGB frames. workers>1 renders chunks in parallel processes (ordered, bounded memory)."""
    f_start = int(round(start * plan.fps))
    if workers <= 1:
        comp = Compositor(plan, env, style_overrides, clip)
        for k in range(n):
            yield comp.frame_bytes((f_start + k + 0.5) / plan.fps)
        return
    ctx = mp.get_context("spawn" if sys.platform.startswith("win") else "fork")
    spans = [(f_start + a, min(chunk, n - a), plan.fps) for a in range(0, n, chunk)]
    with ctx.Pool(workers, _w_init, (plan, env, style_overrides, clip)) as pool:
        pending, it = deque(), iter(spans)
        for _ in range(workers * 2):
            sp = next(it, None)
            if sp:
                pending.append(pool.apply_async(_w_gen, (sp,)))
        while pending:
            frames = pending.popleft().get()
            sp = next(it, None)
            if sp:
                pending.append(pool.apply_async(_w_gen, (sp,)))
            yield from frames


def default_workers() -> int:
    return max(1, min((os.cpu_count() or 2) - 1, 6))


def load_env(plan: Plan, cache_dir=".monovid_cache") -> Optional[Envelope]:
    if plan.audio and Path(plan.audio).exists():
        return compute_envelope(plan.audio, cache_dir)
    return None


def preview(plan: Plan, t: float, out_png, env: Optional[Envelope] = None, cache_dir=".monovid_cache") -> Path:
    env = env or load_env(plan, cache_dir)
    comp = Compositor(plan, env)
    apply_ffmpeg(comp.frame(t), build_filter(comp.main.get("fx", []), plan.fps)).save(out_png)
    return Path(out_png)


def build_ffmpeg_cmd(plan: Plan, comp: "Compositor", out, audio, start: float, end: float, crf: int, preset: str,
                     abitrate: str = "192k") -> list:
    """The exact ffmpeg command (also what --dry-run prints). BT.709 tagged, keyframe every 2 s, faststart."""
    vf = ",".join(x for x in (build_filter(comp.main.get("fx", []), plan.fps),
                              "scale=out_color_matrix=bt709:out_range=tv", "format=yuv420p") if x)
    return ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{comp.W}x{comp.H}",
            "-r", str(plan.fps), "-i", "-", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(audio),
            "-map", "0:v:0", "-map", "1:a:0", "-vf", vf, "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-g", str(max(1, round(plan.fps * 2))), "-c:a", "aac", "-b:a", abitrate, "-shortest",
            "-movflags", "+faststart", str(out)]


def render_video(plan: Plan, out, *, audio=None, env: Optional[Envelope] = None, start: float = 0.0,
                 end: Optional[float] = None, workers: Optional[int] = None, crf: int = 20, preset: str = "medium",
                 cache_dir=".monovid_cache", dry_run: bool = False,
                 progress: Optional[Callable[[int, int, float], None]] = None,
                 style_overrides: Optional[dict] = None, clip: Optional[tuple] = None, abitrate: str = "192k") -> Path:
    audio = audio or plan.audio
    if not audio or not Path(audio).exists():
        raise FileNotFoundError(f"audio file not found: {audio!r} (pass --audio)")
    env = env or load_env(plan, cache_dir)
    comp = Compositor(plan, env, style_overrides, clip)          # also validates styles/assets before any frame is drawn
    end = min(end or plan.duration, plan.duration)
    n = int(round((end - start) * plan.fps))
    workers = default_workers() if workers is None else workers
    cmd = build_ffmpeg_cmd(plan, comp, out, audio, start, end, crf, preset, abitrate)
    if dry_run:
        print(f"# {n} frames of {comp.W}x{comp.H} piped to:\n" + shlex.join(cmd))
        return Path(out)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    t0 = time.time()
    try:
        for k, data in enumerate(iter_frames(plan, env, start, n, workers, style_overrides=style_overrides, clip=clip)):
            proc.stdin.write(data)
            if progress and k % plan.fps == 0:
                progress(k, n, time.time() - t0)
        proc.stdin.close()
        err = proc.stderr.read().decode()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed:\n{err}")
    except BrokenPipeError:
        raise RuntimeError(f"ffmpeg exited early:\n{proc.stderr.read().decode()}")
    return Path(out)
