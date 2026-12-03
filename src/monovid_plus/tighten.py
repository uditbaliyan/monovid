"""Tighten dead air in the narration (the useful half of jumpcutter), done with word timings.

* cuts only inside the gaps between aligned words, keeping a natural pause (shorter after a comma/word,
  longer after a sentence / paragraph, and never shorter than an explicit `(pause N)` in the script);
* every cut is re-checked against the audio's own speech activity, so a misaligned word can never get clipped;
* each join gets a short fade (default 12 ms) so cuts do not click;
* all word timings are remapped through the exact cut list, so no re-alignment is needed;
* optional global `speed` via a chained `atempo` (pitch preserved), like vidtool.
Nothing is written to disk frame by frame, the audio never has to fit in memory (ffmpeg does the edit).
"""
from __future__ import annotations

import bisect
import shlex
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from .analysis import Envelope, compute_envelope, speech_segments
from .data import WordTiming, WordsFile

Interval = Tuple[float, float]


def atempo_chain(speed: float) -> str:
    """ffmpeg's atempo only accepts 0.5-2.0 per stage, so bigger changes are chained."""
    if speed <= 0:
        raise ValueError("speed must be > 0")
    parts = []
    while speed > 2.0:
        parts.append("atempo=2.0")
        speed /= 2.0
    while speed < 0.5:
        parts.append("atempo=0.5")
        speed /= 0.5
    parts.append(f"atempo={speed:.4f}")
    return ",".join(parts)


@dataclass
class TightenPlan:
    keep: List[Interval]                    # source intervals that survive, in order
    cuts: List[Interval]
    old_duration: float
    speed: float = 1.0
    starts_new: List[float] = field(default_factory=list)   # new-timeline start of each kept interval (pre-speed)

    @property
    def new_duration(self) -> float:
        return (sum(b - a for a, b in self.keep)) / self.speed

    @property
    def removed(self) -> float:
        return sum(b - a for a, b in self.cuts)

    def map_time(self, t: float) -> float:
        """Source time -> output time. A time inside a cut maps to the cut point."""
        k = max(bisect.bisect_right([a for a, _ in self.keep], t) - 1, 0)
        a, b = self.keep[k]
        return (self.starts_new[k] + min(max(t - a, 0.0), b - a)) / self.speed


def _subtract(iv: Interval, blocked: List[Interval]) -> List[Interval]:
    out, cur = [], iv[0]
    for s, e in blocked:
        if e <= cur or s >= iv[1]:
            continue
        if s > cur:
            out.append((cur, min(s, iv[1])))
        cur = max(cur, e)
    if cur < iv[1]:
        out.append((cur, iv[1]))
    return out


def plan_tighten(wf: WordsFile, env: Optional[Envelope] = None, *, max_pause: float = 0.5, sentence_pause: float = 0.8,
                 paragraph_pause: float = 1.0, lead: float = 0.25, tail: float = 0.5, min_cut: float = 0.15,
                 speech_guard: float = 0.04, speed: float = 1.0) -> TightenPlan:
    words, dur = wf.words, wf.duration
    if not words:
        raise ValueError("no words to tighten")
    intended = {int(k): float(v) for k, v in (wf.meta.get("pauses") or {}).items()}
    speech = [(s - speech_guard, e + speech_guard) for s, e in speech_segments(env)] if env is not None else []
    raw: List[Interval] = []
    for i in range(len(words) - 1):
        a, b = words[i], words[i + 1]
        keep = max_pause
        if b.paragraph != a.paragraph:
            keep = paragraph_pause
        elif b.sentence != a.sentence:
            keep = sentence_pause
        keep = max(keep, intended.get(i, 0.0))
        gap = b.start - a.end
        if gap - keep >= min_cut:
            raw.append((a.end + keep / 2, b.start - keep / 2))
    if words[0].start - lead >= min_cut:
        raw.append((0.0, words[0].start - lead))
    if dur - (words[-1].end + tail) >= min_cut:
        raw.append((words[-1].end + tail, dur))
    cuts: List[Interval] = []
    for iv in raw:
        for s, e in (_subtract(iv, speech) if speech else [iv]):       # never cut into real speech
            if e - s >= min_cut:
                cuts.append((s, e))
    cuts.sort()
    keep_iv, pos = [], 0.0
    for s, e in cuts:
        if s > pos:
            keep_iv.append((pos, s))
        pos = e
    if pos < dur:
        keep_iv.append((pos, dur))
    starts, acc = [], 0.0
    for a, b in keep_iv:
        starts.append(acc)
        acc += b - a
    return TightenPlan(keep_iv, cuts, dur, speed, starts)


def remap_words(wf: WordsFile, plan: TightenPlan, audio_out: str = "") -> WordsFile:
    words = [WordTiming(w.index, w.text, plan.map_time(w.start), plan.map_time(w.end), w.speaker, w.paragraph,
                        w.sentence, w.line) for w in wf.words]
    meta = dict(wf.meta)
    meta["tighten"] = {"removed_s": round(plan.removed, 2), "cuts": len(plan.cuts), "speed": plan.speed,
                       "old_duration": round(plan.old_duration, 2), "new_duration": round(plan.new_duration, 2)}
    return WordsFile(words, plan.new_duration, audio_out or wf.audio, wf.aligner, wf.coverage, "", meta)


def build_ffmpeg(plan: TightenPlan, audio_in, audio_out, script_path, fade: float = 0.012) -> List[str]:
    """Write the filter script and return the ffmpeg command that applies the cuts."""
    n = len(plan.keep)
    lines = []
    for i, (a, b) in enumerate(plan.keep):
        d = b - a
        f = min(fade, d / 2)
        chain = f"[0:a]atrim=start={a:.5f}:end={b:.5f},asetpts=PTS-STARTPTS"
        if i > 0:
            chain += f",afade=t=in:st=0:d={f:.5f}"
        if i < n - 1:
            chain += f",afade=t=out:st={d - f:.5f}:d={f:.5f}"
        lines.append(f"{chain}[a{i}];")
    tail = "[cat]" if plan.speed != 1.0 else "[out]"
    lines.append("".join(f"[a{i}]" for i in range(n)) + f"concat=n={n}:v=0:a=1{tail}" + (";" if plan.speed != 1.0 else ""))
    if plan.speed != 1.0:
        lines.append(f"[cat]{atempo_chain(plan.speed)}[out]")
    Path(script_path).write_text("\n".join(lines), encoding="utf-8")
    ext = Path(audio_out).suffix.lower()
    codec = {".m4a": ["-c:a", "aac", "-b:a", "192k"], ".mp3": ["-c:a", "libmp3lame", "-b:a", "192k"],
             ".wav": ["-c:a", "pcm_s16le"], ".flac": ["-c:a", "flac"]}.get(ext, [])
    return ["ffmpeg", "-y", "-loglevel", "error", "-i", str(audio_in), "-filter_complex_script", str(script_path),
            "-map", "[out]", *codec, str(audio_out)]


def tighten(wf: WordsFile, audio_in, audio_out, *, env: Optional[Envelope] = None, cache_dir=".monovid_cache",
            fade: float = 0.012, dry_run: bool = False, log=print, **kw):
    """-> (new WordsFile, TightenPlan, command). Writes audio_out unless dry_run."""
    if env is None and Path(audio_in).exists():
        env = compute_envelope(audio_in, cache_dir)
    plan = plan_tighten(wf, env, **kw)
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "cuts.txt"
        cmd = build_ffmpeg(plan, audio_in, audio_out, script, fade)
        log(f"tighten: {len(plan.cuts)} cuts remove {plan.removed:.1f}s of {plan.old_duration:.1f}s "
            f"({plan.removed / max(plan.old_duration, 1e-9):.0%}) -> {plan.new_duration:.1f}s"
            + (f" at {plan.speed:g}x" if plan.speed != 1 else ""))
        if dry_run:
            log("# filter script:\n" + script.read_text()[:1500] + ("\n..." if len(script.read_text()) > 1500 else ""))
            log("# command: " + shlex.join(cmd))
        else:
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"ffmpeg failed while tightening audio:\n{r.stderr[-1500:]}")
    return remap_words(wf, plan, "" if dry_run else str(Path(audio_out).resolve())), plan, cmd
