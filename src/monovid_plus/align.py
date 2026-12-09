"""Alignment layer on top of monovid.align.

* `vad` aligner  - offline, no ML. Finds speech segments from the loudness envelope, snaps sentence
                   ends to real pauses, spreads words over speech time only. Much better than `even`.
* chunking       - long audio is cut at silences near paragraph boundaries; each chunk is aligned and
                   cached separately (fixes "long audio fails in MFA", F6).
* coverage gate  - refuses to continue if too few words were really aligned (default 90%).
* words.json     - saved once, reused on every later run (F1/F9).
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from monovid.align import Times, audio_duration, make_aligner as _make_v1
from monovid.timeline import fill_missing

from .analysis import Envelope, compute_envelope, speech_segments
from .data import WordsFile, WordTiming
from .parser2 import Parsed
from .text.script import graphemes, strip_nonword


class AlignmentError(RuntimeError):
    pass


def _weight(w: str) -> float:
    letters = strip_nonword(w, "")
    if not letters:
        return 0.3
    vowels = len(re.findall(r"[aeiouyAEIOUY]+", letters))
    return max(1.0, vowels) + 0.15 * len(letters) if letters.isascii() else 0.6 * len(graphemes(letters))


class VadAligner:
    """Offline aligner driven by the audio's own speech/pause structure."""
    name = "vad"

    def __init__(self, env: Optional[Envelope] = None, sentences: Optional[Sequence[int]] = None,
                 min_pause: float = 0.25):
        self.env, self.sentences, self.min_pause = env, sentences, min_pause

    def align(self, words: List[str], audio_path, duration: float) -> Times:
        env = self.env or compute_envelope(audio_path)
        segs = speech_segments(env)
        if not segs:
            return [None] * len(words)
        cum = np.concatenate([[0.0], np.cumsum([e - s for s, e in segs])])
        total = float(cum[-1])

        def t_at(sp: float) -> float:
            sp = min(max(sp, 0.0), total)
            k = min(int(np.searchsorted(cum, sp, side="right")) - 1, len(segs) - 1)
            return segs[k][0] + (sp - cum[k])

        def t_end(sp: float) -> float:
            """Like t_at, but a position on a segment boundary maps to that segment's END (not the next start),
            so the last word of a sentence stops where speech stops instead of spanning the pause."""
            sp = min(max(sp, 0.0), total)
            k = max(int(np.searchsorted(cum, sp, side="left")) - 1, 0)
            return segs[k][0] + (sp - cum[k])

        def s_at(t: float) -> float:
            k = max(int(np.searchsorted([s for s, _ in segs], t, side="right")) - 1, 0)
            return float(cum[k] + min(max(t - segs[k][0], 0.0), segs[k][1] - segs[k][0]))

        gaps = [s_at(segs[k][1]) for k in range(len(segs) - 1) if segs[k + 1][0] - segs[k][1] >= self.min_pause]
        wts = [_weight(w) for w in words]
        sents = list(self.sentences) if self.sentences else [0] * len(words)
        # sentence index ranges
        ranges, a = [], 0
        for i in range(1, len(words) + 1):
            if i == len(words) or sents[i] != sents[a]:
                ranges.append((a, i))
                a = i
        sw = [sum(wts[a:b]) for a, b in ranges]
        total_w = sum(sw)
        anchors = [0.0]              # speech-time position of each sentence start
        cw_done, anchor_w, used = 0.0, 0.0, 0
        for k in range(len(ranges) - 1):
            cw_done += sw[k]
            rem_w = max(total_w - anchor_w, 1e-9)
            expect = anchors[-1] + (total - anchors[-1]) * ((cw_done - anchor_w) / rem_w)
            win = max(1.5, 0.25 * (expect - anchors[-1]))
            best = None
            for gi in range(used, len(gaps)):
                g = gaps[gi]
                if g <= anchors[-1] + 1e-6:
                    used = gi + 1
                    continue
                if g > expect + win:
                    break
                if abs(g - expect) <= win and (best is None or abs(g - expect) < abs(gaps[best] - expect)):
                    best = gi
            if best is not None:
                anchors.append(gaps[best])
                used, anchor_w = best + 1, cw_done
            else:
                anchors.append(expect)
        anchors.append(total)
        out: Times = [None] * len(words)
        for k, (a, b) in enumerate(ranges):
            s0, s1 = anchors[k], anchors[k + 1]
            tw = sum(wts[a:b]) or 1.0
            acc = 0.0
            for i in range(a, b):
                p0, p1 = s0 + (s1 - s0) * acc / tw, s0 + (s1 - s0) * (acc + wts[i]) / tw
                acc += wts[i]
                out[i] = (t_at(p0), max(t_end(p1), t_at(p0)))
        return out


def make_aligner(name: str, env: Optional[Envelope] = None, sentences=None, **kw):
    if name == "vad":
        return VadAligner(env, sentences)
    if name == "textgrid":
        from .textgrid import TextGridAligner
        return TextGridAligner(kw["textgrid_path"], kw.get("textgrid_tier"), kw.get("time_offset", 0.0))
    return _make_v1(name, **kw)


# ---------------------------------------------------------------- chunking
def plan_chunks(parsed: Parsed, env: Envelope, chunk_seconds: float, total: float) -> List[Tuple[int, int, float, float]]:
    """-> [(word_lo, word_hi, t0, t1)] cutting at paragraph ends, at the quietest moment near the estimate."""
    n = len(parsed.words)
    est = VadAligner(env, parsed.sentence).align(parsed.words, None, total)
    est = fill_missing(est, total)
    bounds = [0]
    for i in range(1, n):
        if parsed.paragraph[i] != parsed.paragraph[i - 1]:
            bounds.append(i)
    bounds.append(n)
    chunks, lo, t_lo = [], 0, 0.0
    for b in bounds[1:]:
        t_b = est[b][0] if b < n else total
        if (t_b - t_lo >= chunk_seconds and b < n) or b == n:
            if b < n:
                k0, k1 = int(max(t_b - 3, 0) / env.hop), int(min(t_b + 3, total) / env.hop)
                cut = (k0 + int(np.argmin(env.db[k0:max(k1, k0 + 1)]))) * env.hop if k1 > k0 else t_b
            else:
                cut = total
            chunks.append((lo, b, t_lo, cut))
            lo, t_lo = b, cut
    return chunks or [(0, n, 0.0, total)]


def _cut(audio, t0, t1, dst):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}",
                    "-i", str(audio), "-ac", "1", "-ar", "16000", str(dst)], check=True)


ALIGN_VERSION = 2          # bump when an aligner's output changes, so stale words.json files are not reused


def _key(parsed: Parsed, audio: Path, aligner: str, extra: str) -> str:
    st = Path(audio).stat()
    blob = "\n".join(parsed.words) + f"|{aligner}|{st.st_size}|{st.st_mtime_ns}|{extra}|v{ALIGN_VERSION}"
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def align_script(parsed: Parsed, audio, *, aligner: str = "vad", out_json=None, cache_dir=".monovid_cache",
                 chunk_seconds: float = 150.0, min_coverage: float = 0.90, force: bool = False,
                 log: Callable = print, **aligner_kwargs) -> WordsFile:
    audio, cache_dir = Path(audio), Path(cache_dir)
    duration = audio_duration(audio)
    extra = f"{chunk_seconds}"
    if aligner == "textgrid":
        st = Path(aligner_kwargs["textgrid_path"]).stat()
        extra += f"|{st.st_size}|{st.st_mtime_ns}|{aligner_kwargs.get('textgrid_tier')}|{aligner_kwargs.get('time_offset', 0.0)}"
    key = _key(parsed, audio, aligner, extra)
    if out_json and Path(out_json).exists() and not force:
        wf = WordsFile.load(out_json)
        if wf.key == key:
            log(f"words.json is up to date ({len(wf.words)} words) - skipping alignment")
            return wf
    env = compute_envelope(audio, cache_dir)
    n = len(parsed.words)
    times: Times = [None] * n
    al_diffs: List[str] = []
    if aligner in ("vad", "even"):
        al = make_aligner(aligner, env, parsed.sentence)
        times = al.align(parsed.words, audio, duration)
    elif aligner == "textgrid":                       # already aligned by someone else: no chunking, just import
        al = make_aligner(aligner, **aligner_kwargs)
        al.log = log
        times = al.align(parsed.words, audio, duration)
        al_diffs = al.diffs
    else:
        chunks = plan_chunks(parsed, env, chunk_seconds, duration)
        log(f"aligning in {len(chunks)} chunk(s) with {aligner}")
        al = make_aligner(aligner, **aligner_kwargs)
        for ci, (a, b, t0, t1) in enumerate(chunks):
            ck = cache_dir / "chunks" / f"{key}-{ci}-{a}-{b}.json"
            if ck.exists() and not force:
                res = json.loads(ck.read_text())
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    wav = Path(tmp) / "c.wav"
                    _cut(audio, t0, t1, wav)
                    got = al.align(parsed.words[a:b], wav, t1 - t0)
                res = [None if g is None else [g[0] + t0, g[1] + t0] for g in got]
                ck.parent.mkdir(parents=True, exist_ok=True)
                ck.write_text(json.dumps(res))
            for k, g in enumerate(res):
                times[a + k] = None if g is None else (g[0], g[1])
    got_n = sum(t is not None for t in times)
    coverage = got_n / max(n, 1)
    log(f"aligned {got_n}/{n} words ({coverage:.1%})")
    if coverage < min_coverage:
        miss = [parsed.words[i] for i in range(n) if times[i] is None][:15]
        raise AlignmentError(
            f"only {coverage:.1%} of words aligned (< {min_coverage:.0%}). Unaligned examples: {miss}. "
            "Check that script and audio match, add names to a pronunciation dictionary, "
            "or lower --min-coverage." + (("\nDifferences between script and alignment: " + "; ".join(al_diffs)) if al_diffs else ""))
    ft = _monotonic(fill_missing(times, duration), duration)
    words = [WordTiming(i, parsed.words[i], ft[i][0], ft[i][1], parsed.speaker[i], parsed.paragraph[i],
                        parsed.sentence[i], parsed.line[i]) for i in range(n)]
    wf = WordsFile(words, duration, str(audio.resolve()), aligner, coverage, key, parsed.meta())
    if out_json:
        wf.save(out_json)
    return wf


def _monotonic(ft, duration):
    out, prev = [], 0.0
    for s, e in ft:
        s = min(max(s, prev), duration)
        e = min(max(e, s), duration)
        out.append((float(s), float(e)))
        prev = s
    return out
