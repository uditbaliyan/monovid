"""Stage 3: forced alignment -> (start, end) seconds for every script word.

Aligners return a list the same length as `words`; entries may be None
(unaligned) and are interpolated later by timeline.fill_missing.
"""
from __future__ import annotations

import bisect
import difflib
import re
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import requests

Times = List[Optional[Tuple[float, float]]]


def audio_duration(path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


class GentleAligner:
    """Talks to a running Gentle server:  docker run -p 8765:8765 lowerquality/gentle"""

    def __init__(self, url: str = "http://localhost:8765", timeout: int = 3600):
        self.url, self.timeout = url.rstrip("/"), timeout

    def align(self, words: List[str], audio_path, duration: float) -> Times:
        text = " ".join(words)
        offsets, pos = [], 0
        for w in words:
            offsets.append(pos)
            pos += len(w) + 1
        with open(audio_path, "rb") as f:
            r = requests.post(
                f"{self.url}/transcriptions", params={"async": "false"},
                files={"audio": f, "transcript": (None, text)}, timeout=self.timeout,
            )
        r.raise_for_status()
        out: Times = [None] * len(words)
        for gw in r.json().get("words", []):
            if gw.get("case") != "success":
                continue
            idx = bisect.bisect_right(offsets, gw["startOffset"]) - 1
            if 0 <= idx < len(words) and out[idx] is None:
                out[idx] = (gw["start"], gw["end"])
        return out


def _norm(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


def match_words(ref_words: List[str], hyp: List[str], hyp_t: List[Tuple[float, float]]) -> Times:
    """Map aligner output words onto script words via sequence matching."""
    ref = [_norm(w) for w in ref_words]
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    out: Times = [None] * len(ref_words)
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            out[a + k] = hyp_t[b + k]
    return out


class WhisperAligner:
    """Transcribe with faster-whisper (word timestamps), then match to the script."""

    def __init__(self, model_size: str = "base", device: str = "auto"):
        self.model_size, self.device = model_size, device

    def align(self, words: List[str], audio_path, duration: float) -> Times:
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise RuntimeError("pip install 'monovid[whisper]' to use the whisper aligner") from e
        model = WhisperModel(self.model_size, device=self.device, compute_type="auto")
        segments, _ = model.transcribe(str(audio_path), word_timestamps=True)
        hyp, hyp_t = [], []
        for seg in segments:
            for w in seg.words or []:
                n = _norm(w.word)
                if n:
                    hyp.append(n)
                    hyp_t.append((w.start, w.end))
        return match_words(words, hyp, hyp_t)


def read_textgrid_words(text: str, tier: str = "words"):
    """Minimal long-format TextGrid reader -> [(xmin, xmax, label)] for one tier."""
    for chunk in re.split(r"\n\s*item \[\d+\]:", text):
        m = re.search(r'name = "([^"]*)"', chunk)
        if m and m.group(1).lower() == tier:
            return [(float(a), float(b), t.replace('""', '"')) for a, b, t in re.findall(
                r'xmin = ([\d.eE+-]+)\s+xmax = ([\d.eE+-]+)\s+text = "((?:[^"]|"")*)"', chunk)]
    raise ValueError(f"tier {tier!r} not found in TextGrid")


class MFAAligner:
    """Montreal Forced Aligner.  One-time setup:

        conda create -n aligner -c conda-forge montreal-forced-aligner
        conda activate aligner
        mfa model download acoustic english_us_arpa
        mfa model download dictionary english_us_arpa

    `cmd` can be e.g. "mfa" or "conda run -n aligner mfa".
    """

    def __init__(self, cmd: str = "mfa", dictionary: str = "english_us_arpa",
                 acoustic_model: str = "english_us_arpa", extra_args: str = ""):
        self.cmd, self.dictionary, self.acoustic_model = cmd, dictionary, acoustic_model
        self.extra_args = shlex.split(extra_args)

    def align(self, words: List[str], audio_path, duration: float) -> Times:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            corpus, out_dir = tmp / "corpus", tmp / "out"
            corpus.mkdir()
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(audio_path),
                            "-ac", "1", "-ar", "16000", str(corpus / "narration.wav")], check=True)
            (corpus / "narration.lab").write_text(" ".join(words), encoding="utf-8")
            cmd = [*shlex.split(self.cmd), "align", "--clean", "--single_speaker", *self.extra_args,
                   str(corpus), self.dictionary, self.acoustic_model, str(out_dir)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"MFA failed:\n{r.stderr[-2000:] or r.stdout[-2000:]}")
            tg = next(out_dir.rglob("*.TextGrid"), None)
            if tg is None:
                raise RuntimeError("MFA produced no TextGrid (all words out-of-vocabulary?)")
            hyp, hyp_t = [], []
            for a, b, label in read_textgrid_words(tg.read_text(encoding="utf-8")):
                n = _norm(label)
                if n:
                    hyp.append(n)
                    hyp_t.append((a, b))
        return match_words(words, hyp, hyp_t)


class EvenAligner:
    """No ML: spread words over the audio proportionally to length. Rough, but offline."""

    def align(self, words: List[str], audio_path, duration: float) -> Times:
        weights = [len(w) + 1 for w in words]
        total, t, out = sum(weights), 0.0, []
        for w in weights:
            d = duration * w / total
            out.append((t, t + d))
            t += d
        return out


def make_aligner(name: str, gentle_url: str = "http://localhost:8765", whisper_model: str = "base",
                 mfa_cmd: str = "mfa", mfa_dictionary: str = "english_us_arpa",
                 mfa_acoustic: str = "english_us_arpa", mfa_args: str = ""):
    if name == "mfa":
        return MFAAligner(mfa_cmd, mfa_dictionary, mfa_acoustic, mfa_args)
    if name == "gentle":
        return GentleAligner(gentle_url)
    if name == "whisper":
        return WhisperAligner(whisper_model)
    if name == "even":
        return EvenAligner()
    raise ValueError(f"unknown aligner {name!r}")
