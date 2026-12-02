"""Audio analysis: loudness envelope + log-spaced spectrum bands in ONE streaming pass (low memory:
a 45-minute file never has to fit in RAM). Results are cached as .npz next to the cache dir."""
from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

SR = 16000
HOP = 320            # 20 ms
WIN = 1024
NBANDS = 32


@dataclass
class Envelope:
    hop: float                # seconds per frame
    db: np.ndarray            # loudness per frame (dBFS-ish)
    bands: np.ndarray         # (frames, NBANDS) normalised 0..1, already attack/release smoothed
    duration: float

    def level(self, t: float) -> float:
        """Loudness 0..1 at time t (relative to this file's own dynamic range)."""
        lo, hi = np.percentile(self.db, 10), np.percentile(self.db, 98)
        k = min(max(int(t / self.hop), 0), len(self.db) - 1)
        return float(min(max((self.db[k] - lo) / max(hi - lo, 1e-6), 0.0), 1.0))

    def band_row(self, t: float) -> np.ndarray:
        x = t / self.hop
        k0 = min(max(int(x), 0), len(self.bands) - 1)
        k1 = min(k0 + 1, len(self.bands) - 1)
        f = min(max(x - k0, 0.0), 1.0)
        return self.bands[k0] * (1 - f) + self.bands[k1] * f


def _decode(path):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE)


def _band_edges():
    edges = np.geomspace(80, 7500, NBANDS + 1)
    return np.clip((edges / (SR / 2) * (WIN // 2)).astype(int), 1, WIN // 2)


def compute_envelope(path, cache_dir: Optional[Path] = None) -> Envelope:
    path = Path(path)
    cache = None
    if cache_dir:
        st = path.stat()
        h = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|v2".encode()).hexdigest()[:16]
        cache = Path(cache_dir) / f"env-{h}.npz"
        if cache.exists():
            z = np.load(cache)
            return Envelope(float(z["hop"]), z["db"], z["bands"], float(z["duration"]))
    win = np.hanning(WIN).astype(np.float32)
    edges = _band_edges()
    proc = _decode(path)
    dbs, bands, carry = [], [], np.zeros(0, dtype=np.float32)
    block = HOP * 4000
    while True:
        raw = proc.stdout.read(block * 2)
        if not raw:
            break
        x = np.concatenate([carry, np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0])
        n = (len(x) - WIN) // HOP + 1
        if n <= 0:
            carry = x
            continue
        idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
        fr = x[idx]
        dbs.append(20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-6))
        mag = np.abs(np.fft.rfft(fr * win, axis=1))
        bands.append(np.stack([mag[:, a:max(b, a + 1)].mean(1) for a, b in zip(edges[:-1], edges[1:])], 1))
        carry = x[n * HOP:]
    proc.wait()
    if not dbs:
        raise RuntimeError(f"could not decode audio: {path}")
    db, B = np.concatenate(dbs), np.concatenate(bands)
    B = 20 * np.log10(B + 1e-6)
    lo, hi = np.percentile(B, 5, axis=0), np.percentile(B, 99.5, axis=0)
    B = np.clip((B - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    out = np.empty_like(B)                      # attack/release smoothing: fast up, slower down
    state = np.zeros(B.shape[1], dtype=np.float32)
    for i in range(len(B)):
        state = np.where(B[i] > state, state + 0.7 * (B[i] - state), state + 0.18 * (B[i] - state))
        out[i] = state
    env = Envelope(HOP / SR, db.astype(np.float32), out.astype(np.float16), len(db) * HOP / SR + WIN / SR)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, hop=env.hop, db=env.db, bands=env.bands, duration=env.duration)
    return env


def speech_segments(env: Envelope, min_gap: float = 0.12, min_len: float = 0.06) -> List[Tuple[float, float]]:
    """Voice-activity segments from the loudness envelope (adaptive threshold, gap closing)."""
    db = env.db
    lo, hi = np.percentile(db, 10), np.percentile(db, 95)
    active = db > lo + 0.30 * (hi - lo)
    segs, start = [], None
    for k, a in enumerate(active):
        if a and start is None:
            start = k
        elif not a and start is not None:
            segs.append([start, k])
            start = None
    if start is not None:
        segs.append([start, len(active)])
    merged: List[List[int]] = []
    g, m = int(min_gap / env.hop), int(min_len / env.hop)
    for s, e in segs:
        if merged and s - merged[-1][1] <= g:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s * env.hop, e * env.hop) for s, e in merged if e - s >= m]
