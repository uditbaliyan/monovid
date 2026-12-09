"""Synthetic 'speech': a tone burst per word (length ~ syllables), pauses at punctuation. Gives exact
ground-truth word times so alignment and highlight sync can be measured."""
import wave
import numpy as np

SR = 16000


def make_speech(words, path, seed=0, lead=0.4, sentence_gap=0.55, para_gap=None, paragraphs=None):
    rng = np.random.default_rng(seed)
    t, truth, chunks = lead, [], [np.zeros(int(lead * SR), dtype=np.float32)]
    for w in words:
        letters = "".join(c for c in w if c.isalnum())
        dur = 0.09 + 0.045 * len(letters)
        n = int(dur * SR)
        x = np.arange(n) / SR
        f0 = rng.uniform(110, 220)
        sig = sum(np.sin(2 * np.pi * f0 * k * x) / k for k in (1, 2, 3, 4)) * (0.5 + 0.5 * np.sin(np.pi * x / dur) ** 0.5)
        sig += 0.05 * rng.standard_normal(n)
        chunks.append((0.35 * sig / np.abs(sig).max()).astype(np.float32))
        truth.append((t, t + dur))
        t += dur
        gap = sentence_gap if w[-1] in ".?!\u0964\u0965" else 0.22 if w[-1] in ",;:" else 0.04
        chunks.append((0.002 * rng.standard_normal(int(gap * SR))).astype(np.float32))
        t += gap
    chunks.append(np.zeros(int(0.5 * SR), dtype=np.float32))
    pcm = (np.concatenate(chunks) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(pcm.tobytes())
    return truth, len(pcm) / SR
