"""One call from (annotated transcript, audio) to finished video."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional, Union

from .align import audio_duration, make_aligner
from .images import ImageFetcher, make_provider
from .parser import parse_script
from .render import RenderConfig, render_video
from .timeline import build_timeline


def build_video(script: Union[str, Path], audio: Union[str, Path], output: Union[str, Path] = "out.mp4",
                *, provider: Optional[str] = "openverse", license_mode: str = "pd", aligner: str = "mfa",
                mfa_cmd: str = "mfa", mfa_dictionary: str = "english_us_arpa",
                mfa_acoustic: str = "english_us_arpa", mfa_args: str = "",
                gentle_url: str = "http://localhost:8765", whisper_model: str = "base",
                cache_dir: Union[str, Path] = ".monovid_cache", keep_cache: bool = False,
                top_n: int = 5, seed: Optional[int] = None,
                render: Optional[RenderConfig] = None, verbose: bool = True) -> Path:
    log = (lambda *a: print("[monovid]", *a)) if verbose else (lambda *a: None)
    script_path = Path(script)
    text = script_path.read_text(encoding="utf-8") if script_path.exists() else str(script)

    parsed = parse_script(text)
    if not parsed.words:
        raise ValueError("script is empty")
    log(f"parsed {len(parsed.words)} words, {len(parsed.spans)} topics")

    duration = audio_duration(audio)
    log(f"aligning ({aligner}) ...")
    al = make_aligner(aligner, gentle_url, whisper_model, mfa_cmd, mfa_dictionary, mfa_acoustic, mfa_args)
    word_times = al.align(parsed.words, audio, duration)
    log(f"aligned {sum(t is not None for t in word_times)}/{len(word_times)} words")

    fetcher = ImageFetcher(make_provider(provider, license_mode), Path(cache_dir), top_n=top_n, seed=seed)
    log("collecting images ...")
    segs = build_timeline(parsed, word_times, duration, fetcher.fetch)

    out = Path(output)
    if fetcher.credits:
        credits = out.with_name(out.stem + "_credits.txt")
        credits.write_text("\n".join(f"{q}: {c}" for q, c in fetcher.credits.items()) + "\n", encoding="utf-8")
        log(f"image credits -> {credits} (paste into the video description if licences require it)")

    log(f"rendering {len(segs)} segments, {duration:.1f}s ...")
    render_video(segs, audio, out, duration, render,
                 progress=(lambda k, n: print(f"\r[monovid] frame {k}/{n}", end="", flush=True)) if verbose else None)
    if verbose:
        print()
    if not keep_cache:
        shutil.rmtree(cache_dir, ignore_errors=True)
    log(f"done -> {out}")
    return out
