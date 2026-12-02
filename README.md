> **monovid+ (`mvp`)**: styles, text modes, reports, thumbnails - see [MONOVID_PLUS.md](MONOVID_PLUS.md).

# monovid

Annotated transcript + narration audio -> slideshow video, in one command.
Implements the pipeline from the video "Automatically making YouTube videos with Google Images".

```
transcript ─┬─ parser ─┬─ topics ──────────► image fetcher (top-5, random pick) ─┐
            │          └─ clean script ─► forced aligner ► word timestamps ──────┤
audio ──────┴──────────────────────────────────────────────────────────────────  ▼
                                   timeline ► Pillow frames (cosine easing) ► ffmpeg ► video.mp4
```

## Install
Needs Python 3.9+ and `ffmpeg`/`ffprobe` on PATH.
```
pip install -e .            # core
pip install -e ".[whisper]" # optional: Whisper aligner (no Docker needed)
```

## Annotation syntax
| Mark | Meaning |
|---|---|
| ` / ` | line break (spaces around the slash) |
| `//` or blank line | paragraph end – visuals change direction + background shifts |
| `[topic]` | topic of that line; the words are still spoken |
| no brackets | the whole line is the topic |
| `[the Great Wall of China]` | multi-word cluster = one image |

See `examples/sample_script.txt`. Check parsing with `monovid parse script.txt`.

## Run
```
# one-time: Montreal Forced Aligner
conda create -n aligner -c conda-forge montreal-forced-aligner
conda activate aligner
mfa model download acoustic english_us_arpa
mfa model download dictionary english_us_arpa

# copyright-free images, no key needed (CC0 / public domain only)
monovid build script.txt voice.wav -o video.mp4

# allow CC BY / BY-SA too -> video_credits.txt lists the credit lines to paste in your description
monovid build script.txt voice.wav --license attribution

# MFA lives in its own conda env?
monovid build script.txt voice.wav --mfa-cmd "conda run -n aligner mfa"

# other options: --provider wikimedia|pexels|google|none, --aligner gentle|whisper|even
```
Python API: `from monovid import build_video; build_video("script.txt", "voice.wav", "out.mp4")`

## Notes
- Audio should already be edited (jump-cut) – it is used as-is.
- Image results are cached in `.monovid_cache` during a run and deleted afterwards (`--keep-cache` to keep and reuse; delete a file to re-roll that image).
- Add a provider: implement `search(query, n) -> list[url]` in `images.py`.
- `openverse`/`wikimedia` filter by licence; `google` does not (usually copyrighted). Licence metadata is crowd-supplied, so spot-check anything important.
- Abstract whole-line topics ("this is a test") give poor image results; bracket concrete nouns: `[dogs]`.
- Long audio can make MFA fail to align; try `--mfa-args "--beam 100 --retry_beam 400"`.
- Tests: `pytest`.
