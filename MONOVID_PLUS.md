# monovid+ (`mvp`)

Narration audio + script -> MP4 whose on-screen text is synced to the speech, in swappable **style packs**.
No generative AI anywhere: timing data, rules and templates only. Lives next to the original `monovid`
package (which still works unchanged); everything new is in `src/monovid_plus/`.

```
pip install -e .            # needs ffmpeg on PATH; Pillow with libraqm for Hindi/Arabic shaping
mvp styles                  # podcast_green fluency_yellow hindi_english_card story horror crime ...
mvp build script.txt voice.wav --style fluency_yellow -o video.mp4
```
(The command is `mvp`, not `mv`, because `mv` is the Unix move command.)

## Commands

| command | what it does |
|---|---|
| `mvp parse script.txt` | show words, speakers, vocab, cards, pauses found in the script |
| `mvp align script.txt voice.wav` | writes `words.json` (cached; re-runs skip alignment). `--aligner vad\|mfa\|whisper\|gentle\|even` |
| `mvp plan words.json --style X` | writes an **editable** `scene_plan.json` (scenes, cards, sentences, warnings) |
| `mvp preview scene_plan.json --at 12.5` | ONE frame as PNG, ~0.1-0.5 s: tune styles without rendering |
| `mvp render scene_plan.json -o video.mp4` | `--start/--end` for a clip, `--workers N` for parallel frames |
| `mvp report scene_plan.json -o report.html` | pre-publish engagement report (`.md` or `.html` timeline) |
| `mvp thumb --style story --title ... --portrait me.png` | rule-based 1280x720 thumbnail |
| `mvp retention scene_plan.json retention.csv` | map a YouTube retention export onto scenes |
| `mvp sentences script.txt` | `translations.json` skeleton for bilingual / dual-language styles |
| `mvp build script.txt voice.wav --style X -o out.mp4` | align + plan + report + render in one go (`--preview-only` to just check) |

## Script syntax v2 (v1 scripts work unchanged)

`/` line break, `//` or blank line = paragraph, `[topic]` (ignored) - plus:

| mark | meaning |
|---|---|
| `{word=meaning}` | vocabulary card for that word (shown 0.2 s after it is spoken, for 2.5 s) |
| `@A:` / `@B:` | speaker from this line on (chat, host-frame glow, speaker scenes) |
| `(pause 1.2)` | intended pause; the planner warns if the audio does not have it |
| `#card Title text` | forced full-screen title card (not spoken) |
| `@style horror` | own line: switch style pack from here on |

## Style packs (YAML, `extends:` supported)

Built in: `podcast_green` (ref. 1), `fluency_yellow` (ref. 2), `hindi_english_card` (ref. 3),
`story`, `horror`, `crime`, `dialogue_chat`, `shorts_pop` (9:16), `karaoke_kids`.
Use your own: `--style my_pack.yaml`. Keys: `size, fps, background, waveform, frames, overlays, text, features, fx, rules`
(see the built-ins; they are short). Fonts are a **stack**: Latin uses the first font that has the glyphs,
Devanagari/Arabic fall back automatically. Put brand fonts in `./fonts` or `$MONOVID_FONT_DIR`.

Text modes: `phrase, card, active_word, word_pop, karaoke, typewriter, terminal, fade_flicker, teleprompter,
bilingual_card, chat`.  Highlight types for `active_word`: `color`, `pill`, `underline`.
Waveforms (from real spectrum data): `dots_bars`, `equalizer_bars` (optionally mirrored), `line`.
Overlays: `image, badge, button, text, watermark`.  FX: `vignette, grain, tint, grade, flicker, blur, fade`.
Text region (`text.region: {x,y,w,h,align,valign}`) puts text in e.g. the left 60% of the frame.

## What changed versus monovid 0.1 (findings F1-F10)

* F1/F9 words.json saved and reused (hash of words+audio+aligner) - re-runs skip alignment.
* F2 real layout engine: measured with font metrics, balanced wrapping, safe regions, no clipping;
  highlight pills are computed from the same metrics (test `test_highlight_box_contains_glyphs`).
* F3 look lives in style packs, not code.  F4 waveform from a one-pass spectrum analysis.
* F5 font stack with per-word script fallback.  F6 chunked alignment at silences, per-chunk cache,
  90% coverage gate that stops with the unaligned words listed.  F8 annotation v2.
* New offline `vad` aligner (no MFA install) - see accuracy below.

## Measured (this sandbox: 1 CPU core, 1080p unless noted)

* Tests: 9 original + 40 new = **49 passing** (`python -m pytest`). Includes: parser, wrapping, font fallback,
  chunked alignment, coverage gate, planner rules, report on a deliberately bad video, every style drawing,
  **serial vs parallel frames byte-identical for every style**, and a **video sync test**: a real mp4 is rendered
  and decoded; every word start shows a pixel change within one frame (<=1 miss tolerated).
* `vad` aligner on synthetic speech with known truth: mean error 0.10 s (short clip), 0.19 s mean / 0.37 s p95
  (10,751 words, random word lengths). Typical error scales with sentence length. `even` was 0.52 s.
  Good for phrase/page captions; for tight word-level highlights use `--aligner mfa` or `whisper`.
* 10,751 words / 84 min audio: align 7 s, plan <1 s, report 0.3 s.
* Render speed, single core (python and ffmpeg compete; multi-core machines do better, use `--workers`):
  podcast_green 36 fps, fluency_yellow 30, story 23, karaoke 28, shorts 25  ->  a 45-min 30-fps video is roughly 40-60 min.
  **horror / crime ~7 fps (about 3 h per 45 min)** because per-frame film grain makes every frame unique and
  expensive to encode. Mitigations: `--workers`, lower `fps: 24`, smaller `grain.amount`, or drop grain.
  (FFmpeg's own `noise`/`colorbalance` filters were slower still, so grain/vignette/tint run in Pillow.)

## NOT verified / NOT built (be aware)

* **Real speech.** Everything was tested with synthetic tone-burst "speech". MFA, Whisper and Gentle aligners are wired
  in (via the original monovid code, chunked + cached) but were **not run** here (not installed offline).
* Real image downloads (original `monovid` slideshow path) not exercised.
* Not built: looping background *video*, Ken Burns is crop-based for images only, fog overlay, `book_page` mode,
  scanlines, YouTube Analytics API fetching (import of an exported CSV/JSON is built), automatic speaker diarization,
  GUI. Placeholder host portraits/logo badge are generated - supply your own via `frames[].file` / `overlays`.
* Hindi/Arabic need Pillow with libraqm (present here). Check your own machine: `python -c "from PIL import features; print(features.check('raqm'))"`.
* Licences: no LICENSE came with monovid - confirm terms with the author before sharing. Check font and image licences;
  real people's portraits need rights.

## Editing a plan by hand

`scene_plan.json` is plain JSON: change a scene `start/end`, `bg` index, delete a card, fix a translation, then
`mvp render` again - no re-alignment needed.
