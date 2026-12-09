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
| `mvp align script.txt voice.wav` | writes `words.json` (cached; re-runs skip alignment). `--aligner vad\|mfa\|whisper\|gentle\|even`, or `--textgrid file.TextGrid` to import an MFA result made elsewhere (`--textgrid-tier`, `--time-offset`; `pip install praatio`) |
| `mvp plan words.json --style X` | writes an **editable** `scene_plan.json` (scenes, cards, sentences, warnings) |
| `mvp preview scene_plan.json --at 12.5` | ONE frame as PNG, ~0.1-0.5 s: tune styles without rendering |
| `mvp render scene_plan.json -o video.mp4` | `--start/--end` for a clip, `--workers N` for parallel frames, `--dry-run` prints the ffmpeg command |
| `mvp report scene_plan.json -o report.html` | pre-publish engagement report (`.md` or `.html` timeline) |
| `mvp thumb --style story --title ... --portrait me.png` | rule-based 1280x720 thumbnail |
| `mvp retention scene_plan.json retention.csv` | map a YouTube retention export onto scenes |
| `mvp tighten words.json voice.wav` | cut dead air (see below); writes new audio + remapped `words.json`. `--dry-run` shows cuts and the ffmpeg command |
| `mvp verify video.mp4 --plan scene_plan.json` | check codec, size, fps, duration, colour tags, faststart and do a full decode (also runs after every render) |
| `mvp doctor` | check ffmpeg, encoders, fonts, libraqm, optional aligners, writable output dir |
| `mvp sentences script.txt` | `translations.json` skeleton for bilingual / dual-language styles |
| `mvp build script.txt voice.wav --style X -o out.mp4` | align + (optional `--tighten`) + plan + report + render + verify in one go (`--preview-only` to just check) |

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


## Ideas borrowed from other tools (MIT-licensed repos, re-implemented, not copied)

* **storyframe** (uditbaliyan): scored caption grouping (`text.grouping: phrase|sentence|short_form|word`, `max_chars`,
  `max_duration`, `max_lines`; no page ends on "the/of/to", prefers commas, avoids orphans); optimal (dynamic-programming)
  line balancing; largest font that fits; text sizes scale with the *shorter* side so 9:16 matches 16:9; tight highlight pills
  from real glyph ink; page animations `text.entrance: fade|slide_up|pop|none` + `linger`/`exit_duration`/`reduced_motion`;
  `background.breathe`; TextGrid import with tier selection, strict validation and a script-vs-audio diff;
  `verify` and `doctor`; BT.709-tagged encode, keyframe every 2 s, `+faststart`, frames sampled at their midpoint.
* **jumpcutter** (carykh): silence tightening - but driven by word gaps and double-checked against the audio, with fades at every
  join (its code dumps every frame to disk and normalises against one global peak, so none of it was reused).
* **vidtool** (uditbaliyan): `--dry-run` command print, chained `atempo` for `--speed`, logo `opacity`.
* Not adopted: flip/zoom/"make it look different" tricks (not needed for our own generated content).
* toon_toon_mosi (Hindi alignment via Epitran, mood tags, music) is deliberately postponed.

## Tighten dead air

`mvp tighten words.json voice.wav --audio-out voice_tight.flac` keeps a natural pause (default 0.5 s inside a sentence,
0.8 s between sentences, 1.0 s between paragraphs, never less than an explicit `(pause N)`), trims leading/trailing silence
(0.25 s / 0.5 s), fades every join (12 ms) and remaps all timings. Every cut is re-checked against the audio so a sloppy
alignment cannot clip speech. `--speed 1.05` adds a pitch-preserving tempo change. `mvp build ... --tighten` does it in the pipeline.
On the 48 s test narration with 2.2 s pauses it removed 15.7 s (33%).

## What changed versus monovid 0.1 (findings F1-F10)

* F1/F9 words.json saved and reused (hash of words+audio+aligner) - re-runs skip alignment.
* F2 real layout engine: measured with font metrics, balanced wrapping, safe regions, no clipping;
  highlight pills are computed from the same metrics (test `test_highlight_box_contains_glyphs`).
* F3 look lives in style packs, not code.  F4 waveform from a one-pass spectrum analysis.
* F5 font stack with per-word script fallback.  F6 chunked alignment at silences, per-chunk cache,
  90% coverage gate that stops with the unaligned words listed.  F8 annotation v2.
* New offline `vad` aligner (no MFA install) - see accuracy below.

## Measured (this sandbox: 1 CPU core, 1080p unless noted)

* Tests: 9 original + 62 new = **71 passing** (`python -m pytest`). Includes tighten (matches a recording that was tight from the start), TextGrid import (tiers, `<unk>`, mismatch diff, offsets), verify (rejects wrong size, truncated or garbage files), width-overflow checks at 3 aspect ratios, parser, wrapping, font fallback,
  chunked alignment, coverage gate, planner rules, report on a deliberately bad video, every style drawing,
  **serial vs parallel frames byte-identical for every style**, and a **video sync test**: a real mp4 is rendered
  and decoded; every word start shows a pixel change within one frame (<=1 miss tolerated).
* `vad` aligner on synthetic speech with known truth: mean error 0.10 s (short clip), 0.19 s mean / 0.37 s p95
  (10,751 words, random word lengths). Typical error scales with sentence length. `even` was 0.52 s.
  Good for phrase/page captions; for tight word-level highlights use `--aligner mfa` or `whisper`.
* 10,751 words / 84 min audio: align 7 s, plan <1 s, report 0.3 s.
* Render speed, single core (python and ffmpeg compete; multi-core machines do better, use `--workers`):
  podcast_green 28 fps (breathing + animation), fluency_yellow 32, story 22, karaoke 28, shorts 25  ->  a 45-min 30-fps video is roughly 40-60 min.
  **horror / crime ~7 fps (about 3 h per 45 min)** because per-frame film grain makes every frame unique and
  expensive to encode. Mitigations: `--workers`, lower `fps: 24`, smaller `grain.amount`, or drop grain.
  (FFmpeg's own `noise`/`colorbalance` filters were slower still, so grain/vignette/tint run in Pillow.)

## NOT verified / NOT built (be aware)

* **Real speech.** Everything was tested with synthetic tone-burst "speech". MFA, Whisper and Gentle aligners are wired
  in (via the original monovid code, chunked + cached) but were **not run** here (not installed offline).
* The TextGrid importer is tested with TextGrids written by praatio from synthetic timings, **not with a real MFA output file**.
* `tighten` was tested on synthetic audio; listen to the result on real narration before publishing (try `--dry-run` first, then larger `--max-pause`).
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

## Hindi, Shorts, visuals (added in the monovid+ expansion patches)

- **Hindi**: `।`/`॥` end sentences; typewriter/karaoke work per grapheme cluster; `mvp doctor --hindi` makes libraqm + a
  Devanagari font required; `--digits keep|devanagari|western`. Not done: per-run fonts *inside one token*
  (per-word fallback exists), `loop_end`, a Hindi forced aligner.
- **Shorts**: `mvp shorts script.txt voice.wav` (A), `mvp shorts --from scene_plan.json --count 5 --target 25-55` (B),
  `... --series 3` (C). Layout via the style's `shorts:` block (safe zones, progress bar). Writes `shorts_manifest.json`.
- **Visuals**: `mvp visuals plan.json --script script.txt` or `mvp build ... --visuals`. `<<scene gas station at night>>`
  sets a scene's query; providers `pexels,pixabay,openverse,wikimedia,folder:/path`; `--fallback procedural` gives dark
  fog/dust/rain/vhs stills; style `visuals:` block (`dim`, `zoom`, `kb_period`, `fallback`, `procedural`); shared cache in
  `~/.monovid/cache/visuals`; `attribution.txt` is written next to the plan.
- `<<kind args>>` cues other than `scene` (e.g. `<<sfx door>>`) are parsed and stored in `meta["cues"]`; nothing consumes them yet.
