"""mvp - monovid+ command line  (named `mvp` because `mv` is the Unix move command)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .align import AlignmentError, align_script
from .data import Plan, WordsFile
from .parser2 import parse_script
from .planner import make_plan, sentences_of
from .style import list_styles


def _log(*a):
    print("[mvp]", *a, flush=True)


def _progress(k, n, el):
    eta = el / max(k, 1) * (n - k)
    print(f"\r[mvp] frame {k}/{n}  {k / max(el, 1e-6):.1f} fps  eta {eta / 60:.1f} min   ", end="", flush=True)


def _verify_after(plan, out, start=0.0, end=None):
    from .verify import verify_output
    w, h = (int(x) for x in plan.size.lower().split("x"))
    info = verify_output(out, w - w % 2, h - h % 2, plan.fps, min(end or plan.duration, plan.duration) - start)
    _log(f"verified: {info['video']}, {info['audio']}, {info['duration']:.1f}s, {info['size_mb']} MB"
         + ("" if info["faststart"] else " (no faststart)"))
    for n in info["notes"]:
        _log("note:", n)


def _align_args(p):
    p.add_argument("--aligner", default="vad", choices=["vad", "even", "mfa", "whisper", "gentle", "textgrid"],
                   help="vad = offline, no install (default); mfa/whisper/gentle = more precise")
    p.add_argument("--textgrid", help="import an MFA TextGrid you made elsewhere (implies --aligner textgrid)")
    p.add_argument("--textgrid-tier", help="word tier name (auto-detected when there is exactly one)")
    p.add_argument("--time-offset", type=float, default=0.0, help="seconds added to every TextGrid time")
    p.add_argument("--mfa-cmd", default="mfa")
    p.add_argument("--mfa-args", default="")
    p.add_argument("--whisper-model", default="base")
    p.add_argument("--gentle-url", default="http://localhost:8765")
    p.add_argument("--chunk-seconds", type=float, default=150.0)
    p.add_argument("--min-coverage", type=float, default=0.90)
    p.add_argument("--cache-dir", default=".monovid_cache")
    p.add_argument("--force", action="store_true", help="ignore cached words.json")


def _do_align(a, parsed, audio, out_json):
    kw = {}
    if a.textgrid:
        a.aligner = "textgrid"
        kw = dict(textgrid_path=a.textgrid, textgrid_tier=a.textgrid_tier, time_offset=a.time_offset)
    elif a.aligner == "mfa":
        kw = dict(mfa_cmd=a.mfa_cmd, mfa_args=a.mfa_args)
    elif a.aligner == "whisper":
        kw = dict(whisper_model=a.whisper_model)
    elif a.aligner == "gentle":
        kw = dict(gentle_url=a.gentle_url)
    return align_script(parsed, audio, aligner=a.aligner, out_json=out_json, cache_dir=a.cache_dir,
                        chunk_seconds=a.chunk_seconds, min_coverage=a.min_coverage, force=a.force, log=_log, **kw)


def _tight_args(p):
    p.add_argument("--max-pause", type=float, default=0.5, help="longest pause kept inside a sentence (s)")
    p.add_argument("--sentence-pause", type=float, default=0.8, help="longest pause kept between sentences")
    p.add_argument("--paragraph-pause", type=float, default=1.0, help="longest pause kept between paragraphs")
    p.add_argument("--lead", type=float, default=0.25, help="silence kept before the first word")
    p.add_argument("--tail", type=float, default=0.5, help="silence kept after the last word")
    p.add_argument("--fade-ms", type=float, default=12.0, help="fade at every join to avoid clicks")
    p.add_argument("--speed", type=float, default=1.0, help="global tempo, pitch preserved (1.05 = 5%% faster)")


def _tight_kw(a):
    return dict(max_pause=a.max_pause, sentence_pause=a.sentence_pause, paragraph_pause=a.paragraph_pause,
                lead=a.lead, tail=a.tail, speed=a.speed, fade=a.fade_ms / 1000.0)


def _visual_args(p, flag=False):
    if flag:
        p.add_argument("--visuals", action="store_true", help="fetch a picture per scene (see `mvp visuals`) before rendering")
    p.add_argument("--providers", help="comma list: pexels,pixabay,openverse,wikimedia,folder:/path (default: style visuals.providers)")
    p.add_argument("--library", help="offline category library (see monovid_plus.make_library)")
    p.add_argument("--fallback", choices=["library", "procedural", "card"], help="when nothing matches (default: style visuals.fallback, else library)")
    p.add_argument("--orientation", choices=["auto", "landscape", "portrait", "any"], default="auto")
    p.add_argument("--license", default="pd", choices=["pd", "attribution"])
    p.add_argument("--visual-cache", help="default: ~/.monovid/cache/visuals (shared by every video)")
    p.add_argument("--max-calls", type=int, default=400)


def _run_visuals(plan_path, script_path, out_dir, a):
    """Fill scene backgrounds in plan_path (rewritten in place) and generate attribution.txt in out_dir."""
    from . import imageladder as IL
    from .style import load_style
    pl = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    vis = {}
    try:
        vis = load_style(pl["style"]).get("visuals", {}) or {}
    except FileNotFoundError:
        pass
    names = (a.providers.split(",") if a.providers else list(vis.get("providers", ["openverse", "wikimedia"])))
    names = [n for n in names if n not in ("local_library",)]
    orient = IL.orientation_for(pl["size"]) if a.orientation == "auto" else a.orientation
    w, h = (int(x) for x in pl["size"].lower().split("x"))
    lad = IL.Ladder(a.visual_cache or IL.shared_cache_dir(), IL.make_providers(names, a.license, log=_log),
                    a.library or vis.get("library"), orientation=orient, size=(w, h), max_calls=a.max_calls,
                    min_width=1280 if orient != "portrait" else 1080,
                    fallback=a.fallback or vis.get("fallback", "library"),
                    procedural_kinds=tuple(vis.get("procedural", ("fog", "dust", "vhs"))), log=_log)
    rep = IL.assign_images(Path(plan_path), Path(script_path).read_text(encoding="utf-8"), Path(out_dir), lad, log=_log)
    _log("visuals:", rep["levels"], f"-> {out_dir}/attribution.txt (paste it into the video description)")
    return rep


def _plan_args(p):
    p.add_argument("--style", default="podcast_green", help="built-in name or path to a .yaml (see `mvp styles`)")
    p.add_argument("--translations", help="JSON: list in sentence order, or dict by sentence index/text")
    p.add_argument("--wordlist", help="JSON {word: meaning} for automatic vocabulary cards")
    p.add_argument("--size", help="override WxH")
    p.add_argument("--fps", type=int)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mvp", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("styles", help="list built-in style packs")
    p = sub.add_parser("doctor", help="check ffmpeg, encoders, fonts, libraqm, optional aligners")
    p.add_argument("--hindi", action="store_true", help="make libraqm and a Devanagari font REQUIRED (exit code 1 if missing)")
    p = sub.add_parser("verify", help="verify a rendered mp4 (codec, size, fps, duration, full decode)")
    p.add_argument("video"); p.add_argument("--plan", help="scene_plan.json to take size/fps/duration from")
    p.add_argument("--size"); p.add_argument("--fps", type=float); p.add_argument("--duration", type=float)
    p = sub.add_parser("parse", help="show words, speakers, vocabulary, cards")
    p.add_argument("script"); p.add_argument("--digits", default="keep", choices=["keep", "devanagari", "western"])
    p = sub.add_parser("sentences", help="write a translations.json skeleton for a script")
    p.add_argument("script")
    p.add_argument("-o", "--output", default="translations.json")

    p = sub.add_parser("align", help="script + audio -> words.json (cached)")
    p.add_argument("script"); p.add_argument("audio")
    p.add_argument("-o", "--output", default="words.json")
    p.add_argument("--digits", default="keep", choices=["keep", "devanagari", "western"], help="digit script for the whole script")
    _align_args(p)

    p = sub.add_parser("tighten", help="cut dead air from the narration; writes new audio + remapped words.json")
    p.add_argument("words"); p.add_argument("audio")
    p.add_argument("-o", "--output", default="words_tight.json")
    p.add_argument("--audio-out", default="voice_tight.flac", help=".flac/.wav (lossless, default) or .m4a/.mp3")
    _tight_args(p)
    p.add_argument("--dry-run", action="store_true", help="show the cuts and the ffmpeg command, change nothing")
    p.add_argument("--cache-dir", default=".monovid_cache")

    p = sub.add_parser("plan", help="words.json -> scene_plan.json (editable)")
    p.add_argument("words")
    p.add_argument("-o", "--output", default="scene_plan.json")
    _plan_args(p)

    p = sub.add_parser("visuals", help="one picture per scene: providers -> cache -> offline library -> procedural; writes attribution.txt")
    p.add_argument("plan"); p.add_argument("--script", required=True)
    p.add_argument("--out", default="build_visuals"); p.add_argument("-o", "--output", help="write the updated plan here (default: rewrite in place)")
    _visual_args(p)

    p = sub.add_parser("preview", help="render ONE frame as PNG")
    p.add_argument("plan"); p.add_argument("--at", type=float, default=1.0)
    p.add_argument("-o", "--output", default="preview.png")
    p.add_argument("--cache-dir", default=".monovid_cache")

    p = sub.add_parser("render", help="scene_plan.json -> mp4")
    p.add_argument("plan"); p.add_argument("-o", "--output", default="video.mp4")
    p.add_argument("--audio"); p.add_argument("--start", type=float, default=0.0); p.add_argument("--end", type=float)
    p.add_argument("--crf", type=int, default=20); p.add_argument("--preset", default="medium")
    p.add_argument("--workers", type=int, help="parallel frame workers (default: CPU cores - 1, max 6)")
    p.add_argument("--cache-dir", default=".monovid_cache")
    p.add_argument("--dry-run", action="store_true", help="print the ffmpeg command and frame count, render nothing")
    p.add_argument("--no-verify", action="store_true", help="skip the post-render verification")

    p = sub.add_parser("report", help="pre-publish engagement report (.md or .html)")
    p.add_argument("plan"); p.add_argument("-o", "--output")
    p.add_argument("--wordlist", help="text file of known words (one per line / space separated)")
    p.add_argument("--cache-dir", default=".monovid_cache")

    p = sub.add_parser("thumb", help="rule-based thumbnail from a style pack")
    p.add_argument("--style", default="story"); p.add_argument("--title", required=True)
    p.add_argument("--text", default=""); p.add_argument("--tag", default="")
    p.add_argument("--portrait"); p.add_argument("--duration", default="")
    p.add_argument("-o", "--output", default="thumb.png")

    p = sub.add_parser("retention", help="map a YouTube retention export onto scenes")
    p.add_argument("plan"); p.add_argument("curve"); p.add_argument("-o", "--output")

    p = sub.add_parser("build", help="everything: align + plan + render + report")
    p.add_argument("script"); p.add_argument("audio")
    p.add_argument("-o", "--output", default="video.mp4")
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--workers", type=int, help="parallel frame workers (default: CPU cores - 1, max 6)")
    p.add_argument("--preview-only", action="store_true", help="write preview.png instead of the video")
    p.add_argument("--wordlist-known", help="known-words text file for the report")
    p.add_argument("--digits", default="keep", choices=["keep", "devanagari", "western"], help="digit script for the whole script")
    p.add_argument("--tighten", action="store_true", help="cut dead air first (see `mvp tighten`), then build from the tightened audio")
    _tight_args(p)
    _visual_args(p, flag=True)
    _align_args(p); _plan_args(p)

    p = sub.add_parser("shorts", help="vertical 9:16 Shorts: native (A), cut from a long video (B), or a series (C)")
    p.add_argument("script", nargs="?", help="script.txt (modes A / C, or B when --count is given)")
    p.add_argument("voice", nargs="?", help="narration audio for the script")
    p.add_argument("--from", dest="source", help="mode B: an existing scene_plan.json or words.json")
    p.add_argument("--audio", help="audio file (default: the one stored in --from)")
    p.add_argument("--count", type=int, help="mode B: how many clips to cut (default 5 with --from)")
    p.add_argument("--target", default="25-55", help="mode B: clip length range in seconds, e.g. 25-55 (max 180)")
    p.add_argument("--series", type=int, default=0, help="mode C: split into N parts at sentence ends, 'Part n/N'")
    p.add_argument("--part-label", default="Part {n}/{N}", help='label template, e.g. "भाग {n}/{N}"')
    p.add_argument("--lang", choices=["auto", "en", "hi"], default="auto", help="hook / pronoun lexicon")
    p.add_argument("--hooks", help="text file, one extra hook opener per line")
    p.add_argument("--tags", default="", help="extra hashtags for the manifest, space separated")
    p.add_argument("--out-dir", default="shorts")
    p.add_argument("--slug", help="file name stem (default from the input name)")
    p.add_argument("--crf", type=int, default=26)
    p.add_argument("--workers", type=int)
    p.add_argument("--cover", action="store_true", help="also write a 2160x3840 cover frame per short")
    p.add_argument("--dry-run", action="store_true", help="show the picked windows and the ffmpeg commands, render nothing")
    p.add_argument("--digits", default="keep", choices=["keep", "devanagari", "western"])
    p.add_argument("--style", help="built-in name or .yaml; its `shorts:` block sets the layout (default: the plan's style, or shorts_pop)")
    p.add_argument("--translations"); p.add_argument("--wordlist")
    _align_args(p)

    a = ap.parse_args(argv)
    try:
        return _run(a)
    except (AlignmentError, FileNotFoundError, ValueError, RuntimeError) as e:   # VerifyError is a RuntimeError
        print(f"error: {e}", file=sys.stderr)
        return 2


def _run(a) -> int:
    if a.cmd == "styles":
        print("\n".join(list_styles()))
    elif a.cmd == "doctor":
        from .doctor import format_doctor, run_doctor
        checks = run_doctor(hindi=a.hindi)
        print(format_doctor(checks))
        return 1 if any(c.status == "fail" and c.required for c in checks) else 0
    elif a.cmd == "verify":
        from .verify import verify_output
        if a.plan:
            pl = Plan.load(a.plan)
            w, h = (int(x) for x in pl.size.lower().split("x")); fps, dur = pl.fps, pl.duration
        else:
            if not (a.size and a.fps and a.duration):
                raise ValueError("give --plan, or all of --size WxH --fps N --duration S")
            w, h = (int(x) for x in a.size.lower().split("x")); fps, dur = a.fps, a.duration
        info = verify_output(a.video, w - w % 2, h - h % 2, fps, dur)
        for k, v in info.items():
            print(f"{k}: {v}")
        _log("verification passed")
    elif a.cmd == "parse":
        ps = parse_script(Path(a.script).read_text(encoding="utf-8"), a.digits)
        print(f"{len(ps.words)} words, {ps.paragraph[-1] + 1 if ps.words else 0} paragraphs, {ps.sentence[-1] + 1 if ps.words else 0} sentences")
        print("speakers:", sorted({s for s in ps.speaker if s}) or "-")
        print("vocab:", {ps.words[k]: v for k, v in ps.vocab.items()} or "-")
        print("title cards:", [c["text"] for c in ps.cards] or "-", "| style switches:", ps.style_switches or "-")
        print("intended pauses:", ps.pauses or "-")
    elif a.cmd == "sentences":
        ps = parse_script(Path(a.script).read_text(encoding="utf-8"))
        class W:  # minimal stand-in so sentences_of can be reused
            def __init__(s, i): s.index, s.text, s.start, s.end, s.sentence = i, ps.words[i], 0, 0, ps.sentence[i]
        sents = sentences_of([W(i) for i in range(len(ps.words))])
        Path(a.output).write_text(json.dumps({s["text"]: "" for s in sents}, ensure_ascii=False, indent=1), encoding="utf-8")
        _log(f"{len(sents)} sentences -> {a.output} (fill in the translations, keep the keys)")
    elif a.cmd == "align":
        ps = parse_script(Path(a.script).read_text(encoding="utf-8"), a.digits)
        _do_align(a, ps, a.audio, a.output)
        _log(f"-> {a.output}")
    elif a.cmd == "tighten":
        from .tighten import tighten
        wf = WordsFile.load(a.words)
        new, tp, _ = tighten(wf, a.audio, a.audio_out, cache_dir=a.cache_dir, dry_run=a.dry_run, log=_log, **_tight_kw(a))
        if not a.dry_run:
            new.save(a.output)
            _log(f"-> {a.audio_out} and {a.output}")
    elif a.cmd == "plan":
        plan = make_plan(WordsFile.load(a.words), a.style, translations=a.translations, wordlist=a.wordlist,
                         size=a.size, fps=a.fps)
        plan.save(a.output)
        _log(f"{len(plan.scenes)} scenes, {len(plan.cards)} cards -> {a.output}")
        for w in plan.warnings:
            _log("warning:", w)
    elif a.cmd == "preview":
        from .render import preview
        preview(Plan.load(a.plan), a.at, a.output, cache_dir=a.cache_dir)
        _log(f"frame at {a.at}s -> {a.output}")
    elif a.cmd == "render":
        from .render import render_video
        plan = Plan.load(a.plan)
        render_video(plan, a.output, audio=a.audio, start=a.start, end=a.end, workers=a.workers, crf=a.crf,
                     preset=a.preset, cache_dir=a.cache_dir, dry_run=a.dry_run, progress=_progress)
        if not a.dry_run:
            print()
            _log(f"done -> {a.output}")
            if not a.no_verify:
                _verify_after(plan, a.output, a.start, a.end)
    elif a.cmd == "report":
        from .render import load_env
        from . import report as rp
        plan = Plan.load(a.plan)
        R = rp.analyse(plan, load_env(plan, a.cache_dir), a.wordlist)
        if a.output:
            Path(a.output).write_text(rp.to_html(R) if a.output.endswith(".html") else rp.to_markdown(R), encoding="utf-8")
            _log(f"{R.summary['flags']} flags -> {a.output}")
        else:
            print(rp.to_markdown(R))
    elif a.cmd == "thumb":
        from .thumbs import make_thumbnail
        make_thumbnail(a.style, a.title, a.output, text=a.text, tag=a.tag, portrait_path=a.portrait, duration=a.duration)
        _log(f"-> {a.output}")
    elif a.cmd == "retention":
        from . import retention as rt
        plan = Plan.load(a.plan)
        md = rt.to_markdown(rt.map_to_scenes(plan, rt.load_curve(a.curve)), plan.duration)
        if a.output:
            Path(a.output).write_text(md, encoding="utf-8")
        else:
            print(md)
    elif a.cmd == "visuals":
        import shutil
        target = Path(a.output) if a.output else Path(a.plan)
        if a.output:
            shutil.copyfile(a.plan, target)
        _run_visuals(target, a.script, a.out, a)
        _log(f"plan -> {target} (render it with `mvp render {target}`)")
    elif a.cmd == "shorts":
        return _run_shorts(a)
    elif a.cmd == "build":
        out = Path(a.output)
        stem = out.with_suffix("")
        ps = parse_script(Path(a.script).read_text(encoding="utf-8"), a.digits)
        if not ps.words:
            raise ValueError("script is empty")
        wf = _do_align(a, ps, a.audio, str(stem) + "_words.json")
        audio_for_video = str(Path(a.audio).resolve())
        if a.tighten:
            from .tighten import tighten
            tight_audio = str(stem) + "_tight.flac"
            wf, tp, _ = tighten(wf, a.audio, tight_audio, cache_dir=a.cache_dir, log=_log, **_tight_kw(a))
            wf.save(str(stem) + "_words_tight.json")
            audio_for_video = str(Path(tight_audio).resolve())
        plan = make_plan(wf, a.style, translations=a.translations, wordlist=a.wordlist, size=a.size, fps=a.fps,
                         audio=audio_for_video)
        plan.save(str(stem) + "_plan.json")
        for w in plan.warnings:
            _log("warning:", w)
        if a.visuals:
            _run_visuals(str(stem) + "_plan.json", a.script, str(stem) + "_visuals", a)
            plan = Plan.load(str(stem) + "_plan.json")
        from .render import load_env, preview, render_video
        from . import report as rp
        env = load_env(plan, a.cache_dir)
        R = rp.analyse(plan, env, a.wordlist_known)
        Path(str(stem) + "_report.md").write_text(rp.to_markdown(R), encoding="utf-8")
        _log(f"report: {sum(f.severity == 'warn' for f in R.flags)} warnings -> {stem}_report.md")
        if a.preview_only:
            preview(plan, min(2.0, plan.duration / 2), str(stem) + "_preview.png", env)
        elif not a.no_render:
            render_video(plan, out, env=env, workers=a.workers, progress=_progress)
            print()
            _log(f"done -> {out}")
            _verify_after(plan, out)
    return 0


def _run_shorts(a) -> int:
    from . import shorts as sh
    if a.source:
        src = Path(a.source)
        data = json.loads(src.read_text(encoding="utf-8"))
        audio = str(Path(a.audio).resolve()) if a.audio else None
        if "scenes" in data:
            plan = Plan.load(src)
            if audio:
                plan.audio = audio
            if a.style:
                plan.style = a.style
        else:
            plan = make_plan(WordsFile.load(src), a.style or "shorts_pop", translations=a.translations,
                             wordlist=a.wordlist, audio=audio)
        slug = a.slug or src.stem
    else:
        if not (a.script and a.voice):
            raise ValueError("give script.txt and the narration audio, or --from scene_plan.json / words.json")
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        ps = parse_script(Path(a.script).read_text(encoding="utf-8"), a.digits)
        if not ps.words:
            raise ValueError("script is empty")
        slug = a.slug or Path(a.script).stem
        wf = _do_align(a, ps, a.voice, str(Path(a.out_dir) / slug) + "_words.json")
        plan = make_plan(wf, a.style or "shorts_pop", translations=a.translations, wordlist=a.wordlist,
                         audio=str(Path(a.voice).resolve()))
    mode = "C" if a.series else ("B" if (a.source or a.count) else "A")
    try:
        lo, hi = (float(x) for x in a.target.split("-"))
    except ValueError:
        raise ValueError(f"--target must look like 25-55, got {a.target!r}")
    hooks = [l.strip() for l in Path(a.hooks).read_text(encoding="utf-8").splitlines() if l.strip()] if a.hooks else None
    wins = sh.plan_windows(plan, mode=mode, count=a.count or 5, target=(lo, hi), series=a.series,
                           lang=None if a.lang == "auto" else a.lang, hooks=hooks)
    _log(f"mode {mode}: {len(wins)} short(s)")
    for k, w in enumerate(wins, 1):
        _log(f"  {k}. {w.start:.1f}-{w.end:.1f}s ({w.duration:.1f}s) score {w.score} | {w.hook_text}")
    man = sh.render_shorts(plan, wins, a.out_dir, slug=sh.slugify(slug), mode=mode, style_name=plan.style,
                           tags=a.tags.split(), part_label=a.part_label, crf=a.crf, workers=a.workers, cover=a.cover,
                           dry_run=a.dry_run, progress=_progress, log=_log)
    if not a.dry_run:
        print()
        _log(f"{len(man)} short(s) -> {a.out_dir}/ (manifest: shorts_manifest.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
