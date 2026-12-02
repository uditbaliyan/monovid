import argparse
import sys

from .parser import parse_script
from .pipeline import build_video
from .render import RenderConfig


def main(argv=None):
    ap = argparse.ArgumentParser(prog="monovid", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="annotated transcript + audio -> video")
    b.add_argument("script")
    b.add_argument("audio")
    b.add_argument("-o", "--output", default="out.mp4")
    b.add_argument("--provider", choices=["openverse", "wikimedia", "pexels", "google", "none"], default="openverse")
    b.add_argument("--license", dest="license_mode", choices=["pd", "attribution"], default="pd",
                   help="pd = CC0/public domain only; attribution = also CC BY/BY-SA (writes credits file)")
    b.add_argument("--aligner", choices=["mfa", "gentle", "whisper", "even"], default="mfa")
    b.add_argument("--mfa-cmd", default="mfa", help='e.g. "conda run -n aligner mfa"')
    b.add_argument("--mfa-dict", default="english_us_arpa")
    b.add_argument("--mfa-model", default="english_us_arpa")
    b.add_argument("--mfa-args", default="", help='extra mfa flags, e.g. "--beam 100 --retry_beam 400"')
    b.add_argument("--gentle-url", default="http://localhost:8765")
    b.add_argument("--whisper-model", default="base")
    b.add_argument("--size", default="1280x720")
    b.add_argument("--fps", type=int, default=30)
    b.add_argument("--seed", type=int)
    b.add_argument("--top-n", type=int, default=5)
    b.add_argument("--cache-dir", default=".monovid_cache")
    b.add_argument("--keep-cache", action="store_true")

    p = sub.add_parser("parse", help="show the clean script and detected topics")
    p.add_argument("script")

    a = ap.parse_args(argv)
    if a.cmd == "parse":
        ps = parse_script(open(a.script, encoding="utf-8").read())
        print("CLEAN SCRIPT:\n" + ps.clean_text + "\n")
        for s in ps.spans:
            print(f"para {s.paragraph} | {s.query!r:32} | words {s.start_word}-{s.end_word}")
        return 0

    w, h = (int(x) for x in a.size.lower().split("x"))
    build_video(a.script, a.audio, a.output, provider=a.provider, license_mode=a.license_mode, aligner=a.aligner,
                mfa_cmd=a.mfa_cmd, mfa_dictionary=a.mfa_dict, mfa_acoustic=a.mfa_model, mfa_args=a.mfa_args,
                gentle_url=a.gentle_url, whisper_model=a.whisper_model, seed=a.seed,
                top_n=a.top_n, cache_dir=a.cache_dir, keep_cache=a.keep_cache,
                render=RenderConfig(width=w, height=h, fps=a.fps))
    return 0


if __name__ == "__main__":
    sys.exit(main())
