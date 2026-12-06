"""CLI of the event miner: python -m soundloc.miner {ingest,analyze,export,run} ...

--profile sets the camera defaults (an explicit --hfov / --ignore-bottom still wins):
  gopro      helmet GoPro Hero 7, Wide: 118 deg FOV, bottom 12 % masked (helmet / handlebars)
  handheld   phone main camera in landscape: ~70 deg FOV, nothing masked
"""
import argparse
import sys

from .. import media
from . import __doc__ as MINER_DOC
from .analyze import analyze
from .ingest import ingest
from .report import export

PROFILES = {"gopro": dict(hfov=118.0, ignore_bottom=0.12), "handheld": dict(hfov=70.0, ignore_bottom=0.0)}


def add_analyze_args(p):
    p.add_argument("--profile", choices=sorted(PROFILES), default="gopro", help="camera defaults (see top)")
    p.add_argument("--fmin", type=float, default=250, help="event band low edge Hz (wind lives below)")
    p.add_argument("--fmax", type=float, default=8000)
    p.add_argument("--bg-win", type=float, default=15, help="rolling background window, s")
    p.add_argument("--k-mad", type=float, default=3.0, help="threshold = median + k*MAD")
    p.add_argument("--min-db", type=float, default=2.0, help="absolute min threshold (coherent dB)")
    p.add_argument("--merge-gap", type=float, default=1.0)
    p.add_argument("--min-dur", type=float, default=0.5)
    p.add_argument("--pan-db", type=float, default=3.0, help="min ILD p10-p90 range to call it panning")
    p.add_argument("--yaw-deg", type=float, default=25, help="head-turn threshold during an event")
    p.add_argument("--hfov", type=float, help="horizontal FOV deg (default: from --profile)")
    p.add_argument("--ignore-bottom", type=float, help="mask bottom fraction (default: from --profile)")
    p.add_argument("--ignore-top", type=float, default=0.0)
    p.add_argument("--diff-thr", type=int, default=22)
    p.add_argument("--vis-min-mass", type=float, default=0.01)
    p.add_argument("--swap-lr", action="store_true")
    p.add_argument("--tagger", choices=["panns"], help="AudioSet tagging (needs torch + panns_inference)")
    p.add_argument("--yolo", help="ultralytics weights, e.g. yolo11n.pt")
    p.add_argument("--no-report", action="store_true",
                   help="skip per-event contact sheets + HTML cards (batch mode: tables only)")
    p.add_argument("--require-match", action="store_true",
                   help="A only if a YOLO-tracked object of a class that makes the tagged sound moves with it "
                        "(needs --tagger panns --yolo W)")
    p.add_argument("--music-thr", type=float, default=0.5, help="event P(Music) at/above this -> 'R: music'")
    p.add_argument("--tag-min-p", type=float, default=0.2, help="min tag probability for sound->object matching")
    p.add_argument("--min-track-frames", type=int, default=5, help="min frames the matched object is tracked")
    p.add_argument("--exclude-speech", action="store_true",
                   help="human-voice sounds (speech, shouts, crowd, applause) can never be confirmed as A")


def apply_profile(a):
    for k, v in PROFILES[a.profile].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    return a


def build_parser(prog=None, description=MINER_DOC + "\n" + __doc__):
    ap = argparse.ArgumentParser(prog=prog, description=description,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest"); p.add_argument("inputs", nargs="+"); p.add_argument("-o", "--out", required=True)
    p = sub.add_parser("analyze"); p.add_argument("workdir"); add_analyze_args(p)
    p = sub.add_parser("export"); p.add_argument("workdir")
    p.add_argument("--top", type=int, default=30); p.add_argument("--pad", type=float, default=1.0)
    p = sub.add_parser("run", help="ingest + analyze + export")
    p.add_argument("inputs", nargs="+", help="video file(s); several GoPro chapters are joined")
    p.add_argument("-o", "--out", required=True); add_analyze_args(p)
    p.add_argument("--top", type=int, default=30); p.add_argument("--pad", type=float, default=1.0)
    return ap


def dispatch(a):
    if a.cmd == "ingest":
        ingest(a.inputs, a.out)
    elif a.cmd == "analyze":
        analyze(a.workdir, apply_profile(a))
    elif a.cmd == "export":
        export(a.workdir, a.top, a.pad)
    else:
        ingest(a.inputs, a.out)
        analyze(a.out, apply_profile(a))
        export(a.out, a.top, a.pad)


def main(argv=None, **parser_kw):
    a = build_parser(**parser_kw).parse_args(argv)
    try:
        dispatch(a)
    except media.CommandError as e:  # full ffmpeg output to stderr; the last line is what callers record
        sys.stderr.write(e.full + "\n")
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
