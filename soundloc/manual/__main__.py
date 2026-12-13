"""CLI: python -m soundloc.manual {prepare,serve,compare} --work WORK ...

  # 1. on a GPU node (ssl env): clips, tracks, stems (SAM-Audio in its own env, see README)
  python -m soundloc.manual prepare --work out/manual1 --url "https://www.youtube.com/watch?v=..." \\
      --clip-len 10 --stride 10 --limit 12 --yolo yolo11n.pt --hfov 80 \\
      --separator samaudio --sep-python ~/miniconda3/envs/samaudio/bin/python --prompts "car horn,siren"
  # 2. label in your browser (login node is fine; nothing heavy runs):
  python -m soundloc.manual serve --work out/manual1 --port 8765
  #    from your laptop:  ssh -N -L 8765:localhost:8765 <you>@nexus...   then open http://localhost:8765
  #    (if serve runs on a compute node: ssh -N -L 8765:<node>:8765 <you>@<login host> and serve --host 0.0.0.0)
  # 3. compare (CPU is enough):
  python -m soundloc.manual compare --work out/manual1
"""
import argparse
import sys

from ..config import CAMERA_PROFILES
from . import __doc__ as PKG_DOC


def build_parser():
    ap = argparse.ArgumentParser(prog="python -m soundloc.manual", description=PKG_DOC + "\n" + __doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="video -> clips, tracks, stems")
    p.add_argument("--work", required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="YouTube link (downloaded once to WORK/source.mkv)")
    src.add_argument("--video", help="a local video file instead")
    p.add_argument("--section", default="", help='download only this part of --url, e.g. "120-300" (s)')
    p.add_argument("--clips", default="", help='explicit clip spans in the source, e.g. "12-22,40.5-50" (s)')
    p.add_argument("--start", type=float, default=0.0, help="first clip start, s (without --clips)")
    p.add_argument("--clip-len", type=float, default=10.0)
    p.add_argument("--stride", type=float, default=10.0)
    p.add_argument("--limit", type=int, default=12, help="max clips (0 = all)")
    p.add_argument("--yolo", required=True, help="ultralytics weights, e.g. yolo11n.pt (same as soundloc.label)")
    p.add_argument("--every", type=int, default=1, help="track every Nth frame")
    p.add_argument("--profile", choices=sorted(CAMERA_PROFILES), default="handheld")
    p.add_argument("--hfov", type=float, help="horizontal FOV, deg (default: from --profile)")
    p.add_argument("--separator", choices=["samaudio", "audiosep", "demucs", "none"], default="samaudio")
    p.add_argument("--sep-python", default="", help="python of the separator's env (default: this one)")
    p.add_argument("--sep-model", default=None,
                   help="samaudio: HF id (default facebook/sam-audio-large); demucs: htdemucs; audiosep: ckpt")
    p.add_argument("--sep-device", default="cuda")
    p.add_argument("--audiosep-repo", default="", help="AudioSep checkout (for --separator audiosep)")
    p.add_argument("--predict-spans", action="store_true", help="SAM-Audio: better, slower")
    p.add_argument("--rerank", type=int, default=1, help="SAM-Audio reranking candidates (8 = better, slower)")
    p.add_argument("--prompts", default="", help='extra sounds to separate in every clip, e.g. "car horn,siren"')
    p.add_argument("--tagger", choices=["panns"], help="also prompt with each clip's top PANNs tags")
    p.add_argument("--max-tags", type=int, default=3)
    p.add_argument("--redo", action="store_true", help="recut, retrack and re-separate existing clips")
    p.add_argument("--max-height", type=int, default=720)
    p.add_argument("--cookies-from-browser", default="")
    p.add_argument("--ytdlp-args", default="")

    p = sub.add_parser("serve", help="the labelling page")
    p.add_argument("--work", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)

    p = sub.add_parser("compare", help="the DOA labeller vs the manual labels")
    p.add_argument("--work", required=True)
    p.add_argument("--hfov", type=float, help="override the FOV saved at prepare")
    p.add_argument("--tagger", choices=["panns"], help="tag each trim with PANNs, as soundloc.label --tagger")
    p.add_argument("--tag-min-p", type=float, default=0.2)
    # soundloc.label's defaults
    p.add_argument("--fmin", type=float, default=250)
    p.add_argument("--fmax", type=float, default=8000)
    p.add_argument("--bg-pct", type=float, default=50)
    p.add_argument("--sig-db", type=float, default=10.0)
    p.add_argument("--spike-db", type=float, default=6.0)
    p.add_argument("--keep-db", type=float, default=3.0)
    p.add_argument("--max-gap", type=float, default=0.3)
    p.add_argument("--max-len", type=float, default=10.0)
    p.add_argument("--min-coverage", type=float, default=0.3)
    p.add_argument("--min-score", type=float, default=0.55)
    p.add_argument("--min-margin", type=float, default=0.05)
    p.add_argument("--spike-win", type=float, default=0.5)
    p.add_argument("--min-near", type=float, default=0.5)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.cmd == "prepare":
        if a.hfov is None:
            a.hfov = CAMERA_PROFILES[a.profile]["hfov"]
        from .prepare import run
        run(a)
    elif a.cmd == "serve":
        from .server import serve
        serve(a.work, a.host, a.port)
    else:
        from .compare import run
        run(a)


if __name__ == "__main__":
    sys.exit(main())
