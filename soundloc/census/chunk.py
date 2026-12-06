"""One chunk through the census: probe -> stereo audit -> music gate -> event miner -> one stats row + kept events."""
import argparse
import csv
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
from collections import Counter

import numpy as np

from .. import media, semantic
from ..persist import fnum, r3
from ..stereo import audit_stream, stereo_ok
from .ledger import EVENT_FIELDS

KEY_VIDEO = ("video_id", "source_video_id", "vid")


def add_chunk_args(p):
    """Per-chunk audit + mining options, shared by every census source."""
    p.add_argument("--max-audit-s", type=float, default=300, help="seconds of audio used for the stereo audit")
    p.add_argument("--silent-db", type=float, default=-70, help="both channels below this RMS dBFS -> 'silent'")
    p.add_argument("--max-imbalance-db", type=float, default=20,
                   help="L/R RMS gap above this -> 'unbalanced (one channel near-dead)', not mined")
    p.add_argument("--allow-narrow", action="store_true", help="also mine 'stereo but very narrow'")
    p.add_argument("--landscape-only", action="store_true")
    p.add_argument("--audit-only", action="store_true", help="stereo census only, skip the miner (fast first pass)")
    p.add_argument("--keep-cats", default="A,B,B2", help="event categories written to events.csv")
    p.add_argument("--semantic", action=argparse.BooleanOptionalAction, default=True,
                   help="music gate per chunk + A only when a YOLO-tracked object that can make the tagged sound "
                        "moves with it. --no-semantic = screen-motion agreement only")
    p.add_argument("--yolo", default="yolo11n.pt", help="ultralytics weights (downloaded on first use)")
    p.add_argument("--device", default="auto", help="PANNs device for the music gate: auto / cuda / cpu")
    p.add_argument("--music-thr", type=float, default=0.5, help="P(Music) at/above this counts as music")
    p.add_argument("--max-music-frac", type=float, default=0.5,
                   help="skip the chunk if this fraction of its 10 s windows is music")
    p.add_argument("--speech", action="store_true",
                   help="let a visible person confirm speech/crowd sounds as A (unreliable: mostly the filmer)")
    p.add_argument("--hfov", type=float, default=70, help="phone main camera, landscape 16:9 ~65-75 deg")
    p.add_argument("--ignore-bottom", type=float, default=0.0)
    p.add_argument("miner_args", nargs=argparse.REMAINDER, help="after --, extra args for the miner's analyze")


def preflight(a):
    """Fail fast: ffmpeg on PATH, and (with --semantic) both models loadable — downloaded once, up front."""
    missing = [t for t in ("ffmpeg", "ffprobe") if not shutil.which(t)]
    if missing:
        raise SystemExit(f"[run] not on PATH: {', '.join(missing)} — e.g. `conda install -c conda-forge ffmpeg` "
                         f"or `module load ffmpeg`, then rerun")
    if a.semantic and not a.audit_only and not getattr(a, "screen_only", False):
        try:
            semantic.panns(a.device)
            semantic.load_yolo(a.yolo)
        except ImportError as e:
            raise SystemExit(f"[run] --semantic needs PANNs and YOLO ({e}): pip install panns_inference ultralytics "
                             f"torch   (or run with --no-semantic)")
        print(f"[run] semantic checks on: PANNs on {semantic.panns_device()}, YOLO weights {a.yolo}")


def _geometry(v):
    """Rotation-aware width / height / orientation and fps of an ffprobe video stream."""
    w, h = int(v.get("width", 0)), int(v.get("height", 0))
    rot = v.get("tags", {}).get("rotate") or next(
        (sd.get("rotation") for sd in v.get("side_data_list", []) if "rotation" in sd), 0)
    if abs(int(float(rot or 0))) % 180 == 90:
        w, h = h, w
    orient = "landscape" if w > h * 1.05 else "portrait" if h > w * 1.05 else "square"
    num, _, den = (v.get("avg_frame_rate") or "0/1").partition("/")
    fps = r3(float(num) / float(den or 1)) if fnum(den) else ""
    return dict(width=w, height=h, orient=orient, vcodec=v.get("codec_name", ""), fps=fps)


def _mine(a, path, workdir):
    """The event miner in a fresh process (isolates model memory; hand-held camera profile)."""
    sem = []
    if a.semantic:
        sem = ["--tagger", "panns", "--yolo", a.yolo, "--require-match", "--music-thr", str(a.music_thr)]
        if not a.speech:
            sem.append("--exclude-speech")
    media.run_module("soundloc.miner", "ingest", path, "-o", workdir)
    media.run_module("soundloc.miner", "analyze", workdir, "--profile", "handheld", "--hfov", a.hfov,
                     "--ignore-bottom", a.ignore_bottom, "--no-report", *sem, *a.miner_args)
    return list(csv.DictReader(open(os.path.join(workdir, "candidates.csv"))))


def process_chunk(a, job, tmp_root):
    """job: dict(cid, shard, mp4, meta). Returns (stats row, kept event rows)."""
    cid, path, meta = job["cid"], job["mp4"], job["meta"] or {}
    stat = dict(chunk_id=cid, shard=job["shard"], status="ok", mined=False,
                video_id=next((meta[k] for k in KEY_VIDEO if meta.get(k)), None) or video_of(cid),
                chunk_start_sec=meta.get("chunk_start_sec", ""))
    info = media.probe(path)
    v, au = media.first_stream(info, "video"), media.first_stream(info, "audio")
    stat["duration_s"] = r3(info.get("format", {}).get("duration"))
    if v:
        stat.update(_geometry(v))
    orient = stat.get("orient", "")
    if not au:
        stat["verdict"] = "no audio stream"
        return stat, []
    row, x, sr = audit_stream(path, au, a.max_audit_s, a.silent_db, a.max_imbalance_db)
    stat.update(row)
    if x is None or not stereo_ok(stat["verdict"], a.allow_narrow) or (a.landscape_only and orient == "portrait") \
            or a.audit_only:
        return stat, []
    if a.semantic:
        mf, tags = semantic.music_fraction(x, sr, a.music_thr)
        stat.update(music_frac=r3(mf), chunk_tags=tags)
        if mf >= a.max_music_frac:
            stat["skip_reason"] = "music"  # music for most of the chunk: not mined at all
            return stat, []

    wd = tempfile.mkdtemp(prefix=cid + "_", dir=tmp_root)
    try:
        cands = _mine(a, path, wd)
    except Exception as e:  # keep the audit stats; only the mining step failed
        stat["status"] = f"error (mining): {e}"[:300]
        log_error(a.work, cid, getattr(e, "full", repr(e)))
        return stat, []
    finally:
        shutil.rmtree(wd, ignore_errors=True)
    codes = Counter(c["category"].split(":")[0] for c in cands)
    avs = [fnum(c.get("av_corr")) for c in cands if c["category"].startswith("A")]
    stat.update(mined=True, n_events=len(cands), **{f"n_{k}": codes.get(k, 0) for k in ("A", "B", "B2", "C", "R")},
                best_rank=max((fnum(c["rank"]) or -1e9 for c in cands), default=""),
                best_av_corr=r3(max((v for v in avs if v is not None), default=None)))
    keep = set(a.keep_cats.split(","))
    events = [dict(chunk_id=cid, shard=job["shard"], orient=orient, **{k: c.get(k, "") for k in EVENT_FIELDS})
              for c in cands if c["category"].split(":")[0] in keep]
    return stat, events


def run_chunk(a, ledger, job, tmp_root):
    """process_chunk with errors caught, the chunk file deleted and the result recorded. Returns the stats row."""
    t0 = time.time()
    try:
        stat, events = process_chunk(a, job, tmp_root)
    except Exception as e:
        stat, events = dict(chunk_id=job["cid"], shard=job["shard"], status=f"error: {e}"[:300]), []
        log_error(a.work, job["cid"], getattr(e, "full", traceback.format_exc()))
    finally:
        if os.path.exists(job["mp4"]):
            os.remove(job["mp4"])
    stat["elapsed_s"] = round(time.time() - t0, 1)
    ledger.record(stat, events)
    return stat


def video_of(chunk_id):
    return re.sub(r"[_-]?\d{4}$", "", chunk_id)


_ERR_LOCK = threading.Lock()


def log_error(work, cid, text):
    """Full tracebacks go to errors.log (small); the stats row only keeps the last line."""
    with _ERR_LOCK, open(os.path.join(work, "errors.log"), "a") as f:
        f.write(f"==== {time.strftime('%Y-%m-%d %H:%M:%S')} {cid}\n{text}\n")
