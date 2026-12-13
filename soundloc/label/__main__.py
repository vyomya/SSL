"""CLI of the DOA labeller: python -m soundloc.label --clips CLIPS --out OUT --yolo W [options]

CLIPS is a recut spot-check folder (its clips/*.mp4, with the AudioSet tags from its spotcheck.csv) or video files.
Cut the clips WITHOUT the red event frame and with room for the sound to fade in and out:
  python -m soundloc.sources.youtube recut --work out/yt --top 20 --pad 4 --clean
  python -m soundloc.label --clips out/yt/spotcheck --out out/yt/labels --yolo yolo11n.pt --profile handheld --preview
OUT/labels.csv gets one row per clip (matched or why not); a clip already in it is skipped unless --redo.
"""
import argparse
import glob
import os
import sys

from .. import media
from ..config import CAMERA_PROFILES
from ..persist import append_csv, r3, read_csv
from ..semantic import format_tags, parse_tags
from . import __doc__ as LABEL_DOC
from .audio import follow
from .export import save, summary
from .match import pick, score_tracks
from .vision import track_objects

SR = 48000
INDEX_COLS = ["clip", "status", "reason", "spike_s", "spike_db", "trim_start", "trim_end", "class", "track_id",
              "score", "margin", "coverage", "side_corr", "loudness_corr", "near", "azimuth_mean", "azimuth_start",
              "azimuth_end", "labelled_frames", "tags", "hfov"]


def build_parser():
    ap = argparse.ArgumentParser(prog="python -m soundloc.label", description=LABEL_DOC + "\n" + __doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", required=True, help="spot-check folder(s) and/or video files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--yolo", required=True, help="ultralytics weights, e.g. yolo11n.pt")
    ap.add_argument("--profile", choices=sorted(CAMERA_PROFILES), default="handheld", help="camera FOV default")
    ap.add_argument("--hfov", type=float, help="horizontal FOV deg (default: from --profile)")
    ap.add_argument("--tagger", choices=["panns"], help="tag the trimmed sound with PANNs (else: spotcheck.csv tags)")
    ap.add_argument("--tag-min-p", type=float, default=0.2, help="min tag probability for sound -> object classes")
    ap.add_argument("--every", type=int, default=1, help="track every Nth video frame")
    ap.add_argument("--fmin", type=float, default=250)
    ap.add_argument("--fmax", type=float, default=8000)
    ap.add_argument("--bg-pct", type=float, default=50,
                    help="background of each frequency bin = this percentile of its power over the clip")
    ap.add_argument("--sig-db", type=float, default=10.0,
                    help="the sound's own bands: those this far above background at the spike")
    ap.add_argument("--spike-db", type=float, default=6.0, help="min rise of the spike over the background")
    ap.add_argument("--keep-db", type=float, default=3.0, help="follow the sound while its bands are this far above")
    ap.add_argument("--max-gap", type=float, default=0.3, help="longest dip below --keep-db that is bridged, s")
    ap.add_argument("--max-len", type=float, default=10.0, help="longest trim, s")
    ap.add_argument("--min-coverage", type=float, default=0.3, help="min share of the trim the object is on screen")
    ap.add_argument("--min-score", type=float, default=0.55)
    ap.add_argument("--min-margin", type=float, default=0.05, help="min lead of the winner over the runner-up")
    ap.add_argument("--spike-win", type=float, default=0.5,
                    help="the source must be on screen within this many s of the spike")
    ap.add_argument("--min-near", type=float, default=0.5,
                    help="the source's box near the spike must be >= this fraction of the biggest candidate's")
    ap.add_argument("--preview", action="store_true", help="also write preview.mp4 with the matched box drawn")
    ap.add_argument("--redo", action="store_true", help="label clips already in labels.csv again")
    return ap


def gather(paths):
    """[(clip path, tags)] from spot-check folders and/or video files."""
    out = []
    for p in paths:
        if os.path.isdir(p):
            tags = {r["clip"]: r.get("tags", "") for r in read_csv(os.path.join(p, "spotcheck.csv"))} \
                if os.path.exists(os.path.join(p, "spotcheck.csv")) else {}
            clips_dir = os.path.join(p, "clips") if os.path.isdir(os.path.join(p, "clips")) else p
            out += [(c, tags.get(os.path.basename(c), "")) for c in sorted(glob.glob(os.path.join(clips_dir, "*.mp4")))]
        else:
            out.append((p, ""))
    return out


def label_clip(a, clip, tags):
    """One clip through the four steps; returns its labels.csv row."""
    row = dict(clip=os.path.basename(clip), hfov=a.hfov)
    info = media.probe(clip)
    aud = media.first_stream(info, "audio")
    if aud is None or int(aud.get("channels") or 0) < 2:
        return dict(row, status="skipped", reason="no stereo audio")
    x = media.decode_audio(clip, 2, SR, float(info["format"]["duration"]) + 1)
    snd = follow(x, SR, a.fmin, a.fmax, a.spike_db, a.keep_db, a.max_gap, a.max_len, a.bg_pct, a.sig_db)
    if snd is None:
        return dict(row, status="no_sound", reason=f"nothing rises {a.spike_db} dB above the background")
    t0, t1 = snd["trim"]
    row.update(spike_s=r3(snd["spike_s"]), spike_db=r3(snd["spike_db"]), trim_start=r3(t0), trim_end=r3(t1))
    if a.tagger:
        from ..semantic import tag_clip
        top = tag_clip(x[int(t0 * SR):int(t1 * SR)].mean(1), SR)[0]
    else:
        top = parse_tags(tags)
    row["tags"] = format_tags(top)
    tracks, w, h = track_objects(a.yolo, clip, a.every)
    scored, allowed = score_tracks(snd, tracks, w, h, a.hfov, top, a.tag_min_p, a.spike_win, a.min_near)
    status, tid, d, margin = pick(scored, a.min_coverage, a.min_score, a.min_margin)
    if status != "labelled":
        return dict(row, status=status, reason=d)
    row.update(status=status, reason="", track_id=tid, score=r3(d["score"]), margin=r3(margin),
               coverage=r3(d["coverage"]), side_corr=r3(d["side"]), loudness_corr=r3(d["loudness"]),
               near=r3(d["near"]), **{"class": d["cls"]})
    stem = os.path.splitext(os.path.basename(clip))[0]
    meta = dict(source_clip=os.path.abspath(clip), spike_s=snd["spike_s"], spike_db=snd["spike_db"], trim=[t0, t1],
                bias_db=snd["bias_db"], tags=row["tags"], allowed_classes=allowed, track_id=tid, cls=d["cls"],
                score=d["score"], margin=margin, coverage=d["coverage"], side_corr=row["side_corr"],
                loudness_corr=row["loudness_corr"], hfov_deg=a.hfov, frame=[w, h],
                convention="DCASE: azimuth + = left, elevation + = up, 0/0 = camera axis; 100 ms frames",
                candidates=[dict(track_id=t, cls=dd["cls"], score=round(s, 3), coverage=r3(dd["coverage"]),
                                 side=r3(dd["side"]), loudness=r3(dd["loudness"]), near=r3(dd["near"]))
                            for s, t, dd in scored[:5]])
    rows = save(clip, os.path.join(a.out, stem), snd, tid, d, meta, a.preview)
    return dict(row, **summary(rows))


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.hfov is None:
        a.hfov = CAMERA_PROFILES[a.profile]["hfov"]
    os.makedirs(a.out, exist_ok=True)
    index = os.path.join(a.out, "labels.csv")
    done = set() if a.redo or not os.path.exists(index) else {r["clip"] for r in read_csv(index)}
    clips = [(c, t) for c, t in gather(a.clips) if os.path.basename(c) not in done]
    print(f"[label] {len(clips)} clips -> {a.out} (hfov {a.hfov:g} deg)")
    for clip, tags in clips:
        try:
            row = label_clip(a, clip, tags)
        except Exception as err:  # one bad clip must not stop a batch
            row = dict(clip=os.path.basename(clip), status="error", reason=str(err)[:300], hfov=a.hfov)
        append_csv(index, INDEX_COLS, [row])
        print(f"  {row['clip']}: {row['status']}"
              + (f" {row['class']} #{row['track_id']} az {row['azimuth_start']}..{row['azimuth_end']} deg, "
                 f"trim {row['trim_start']}-{row['trim_end']} s, score {row['score']} (margin {row['margin']})"
                 if row["status"] == "labelled" else f" ({row.get('reason', '')})"))


if __name__ == "__main__":
    sys.exit(main())