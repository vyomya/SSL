"""
inspect_video.py — run the SSL shortlisting pipeline on ONE video and show what it finds.

Uses the repo's own pipeline functions (frame matching -> motion, per-second IID,
pipeline.passes_shortlist_rule), so a clip shortlisted here is exactly what the full
pipeline would hand to train.py. On top of the yes/no it reports:
  * why every rejected window was rejected
  * foreground (moving-object) x position per frame pair -> candidate absolute target
    for localization_head, and whether it agrees with the louder audio side
  * a physics check: does the direction of point flow match the IID trend over the clip?
    (points flowing right — object moving right OR camera panning left — should make
    IID rise; this check is informational, it does not change the decision)

Usage (from repo root):
  python scripts/inspect_video.py ride.mp4 -o inspect_ride
  python scripts/inspect_video.py ride.mp4 -o inspect_ride --matcher both     # LoFTR + SuperGlue
  python scripts/inspect_video.py ride.mp4 -o inspect_ride --matcher orb      # quick CPU look, no torch weights

Output (laid out like SSL_DATA_ROOT, so `SSL_DATA_ROOT=inspect_ride python train.py` works on it):
  inspect_ride/video/<stem>.mp4           symlink to the input
  inspect_ride/audio/<stem>.wav           decoded audio (original channels / rate)
  inspect_ride/processed/<stem>/clip_*/   frames, matches, result.json (same format as pipeline.py)
  inspect_ride/shortlisted/index*.json    manifests in train.py format
  inspect_ride/report/index.html          open this: timeline, events, previews, reasons
  inspect_ride/report/windows.csv         one row per 5 s window, every number + reason
"""
import argparse
import csv
import html
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESIZE = (320, 240)  # matcher resolution used by run_loftr / run_superglue


# ----------------------------------------------------------------------------- helpers
def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr[-800:]}")
    return r.stdout


def pick_h264():
    """conda-forge ffmpeg ships without libx264 (GPL) but usually has libopenh264."""
    enc = sh(["ffmpeg", "-hide_banner", "-encoders"])
    if " libx264 " in enc:
        return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "24"]
    if " libopenh264 " in enc:
        return ["-c:v", "libopenh264", "-b:v", "2M"]
    print("      no H.264 encoder in this ffmpeg: previews use MPEG-4 part 2 (open them in VLC)")
    return ["-c:v", "mpeg4", "-q:v", "4"]


def probe(video):
    out = json.loads(sh(["ffprobe", "-v", "error", "-print_format", "json",
                         "-show_streams", "-show_format", str(video)]))
    a = [s for s in out["streams"] if s["codec_type"] == "audio"]
    v = [s for s in out["streams"] if s["codec_type"] == "video"]
    return dict(duration=float(out["format"]["duration"]),
                audio=a[0] if a else None, video=v[0] if v else None)


def stereo_audit(wav):
    import soundfile as sf
    x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    res = {"channels": int(x.shape[1]), "sample_rate": int(sr)}
    if x.shape[1] < 2:
        res["verdict"] = "MONO — IID needs stereo, nothing can be shortlisted"
        return res
    L, R = x[:, 0].astype(np.float64), x[:, 1].astype(np.float64)
    M, S = (L + R) / 2, (L - R) / 2
    side_mid = 10 * np.log10((S ** 2).mean() / ((M ** 2).mean() + 1e-20) + 1e-20)
    corr = float(np.corrcoef(L, R)[0, 1])
    res.update(side_to_mid_db=round(float(side_mid), 1), lr_corr=round(corr, 4))
    if side_mid < -40:
        res["verdict"] = "DUAL-MONO (L == R) — every window will be 'ambiguous'"
    elif side_mid < -25 or corr > 0.99:
        res["verdict"] = "near-mono — expect few shortlisted windows"
    else:
        res["verdict"] = "stereo"
    return res


def extract_all_frames(video, out_dir, interval):
    """One decode pass for the whole video (much faster than one ffmpeg call per window).
    Frame k is at t = k*interval s. Matchers resize to 320x240 anyway, so 640 px is plenty."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not any(out_dir.glob("*.jpg")):
        sh(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vf",
            f"fps=1/{interval},scale=640:-2", "-q:v", "3", "-start_number", "0",
            str(out_dir / "%05d.jpg")])
    return sorted(out_dir.glob("*.jpg"))


def link_window_frames(all_frames, frames_dir, start, clip_sec, interval):
    frames_dir.mkdir(parents=True, exist_ok=True)
    k0, n = int(round(start / interval)), int(round(clip_sec / interval))
    for i, src in enumerate(all_frames[k0:k0 + n]):
        dst = frames_dir / f"{i:05d}.jpg"
        if not dst.exists():
            shutil.copyfile(src, dst)
    return len(list(frames_dir.glob("*.jpg")))


# ----------------------------------------------------------------------------- ORB fallback
def run_orb(frames_dir, pairs_file, output_dir):
    """Quick CPU matcher writing LoFTR-format npz files so analyze_motion_loftr reads them.
    For a fast look only: labels for training should come from LoFTR / SuperGlue."""
    output_dir.mkdir(parents=True, exist_ok=True)
    orb = cv2.ORB_create(2000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    for line in open(pairs_file):
        if not line.strip():
            continue
        n0, n1 = line.split()
        ims = [cv2.resize(cv2.imread(str(frames_dir / n), cv2.IMREAD_GRAYSCALE), RESIZE) for n in (n0, n1)]
        (k0, d0), (k1, d1) = [orb.detectAndCompute(im, None) for im in ims]
        p0 = p1 = np.zeros((0, 2), np.float32)
        conf = np.zeros(0, np.float32)
        if d0 is not None and d1 is not None:
            m = [x for x in bf.match(d0, d1) if x.distance <= 64]
            p0 = np.float32([k0[x.queryIdx].pt for x in m]).reshape(-1, 2)
            p1 = np.float32([k1[x.trainIdx].pt for x in m]).reshape(-1, 2)
            conf = np.float32([1 - x.distance / 128 for x in m])
        np.savez(str(output_dir / f"{Path(n0).stem}_{Path(n1).stem}_matches_loftr.npz"),
                 keypoints0=p0, keypoints1=p1, confidence=conf, matcher=np.array("loftr"))


# ----------------------------------------------------------------------------- extra detections
def load_pairs(matches_dir, kind):
    """Yield (mkpts0, mkpts1) per frame pair, in pair order."""
    pat = "*_matches_loftr.npz" if kind == "loftr" else "*_matches.npz"
    for p in sorted(matches_dir.glob(pat)):
        d = np.load(p, allow_pickle=True)
        if kind == "loftr":
            keep = d["confidence"] >= 0.5
            yield p, d["keypoints0"][keep], d["keypoints1"][keep]
        else:
            v = d["matches"] != -1
            yield p, d["keypoints0"][v], d["keypoints1"][d["matches"][v]]


def foreground_track(matches_dir, kind):
    """Per pair: RANSAC homography (same settings as utils) -> outliers = foreground.
    Returns mean foreground x per pair in [-1, 1] (-1 left edge) and points for drawing."""
    xs, pts = [], []
    for _, k0, k1 in load_pairs(matches_dir, kind):
        if len(k0) < 8:
            xs.append(np.nan); pts.append(None); continue
        H, mask = cv2.findHomography(k0, k1, cv2.RANSAC, 3.0, confidence=0.999, maxIters=2000)
        if H is None:
            xs.append(np.nan); pts.append(None); continue
        inl = mask.ravel().astype(bool)
        out = ~inl
        xs.append(float(k1[out, 0].mean() / RESIZE[0] * 2 - 1) if out.sum() >= 10 else np.nan)
        pts.append((k1[inl], k1[out]))
    return xs, pts


def iid_slope(audio):
    v = np.asarray(audio.get("iid_per_second") or [], float)
    x = np.asarray(audio.get("active_seconds", np.arange(len(v))), float)
    return float(np.polyfit(x, v, 1)[0]) if len(v) >= 3 and np.ptp(x) > 0 else np.nan


def physics_check(motion, slope, thr=1.0, flat=0.3):
    """Point flow right (object right, or camera panning left) => IID should rise."""
    if motion is None or not np.isfinite(slope):
        return "n/a"
    of, cf = motion.get("object_net_flow"), motion.get("camera_net_flow")
    flow = of if (of is not None and abs(of) > thr) else (cf if (cf is not None and abs(cf) > thr) else None)
    if flow is None:
        return "no motion"
    if abs(slope) < flat:
        return "IID flat"
    return "agree" if np.sign(flow) == np.sign(slope) else "disagree"


def why(motion, audio):
    """Mirror of pipeline.passes_shortlist_rule that returns the reason."""
    if motion is None:
        return "no motion estimate (too few matches)"
    if audio is None:
        return "no audio stats"
    if audio.get("ego_suppressed") and audio.get("num_active_windows", 0) < 2:
        return "no external sound above bike/background (< 2 s)"
    if audio.get("dominant_side") == "ambiguous":
        return "audio ambiguous (|mean IID| < 1 dB or < 2 active s)"
    if audio.get("iid_consistency", 0.0) < 0.6:
        return f"IID side inconsistent ({audio['iid_consistency']:.2f} < 0.6)"
    a = audio["dominant_side"]
    if motion.get("mean_confidence", 0.0) < 0.5:
        return "low match confidence"
    if motion.get("total_matches", 0) < 50:
        return f"too few matches ({motion.get('total_matches', 0)} < 50)"
    cf, of = motion.get("camera_net_flow"), motion.get("object_net_flow")
    cs, os_ = motion.get("camera_world_side"), motion.get("object_world_side")
    hc = cs is not None and cf is not None and abs(cf) > 1.0
    ho = os_ is not None and of is not None and abs(of) > 1.0
    ir, ni, no = motion.get("inlier_ratio", 0), motion.get("num_inliers", 0), motion.get("num_outliers", 0)
    if not hc and not ho:
        return "no motion > 1 px"
    if hc and not ho:
        if ir < 0.5 or ni < 50:
            return "camera-only: weak background fit"
        return f"camera-only: camera {cs} {'==' if cs == a else '!='} audio {a}"
    if ho and not hc:
        if no < 30:
            return "object-only: < 30 foreground matches"
        return f"object-only: object {os_} {'==' if os_ == a else '!='} audio {a}"
    if cs == os_ == a:
        return f"camera, object and audio all {a}"
    if cs == a and os_ != a:
        return f"camera==audio, object differs: inlier {ir:.2f} {'>' if ir > 0.75 else '<='} 0.75"
    if os_ == a and cs != a:
        return "object==audio, camera differs: foreground share / strength check"
    return f"neither camera ({cs}) nor object ({os_}) matches audio ({a})"


# ----------------------------------------------------------------------------- plots
def plot_timeline(rows, kinds, out_png, duration):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array([r["start"] + r["dur"] / 2 for r in rows])
    fig, ax = plt.subplots(4, 1, figsize=(15, 8.5), sharex=True)
    iid = np.array([r["mean_iid_db"] for r in rows], float)
    ax[0].bar(t, iid, width=1.6, color=["#2f80ed" if v > 0 else "#eb5757" for v in iid])
    raw = np.array([r.get("raw_mean_iid_db", np.nan) for r in rows], float)
    if np.isfinite(raw).any() and not np.allclose(np.nan_to_num(raw), np.nan_to_num(iid)):
        ax[0].plot(t, raw, "_", ms=14, mew=2, color="#333", label="raw (incl. bike noise)")
        ax[0].legend(fontsize=7, loc="upper right")
    ax[0].axhline(0, color="#888", lw=0.6)
    for y in (-1, 1):
        ax[0].axhline(y, color="#bbb", lw=0.6, ls="--")
    ax[0].set_ylabel("mean IID dB\n(+ = right)")
    ax[1].plot(t, [r["iid_slope"] for r in rows], "o-", ms=3, lw=0.8, color="#555")
    ax[1].axhline(0, color="#888", lw=0.6); ax[1].set_ylabel("IID slope\ndB/s")
    colors = {"loftr": "#16a085", "superglue": "#8e44ad"}
    for k in kinds:
        ax[2].plot(t, [r.get(f"{k}_camera_flow") for r in rows], "-", lw=1, color=colors[k], label=f"{k} camera")
        ax[2].plot(t, [r.get(f"{k}_object_flow") for r in rows], ":", lw=1.2, color=colors[k], label=f"{k} object")
        ax[3].plot(t, [r.get(f"{k}_object_x") for r in rows], "o", ms=3, color=colors[k], label=f"{k} foreground x")
    ax[2].axhline(0, color="#888", lw=0.6); ax[2].set_ylabel("point flow px\n(+ = right)"); ax[2].legend(fontsize=7, ncol=4)
    ax[3].set_ylim(-1.05, 1.05); ax[3].axhline(0, color="#888", lw=0.6)
    ax[3].set_ylabel("foreground x\n(-1 left, +1 right)"); ax[3].set_xlabel("time (s)"); ax[3].legend(fontsize=7)
    for r in rows:
        for j, k in enumerate(kinds):
            if r.get(f"{k}_pass"):
                for a in ax:
                    a.axvspan(r["start"], r["start"] + r["dur"], color=colors[k], alpha=0.08, lw=0)
    ax[0].set_xlim(0, duration)
    fig.suptitle("Shaded = window shortlisted (" + ", ".join(kinds) + ")", fontsize=10)
    fig.savefig(out_png, dpi=85, bbox_inches="tight"); plt.close(fig)


def contact_sheet(clip_dir, row, kind, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frames = sorted((clip_dir / "frames").glob("*.jpg"))
    _, pts = foreground_track(clip_dir / "matches", kind)
    n = len(frames)
    fig = plt.figure(figsize=(3.1 * n, 4.8))
    gs = fig.add_gridspec(2, n, height_ratios=[1.5, 1], hspace=0.35)
    for i, f in enumerate(frames):
        im = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        sx, sy = im.shape[1] / RESIZE[0], im.shape[0] / RESIZE[1]
        a = fig.add_subplot(gs[0, i]); a.imshow(im); a.set_axis_off()
        a.set_title(f"t = {row['start'] + i:.0f} s", fontsize=8)
        if i >= 1 and i - 1 < len(pts) and pts[i - 1] is not None:   # matches of pair (i-1 -> i), drawn on frame i
            inl, out = pts[i - 1]
            a.scatter(inl[:, 0] * sx, inl[:, 1] * sy, s=3, c="#27ae60", alpha=0.5)
            a.scatter(out[:, 0] * sx, out[:, 1] * sy, s=6, c="#eb5757")
    a = fig.add_subplot(gs[1, :])
    iid = row["iid_per_second"]
    xs_ = np.asarray(row.get("active_seconds") or np.arange(len(iid)), float)
    a.bar(xs_ + row["start"] + 0.5, iid, width=0.8,
          color=["#2f80ed" if v > 0 else "#eb5757" for v in iid])
    a.axhline(0, color="#888", lw=0.6); a.set_xlim(row["start"], row["start"] + row["dur"])
    a.set_ylabel("IID dB per s\n(external only)" if row.get("active_seconds") is not None else "IID dB per s")
    a.set_xlabel("time (s)")
    fig.suptitle(f"{row['clip']}  [{kind}]  {row.get(kind + '_reason', '')}   "
                 f"green = background (camera) matches, red = foreground (object) matches", fontsize=9)
    fig.savefig(out_png, dpi=80, bbox_inches="tight"); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--matcher", choices=["loftr", "superglue", "both", "orb"], default="loftr")
    ap.add_argument("--clip-sec", type=int, default=5)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--frame-interval", type=int, default=1)
    ap.add_argument("--force-cpu", action="store_true")
    ap.add_argument("--max-windows", type=int, default=0, help="stop after N windows (quick test)")
    ap.add_argument("--resume", action="store_true", help="reuse result.json of finished windows")
    ap.add_argument("--no-clips", action="store_true", help="skip preview mp4 export")
    ap.add_argument("--no-ego-suppress", action="store_true",
                    help="use the original IID (includes the bike's own engine/wind noise)")
    ap.add_argument("--ego-margin-db", type=float, default=6.0,
                    help="a bin must be this far above the rolling bike/background floor")
    ap.add_argument("--ego-fmin", type=float, default=300.0)
    ap.add_argument("--ego-fmax", type=float, default=8000.0)
    ap.add_argument("--iid-deadzone", type=float, default=1.0,help="|mean IID| below this (dB) = ambiguous. Close-spaced action-cam mics need ~0.3-0.5")
    args = ap.parse_args()

    from pipeline import passes_shortlist_rule, write_json_atomic
    from utils import (generate_frame_pairs, run_loftr, run_superglue,
                       analyze_motion_loftr, analyze_motion_superglue, compute_audio_stats_segment,
                       compute_audio_stats_segment_ego)
    from config import SUPERGLUE_SCRIPT

    video = Path(args.video).resolve()
    stem = video.stem
    root = Path(args.out).resolve()
    for d in ("video", "audio", "processed", "shortlisted", "report/sheets", "report/clips", "_frames"):
        (root / d).mkdir(parents=True, exist_ok=True)
    vlink = root / "video" / video.name
    if not vlink.exists():
        os.symlink(video, vlink)

    info = probe(video)
    if info["audio"] is None:
        sys.exit("video has no audio track")
    wav = root / "audio" / f"{stem}.wav"
    if not wav.exists():
        print("[1/4] decoding audio ...")
        sh(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-map", "0:a:0", "-c:a", "pcm_s16le", str(wav)])
    audit = stereo_audit(wav)
    print(f"      audio: {audit}")
    if audit["channels"] < 2:
        sys.exit("mono audio — the IID rule cannot shortlist anything from this video")

    print("[2/4] extracting frames (one pass) ...")
    all_frames = extract_all_frames(video, root / "_frames" / stem, args.frame_interval)

    kinds = {"loftr": ["loftr"], "superglue": ["superglue"], "both": ["loftr", "superglue"], "orb": ["loftr"]}[args.matcher]
    duration = info["duration"]
    starts = list(range(0, int(duration - args.clip_sec) + 1, args.stride))
    if args.max_windows:
        starts = starts[:args.max_windows]
    print(f"[3/4] {len(starts)} windows of {args.clip_sec} s (stride {args.stride} s), matcher: {args.matcher}")

    def audio_stats(start):
        raw = compute_audio_stats_segment(wav, start_sec=start, duration_sec=args.clip_sec)
        if args.no_ego_suppress:
            return raw, raw
        ego = compute_audio_stats_segment_ego(wav, start, args.clip_sec, margin_db=args.ego_margin_db,
                                              fmin=args.ego_fmin, fmax=args.ego_fmax, deadzone_db=args.iid_deadzone)
        return ego, raw

    rows, manifests = [], {k: [] for k in kinds}
    for wi, start in enumerate(starts):
        end = start + args.clip_sec
        clip = f"clip_{start:04d}_{end:04d}"
        cdir = root / "processed" / stem / clip
        rpath = cdir / "result.json"
        row = dict(clip=clip, start=start, dur=args.clip_sec)
        try:
            if args.resume and rpath.exists():
                result = json.load(open(rpath))
                result["audio_spatial"], result["audio_spatial_raw"] = audio_stats(start)   # cheap: redo audio
                write_json_atomic(rpath, result)
            else:
                link_window_frames(all_frames, cdir / "frames", start, args.clip_sec, args.frame_interval)
                generate_frame_pairs(cdir / "frames", cdir / "pairs.txt")
                result = {"sample": clip, "video_path": str(video), "audio_path": str(wav),
                          "start_sec": start, "end_sec": end, "motion_source": args.matcher}
                if args.matcher == "orb":
                    run_orb(cdir / "frames", cdir / "pairs.txt", cdir / "matches")
                    result["visual_motion_loftr"] = analyze_motion_loftr(cdir / "matches")
                if args.matcher in ("loftr", "both"):
                    run_loftr(cdir / "frames", cdir / "pairs.txt", cdir / "matches", force_cpu=args.force_cpu)
                    result["visual_motion_loftr"] = analyze_motion_loftr(cdir / "matches")
                if args.matcher in ("superglue", "both"):
                    run_superglue(cdir / "frames", cdir / "pairs.txt", cdir / "matches",
                                  SUPERGLUE_SCRIPT, args.force_cpu)
                    result["visual_motion"] = analyze_motion_superglue(cdir / "matches")
                result["audio_spatial"], result["audio_spatial_raw"] = audio_stats(start)
                write_json_atomic(rpath, result)

            audio = result["audio_spatial"]
            row.update(mean_iid_db=audio["mean_iid_db"], audio_side=audio["dominant_side"],
                       iid_consistency=audio["iid_consistency"], active_s=audio["num_active_windows"],
                       iid_per_second=audio["iid_per_second"], iid_slope=iid_slope(audio),
                       active_seconds=audio.get("active_seconds"),
                       raw_mean_iid_db=result["audio_spatial_raw"]["mean_iid_db"],
                       raw_side=result["audio_spatial_raw"]["dominant_side"])
            for k in kinds:
                m = result.get("visual_motion_loftr" if k == "loftr" else "visual_motion")
                ok = bool(passes_shortlist_rule(m, audio))
                row[f"{k}_raw_pass"] = bool(passes_shortlist_rule(m, result["audio_spatial_raw"]))
                xs, _ = foreground_track(cdir / "matches", k)
                ox = float(np.nanmean(xs)) if np.isfinite(xs).any() else np.nan
                row.update({
                    f"{k}_pass": ok, f"{k}_reason": why(m, audio),
                    f"{k}_camera_side": (m or {}).get("camera_world_side"),
                    f"{k}_camera_flow": (m or {}).get("camera_net_flow"),
                    f"{k}_object_side": (m or {}).get("object_world_side"),
                    f"{k}_object_flow": (m or {}).get("object_net_flow"),
                    f"{k}_inlier_ratio": (m or {}).get("inlier_ratio"),
                    f"{k}_matches": (m or {}).get("total_matches"),
                    f"{k}_object_x": ox,
                    f"{k}_object_x_per_pair": [None if not np.isfinite(v) else round(v, 3) for v in xs],
                    f"{k}_loc_agree": ("n/a" if not np.isfinite(ox) or abs(audio["mean_iid_db"]) < 1 else
                                       "agree" if np.sign(ox) == np.sign(audio["mean_iid_db"]) else "disagree"),
                    f"{k}_physics": physics_check(m, row["iid_slope"]),
                })
                if ok:
                    manifests[k].append({"video_id": stem, "clip_id": clip, "video_path": str(video),
                                         "audio_path": str(wav), "start_sec": start, "end_sec": end})
        except Exception as e:
            row.update(error=str(e)[:200], mean_iid_db=np.nan, iid_slope=np.nan, iid_per_second=[])
            for k in kinds:
                row[f"{k}_pass"], row[f"{k}_reason"] = False, f"error: {str(e)[:80]}"
        rows.append(row)
        flags = " ".join(f"{k}:{'PASS' if row.get(k + '_pass') else '-'}" for k in kinds)
        print(f"  [{wi + 1:3d}/{len(starts)}] {clip}  IID {row['mean_iid_db']:+6.2f} dB  {flags}  "
              f"{row.get(kinds[0] + '_reason', '')}")

    # manifests in train.py format
    names = {"loftr": "index_loftr.json", "superglue": "index.json"}
    for k in kinds:
        write_json_atomic(root / "shortlisted" / names[k], manifests[k])

    print("[4/4] report ...")
    rep = root / "report"
    cols = ["clip", "start", "mean_iid_db", "audio_side", "iid_consistency", "active_s", "iid_slope",
            "raw_mean_iid_db", "raw_side"]
    for k in kinds:
        cols += [f"{k}_{c}" for c in ("pass", "raw_pass", "reason", "camera_side", "camera_flow", "object_side",
                                      "object_flow", "inlier_ratio", "matches", "object_x", "loc_agree", "physics")]
    cols.append("error")
    with open(rep / "windows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(v, 3) if isinstance(v, float) and np.isfinite(v) else
                            "" if isinstance(v, float) else v) for c, v in r.items()})
    plot_timeline(rows, kinds, rep / "timeline.png", duration if not args.max_windows else
                  starts[-1] + args.clip_sec)

    # group overlapping shortlisted windows into events (primary matcher)
    k0 = kinds[0]
    events, cur = [], None
    for r in rows:
        if r.get(f"{k0}_pass"):
            if cur and r["start"] <= cur["end"]:
                cur["end"] = r["start"] + r["dur"]; cur["rows"].append(r)
            else:
                cur = {"start": r["start"], "end": r["start"] + r["dur"], "rows": [r]}
                events.append(cur)
    cards = []
    vcodec = None if args.no_clips else pick_h264()
    for i, ev in enumerate(events):
        best = max(ev["rows"], key=lambda r: abs(r["mean_iid_db"]))
        sheet = rep / "sheets" / f"event{i:02d}_{best['clip']}.png"
        contact_sheet(root / "processed" / stem / best["clip"], best, k0, sheet)
        clip_html = ""
        if not args.no_clips:
            cp = rep / "clips" / f"event{i:02d}.mp4"
            sh(["ffmpeg", "-y", "-v", "error", "-ss", str(ev["start"]), "-i", str(video),
                "-t", str(ev["end"] - ev["start"]), "-vf", "scale=-2:480", *vcodec,
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(cp)])
            clip_html = f'<video src="clips/{cp.name}" controls preload="none" width="520"></video>'
        tbl = "".join(
            f"<tr><td>{r['clip']}</td><td>{r['mean_iid_db']:+.2f}</td><td>{r['audio_side']}</td>"
            f"<td>{r.get(k0 + '_camera_side')}</td><td>{r.get(k0 + '_object_side')}</td>"
            f"<td>{'' if not np.isfinite(r.get(k0 + '_object_x', np.nan)) else round(r[k0 + '_object_x'], 2)}</td>"
            f"<td>{r.get(k0 + '_loc_agree')}</td><td>{r.get(k0 + '_physics')}</td>"
            f"<td>{html.escape(r.get(k0 + '_reason', ''))}</td></tr>" for r in ev["rows"])
        cards.append(f"<section><h3>Event {i} · {ev['start']}–{ev['end']} s · {len(ev['rows'])} window(s)</h3>"
                     f"{clip_html}<img src='sheets/{sheet.name}' width='100%'>"
                     f"<table><tr><th>window</th><th>IID dB</th><th>audio</th><th>camera</th><th>object</th>"
                     f"<th>fg x</th><th>loc check</th><th>physics</th><th>rule</th></tr>{tbl}</table></section>")

    import re
    def reason_key(r, k):
        if r.get(f"{k}_pass"):
            return "PASS — " + re.sub(r"\s*\(.*?\)|\d+\.\d+", "", r.get(f"{k}_reason", ""))
        s = r.get(f"{k}_reason", "")
        return "error" if s.startswith("error") else re.sub(r"\s*\(.*?\)|\s*[<>=]+\s*0\.\d+|\d+\.\d+", "", s)
    reasons = {k: Counter(reason_key(r, k) for r in rows) for k in kinds}
    def stat(k, key, val):
        sel = [r for r in rows if r.get(f"{k}_pass")]
        return sum(r.get(f"{k}_{key}") == val for r in sel), len(sel)
    ext = np.array([abs(r["mean_iid_db"]) for r in rows if (r.get("active_s") or 0) >= 2 and np.isfinite(r.get("mean_iid_db", np.nan))])
    ext_line = ("no window had >= 2 s of external sound" if not len(ext) else
                f"{len(ext)} windows had >= 2 s of external sound; their |mean IID| "
                f"p25/p50/p75/p90 = " + " / ".join(f"{v:.2f}" for v in np.percentile(ext, [25, 50, 75, 90]))
                + f" dB (dead zone {args.iid_deadzone} dB)")
    print("      " + ext_line)
    summary_rows = ""
    for k in kinds:
        n = sum(bool(r.get(f"{k}_pass")) for r in rows)
        la, tot = stat(k, "loc_agree", "agree")
        ph, _ = stat(k, "physics", "agree")
        nraw = sum(bool(r.get(f"{k}_raw_pass")) for r in rows)
        nboth = sum(bool(r.get(f"{k}_raw_pass")) and not r.get(f"{k}_pass") for r in rows)
        summary_rows += (f"<tr><td>{k}{' (ORB stand-in)' if args.matcher == 'orb' else ''}</td><td>{n} / {len(rows)}</td>"
                         f"<td>{nraw} ({nboth} dropped as bike/background)</td>"
                         f"<td>{la} / {tot}</td><td>{ph} / {tot}</td></tr>")
        print(f"      {k}: {n}/{len(rows)} windows shortlisted ({len(events) if k == k0 else '-'} events); "
              f"of those, fg-x agrees with audio side in {la}, flow agrees with IID trend in {ph}; "
              f"raw IID would give {nraw} ({nboth} of them only from bike/background noise)")
    reason_html = "".join(
        f"<h4>{k}</h4><table>" + "".join(f"<tr><td>{html.escape(rs)}</td><td>{c}</td></tr>"
                                         for rs, c in reasons[k].most_common()) + "</table>" for k in kinds)
    page = f"""<!doctype html><meta charset="utf-8"><title>SSL inspect — {html.escape(stem)}</title>
<style>body{{font:14px system-ui;max-width:1250px;margin:2em auto;padding:0 1em}}table{{border-collapse:collapse;margin:.5em 0}}
td,th{{border:1px solid #ddd;padding:3px 8px;font-size:13px}}section{{border-left:5px solid #16a085;padding:.3em 1em;margin:2em 0}}
pre{{background:#f6f6f6;padding:.8em}}</style>
<h1>SSL shortlist inspection — {html.escape(video.name)}</h1>
<pre>{html.escape(json.dumps({"duration_s": round(duration, 1), "audio": audit, "matcher": args.matcher,
                          "windows": len(rows), "clip_sec": args.clip_sec, "stride": args.stride,
                          "ego_suppression": None if args.no_ego_suppress else
                          {"margin_db": args.ego_margin_db, "band_hz": [args.ego_fmin, args.ego_fmax]}}, indent=2))}</pre>
<table><tr><th>matcher</th><th>shortlisted windows</th><th>with raw IID (no suppression)</th><th>fg-x side == audio side</th><th>flow dir == IID trend</th></tr>{summary_rows}</table>
<p><b>fg-x side == audio side</b>: the moving foreground sits on the louder side (what a localization_head target needs).
<b>flow dir == IID trend</b>: rightward point flow came with rising IID (physically consistent motion label).
Both are informational; the shortlist decision is <code>pipeline.passes_shortlist_rule</code> unchanged.</p>
<p><b>External-sound IID spread:</b> {html.escape(ext_line)}</p>
<img src="timeline.png" width="100%">
<h2>Shortlisted events ({k0})</h2>{''.join(cards) or '<p>None.</p>'}
<h2>Why windows were rejected</h2>{reason_html}
<p>Every number per window: <a href="windows.csv">windows.csv</a></p>"""
    (rep / "index.html").write_text(page)
    shutil.rmtree(root / "_frames", ignore_errors=True)
    print(f"      open {rep / 'index.html'}")


if __name__ == "__main__":
    main()