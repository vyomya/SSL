"""Window inspection: run the window labeller on ONE video and explain every decision.

Uses the same matchers, motion analysis and shortlist rule as the VGGSound pipeline, so a window shortlisted here is
exactly what training would get. On top of the yes/no it reports:
  * why every rejected window was rejected
  * the foreground (moving-object) x position per frame pair -> a candidate absolute target for localization_head,
    and whether it agrees with the louder audio side
  * a physics check: does the direction of point flow match the IID trend over the window? (points flowing right -
    object moving right OR camera panning left - should make IID rise; informational only)
By default the IID ignores the recording vehicle's own steady noise (see soundloc.iid).

Output (laid out like SSL_DATA_ROOT, so `SSL_DATA_ROOT=<out> python -m soundloc.train` works on it):
  <out>/video/<stem>.mp4           symlink to the input
  <out>/audio/<stem>.wav           decoded audio (original channels / rate)
  <out>/processed/<stem>/clip_*/   frames, matches, result.json
  <out>/shortlisted/index*.json    manifests in training format
  <out>/report/index.html          timeline, events, previews, reasons
  <out>/report/windows.csv         one row per window, every number + reason
"""
import csv
import html
import json
import os
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from . import media
from .iid import compute_audio_stats_segment, compute_audio_stats_segment_ego
from .matching import RESIZE, copy_window_frames, extract_all_frames
from .motion import foreground_track
from .persist import csv_cell, write_json_atomic
from .plotting import pyplot
from .stereo import stereo_audit
from .windows import MATCHERS, clip_name, manifest_entry, match_window, shortlist_decision, window_starts

KIND_KEY = {"loftr": "visual_motion_loftr", "superglue": "visual_motion"}
MATCHER_KINDS = {"loftr": ["loftr"], "superglue": ["superglue"], "both": ["loftr", "superglue"], "orb": ["loftr"]}
WINDOW_COLS = ["clip", "start", "mean_iid_db", "audio_side", "iid_consistency", "active_s", "iid_slope",
               "raw_mean_iid_db", "raw_side"]
KIND_COLS = ("pass", "raw_pass", "reason", "camera_side", "camera_flow", "object_side", "object_flow", "inlier_ratio",
             "matches", "object_x", "loc_agree", "physics")


def add_args(ap):
    ap.add_argument("video")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--matcher", choices=list(MATCHER_KINDS), default="loftr",
                    help="orb = quick CPU look, no torch weights")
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
    ap.add_argument("--iid-deadzone", type=float, default=1.0,
                    help="|mean IID| below this (dB) = ambiguous. Close-spaced action-cam mics need ~0.3-0.5")


# ----------------------------------------------------------------------------- per-window extras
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


def kind_row(kind, motion, audio, raw_audio, slope, matches_dir):
    """Columns <kind>_* of one window: the decision, its reason, the motion numbers and the two informational checks."""
    ok, reason = shortlist_decision(motion, audio)
    xs, _ = foreground_track(matches_dir, kind)
    ox = float(np.nanmean(xs)) if np.isfinite(xs).any() else np.nan
    m = motion or {}
    if not np.isfinite(ox) or abs(audio["mean_iid_db"]) < 1:
        loc = "n/a"
    else:
        loc = "agree" if np.sign(ox) == np.sign(audio["mean_iid_db"]) else "disagree"
    cols = {"pass": bool(ok), "raw_pass": bool(shortlist_decision(motion, raw_audio)[0]), "reason": reason,
            "camera_side": m.get("camera_world_side"), "camera_flow": m.get("camera_net_flow"),
            "object_side": m.get("object_world_side"), "object_flow": m.get("object_net_flow"),
            "inlier_ratio": m.get("inlier_ratio"), "matches": m.get("total_matches"), "object_x": ox,
            "object_x_per_pair": [None if not np.isfinite(v) else round(v, 3) for v in xs],
            "loc_agree": loc, "physics": physics_check(motion, slope)}
    return {f"{kind}_{k}": v for k, v in cols.items()}


# ----------------------------------------------------------------------------- run
def inspect(a):
    video = Path(a.video).resolve()
    stem = video.stem
    root = Path(a.out).resolve()
    for d in ("video", "audio", "processed", "shortlisted", "report/sheets", "report/clips", "_frames"):
        (root / d).mkdir(parents=True, exist_ok=True)
    if not (root / "video" / video.name).exists():
        os.symlink(video, root / "video" / video.name)

    info = media.probe(video)
    if media.first_stream(info, "audio") is None:
        sys.exit("video has no audio track")
    wav = root / "audio" / f"{stem}.wav"
    if not wav.exists():
        print("[1/4] decoding audio ...")
        media.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-map", "0:a:0", "-c:a", "pcm_s16le", wav])
    import soundfile as sf
    x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    audit = stereo_audit(x, sr)
    audit.pop("_per_s_side_mid", None)
    print(f"      audio: {audit}")
    if audit["channels"] < 2:
        sys.exit("mono audio — the IID rule cannot shortlist anything from this video")

    print("[2/4] extracting frames (one pass) ...")
    all_frames = extract_all_frames(video, root / "_frames" / stem, a.frame_interval)
    kinds = MATCHER_KINDS[a.matcher]
    matchers = ["orb"] if a.matcher == "orb" else kinds
    duration = float(info["format"]["duration"])
    starts = window_starts(duration, a.clip_sec, a.stride)[:a.max_windows or None]
    print(f"[3/4] {len(starts)} windows of {a.clip_sec} s (stride {a.stride} s), matcher: {a.matcher}")

    def audio_stats(start):
        raw = compute_audio_stats_segment(wav, start_sec=start, duration_sec=a.clip_sec)
        if a.no_ego_suppress:
            return raw, raw
        return compute_audio_stats_segment_ego(wav, start, a.clip_sec, margin_db=a.ego_margin_db, fmin=a.ego_fmin,
                                               fmax=a.ego_fmax, deadzone_db=a.iid_deadzone), raw

    rows, manifests = [], {k: [] for k in kinds}
    for wi, start in enumerate(starts):
        end = start + a.clip_sec
        clip = clip_name(start, end)
        cdir = root / "processed" / stem / clip
        rpath = cdir / "result.json"
        row = dict(clip=clip, start=start, dur=a.clip_sec)
        try:
            if a.resume and rpath.exists():
                result = json.load(open(rpath))
            else:
                copy_window_frames(all_frames, cdir / "frames", start, a.clip_sec, a.frame_interval)
                result = {"sample": clip, "video_path": str(video), "audio_path": str(wav), "start_sec": start,
                          "end_sec": end, "motion_source": a.matcher,
                          **match_window(cdir, matchers, a.force_cpu)}
            result["audio_spatial"], result["audio_spatial_raw"] = audio_stats(start)  # cheap: always redone
            write_json_atomic(rpath, result)

            audio, raw = result["audio_spatial"], result["audio_spatial_raw"]
            row.update(mean_iid_db=audio["mean_iid_db"], audio_side=audio["dominant_side"],
                       iid_consistency=audio["iid_consistency"], active_s=audio["num_active_windows"],
                       iid_per_second=audio["iid_per_second"], iid_slope=iid_slope(audio),
                       active_seconds=audio.get("active_seconds"), raw_mean_iid_db=raw["mean_iid_db"],
                       raw_side=raw["dominant_side"])
            for k in kinds:
                row.update(kind_row(k, result.get(KIND_KEY[k]), audio, raw, row["iid_slope"], cdir / "matches"))
                if row[f"{k}_pass"]:
                    manifests[k].append(manifest_entry(stem, clip, video, wav, start, end))
        except Exception as e:
            row.update(error=str(e)[:200], mean_iid_db=np.nan, iid_slope=np.nan, iid_per_second=[])
            for k in kinds:
                row[f"{k}_pass"], row[f"{k}_reason"] = False, f"error: {str(e)[:80]}"
        rows.append(row)
        flags = " ".join(f"{k}:{'PASS' if row.get(k + '_pass') else '-'}" for k in kinds)
        print(f"  [{wi + 1:3d}/{len(starts)}] {clip}  IID {row['mean_iid_db']:+6.2f} dB  {flags}  "
              f"{row.get(kinds[0] + '_reason', '')}")

    for k in kinds:
        write_json_atomic(root / "shortlisted" / MATCHERS[k][1], manifests[k])

    print("[4/4] report ...")
    report(a, root, stem, video, rows, kinds, duration if not a.max_windows else starts[-1] + a.clip_sec, audit)
    shutil.rmtree(root / "_frames", ignore_errors=True)
    print(f"      open {root / 'report' / 'index.html'}")


# ----------------------------------------------------------------------------- report

def plot_timeline(rows, kinds, out_png, duration):
    plt = pyplot()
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
        for k in kinds:
            if r.get(f"{k}_pass"):
                for x in ax:
                    x.axvspan(r["start"], r["start"] + r["dur"], color=colors[k], alpha=0.08, lw=0)
    ax[0].set_xlim(0, duration)
    fig.suptitle("Shaded = window shortlisted (" + ", ".join(kinds) + ")", fontsize=10)
    fig.savefig(out_png, dpi=85, bbox_inches="tight"); plt.close(fig)


def contact_sheet(clip_dir, row, kind, out_png):
    plt = pyplot()
    frames = sorted((clip_dir / "frames").glob("*.jpg"))
    _, pts = foreground_track(clip_dir / "matches", kind)
    n = len(frames)
    fig = plt.figure(figsize=(3.1 * n, 4.8))
    gs = fig.add_gridspec(2, n, height_ratios=[1.5, 1], hspace=0.35)
    for i, f in enumerate(frames):
        im = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        sx, sy = im.shape[1] / RESIZE[0], im.shape[0] / RESIZE[1]
        ax = fig.add_subplot(gs[0, i]); ax.imshow(im); ax.set_axis_off()
        ax.set_title(f"t = {row['start'] + i:.0f} s", fontsize=8)
        if i >= 1 and i - 1 < len(pts) and pts[i - 1] is not None:  # matches of pair (i-1 -> i), drawn on frame i
            inl, out = pts[i - 1]
            ax.scatter(inl[:, 0] * sx, inl[:, 1] * sy, s=3, c="#27ae60", alpha=0.5)
            ax.scatter(out[:, 0] * sx, out[:, 1] * sy, s=6, c="#eb5757")
    ax = fig.add_subplot(gs[1, :])
    iid = row["iid_per_second"]
    xs = np.asarray(row.get("active_seconds") or np.arange(len(iid)), float)
    ax.bar(xs + row["start"] + 0.5, iid, width=0.8, color=["#2f80ed" if v > 0 else "#eb5757" for v in iid])
    ax.axhline(0, color="#888", lw=0.6); ax.set_xlim(row["start"], row["start"] + row["dur"])
    ax.set_ylabel("IID dB per s\n(external only)" if row.get("active_seconds") is not None else "IID dB per s")
    ax.set_xlabel("time (s)")
    fig.suptitle(f"{row['clip']}  [{kind}]  {row.get(kind + '_reason', '')}   "
                 f"green = background (camera) matches, red = foreground (object) matches", fontsize=9)
    fig.savefig(out_png, dpi=80, bbox_inches="tight"); plt.close(fig)


def _events(rows, kind):
    """Group overlapping shortlisted windows into events."""
    events, cur = [], None
    for r in rows:
        if r.get(f"{kind}_pass"):
            if cur and r["start"] <= cur["end"]:
                cur["end"] = r["start"] + r["dur"]
                cur["rows"].append(r)
            else:
                cur = {"start": r["start"], "end": r["start"] + r["dur"], "rows": [r]}
                events.append(cur)
    return events


def _reason_key(r, k):
    """Reason without its numbers, so reasons can be counted."""
    s = r.get(f"{k}_reason", "")
    if r.get(f"{k}_pass"):
        return "PASS — " + re.sub(r"\s*\(.*?\)|\d+\.\d+", "", s)
    return "error" if s.startswith("error") else re.sub(r"\s*\(.*?\)|\s*[<>=]+\s*0\.\d+|\d+\.\d+", "", s)


def report(a, root, stem, video, rows, kinds, duration, audit):
    rep = root / "report"
    cols = WINDOW_COLS + [f"{k}_{c}" for k in kinds for c in KIND_COLS] + ["error"]
    with open(rep / "windows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: csv_cell(v) for c, v in r.items()})
    plot_timeline(rows, kinds, rep / "timeline.png", duration)

    k0 = kinds[0]
    events = _events(rows, k0)
    vcodec = None if a.no_clips else media.h264_args(24)
    cards = []
    for i, ev in enumerate(events):
        best = max(ev["rows"], key=lambda r: abs(r["mean_iid_db"]))
        sheet = rep / "sheets" / f"event{i:02d}_{best['clip']}.png"
        contact_sheet(root / "processed" / stem / best["clip"], best, k0, sheet)
        clip_html = ""
        if not a.no_clips:
            cp = rep / "clips" / f"event{i:02d}.mp4"
            media.run(["ffmpeg", "-y", "-v", "error", "-ss", ev["start"], "-i", video, "-t", ev["end"] - ev["start"],
                       "-vf", "scale=-2:480", *vcodec, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", cp])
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

    reasons = {k: Counter(_reason_key(r, k) for r in rows) for k in kinds}
    ext = np.array([abs(r["mean_iid_db"]) for r in rows
                    if (r.get("active_s") or 0) >= 2 and np.isfinite(r.get("mean_iid_db", np.nan))])
    ext_line = ("no window had >= 2 s of external sound" if not len(ext) else
                f"{len(ext)} windows had >= 2 s of external sound; their |mean IID| p25/p50/p75/p90 = "
                + " / ".join(f"{v:.2f}" for v in np.percentile(ext, [25, 50, 75, 90]))
                + f" dB (dead zone {a.iid_deadzone} dB)")
    print("      " + ext_line)
    summary_rows = ""
    for k in kinds:
        sel = [r for r in rows if r.get(f"{k}_pass")]
        la = sum(r.get(f"{k}_loc_agree") == "agree" for r in sel)
        ph = sum(r.get(f"{k}_physics") == "agree" for r in sel)
        nraw = sum(bool(r.get(f"{k}_raw_pass")) for r in rows)
        nboth = sum(bool(r.get(f"{k}_raw_pass")) and not r.get(f"{k}_pass") for r in rows)
        summary_rows += (f"<tr><td>{k}{' (ORB stand-in)' if a.matcher == 'orb' else ''}</td><td>{len(sel)} / {len(rows)}</td>"
                         f"<td>{nraw} ({nboth} dropped as bike/background)</td>"
                         f"<td>{la} / {len(sel)}</td><td>{ph} / {len(sel)}</td></tr>")
        print(f"      {k}: {len(sel)}/{len(rows)} windows shortlisted ({len(events) if k == k0 else '-'} events); "
              f"of those, fg-x agrees with audio side in {la}, flow agrees with IID trend in {ph}; "
              f"raw IID would give {nraw} ({nboth} of them only from bike/background noise)")
    reason_html = "".join(f"<h4>{k}</h4><table>" + "".join(f"<tr><td>{html.escape(rs)}</td><td>{c}</td></tr>"
                                                         for rs, c in reasons[k].most_common()) + "</table>"
                          for k in kinds)
    head = {"duration_s": round(duration, 1), "audio": audit, "matcher": a.matcher, "windows": len(rows),
            "clip_sec": a.clip_sec, "stride": a.stride,
            "ego_suppression": None if a.no_ego_suppress else
            {"margin_db": a.ego_margin_db, "band_hz": [a.ego_fmin, a.ego_fmax]}}
    page = f"""<!doctype html><meta charset="utf-8"><title>SSL inspect — {html.escape(stem)}</title>
<style>body{{font:14px system-ui;max-width:1250px;margin:2em auto;padding:0 1em}}table{{border-collapse:collapse;margin:.5em 0}}
td,th{{border:1px solid #ddd;padding:3px 8px;font-size:13px}}section{{border-left:5px solid #16a085;padding:.3em 1em;margin:2em 0}}
pre{{background:#f6f6f6;padding:.8em}}</style>
<h1>SSL shortlist inspection — {html.escape(video.name)}</h1>
<pre>{html.escape(json.dumps(head, indent=2))}</pre>
<table><tr><th>matcher</th><th>shortlisted windows</th><th>with raw IID (no suppression)</th><th>fg-x side == audio side</th><th>flow dir == IID trend</th></tr>{summary_rows}</table>
<p><b>fg-x side == audio side</b>: the moving foreground sits on the louder side (what a localization_head target needs).
<b>flow dir == IID trend</b>: rightward point flow came with rising IID (physically consistent motion label).
Both are informational; the shortlist decision is <code>soundloc.windows.shortlist_decision</code> unchanged.</p>
<p><b>External-sound IID spread:</b> {html.escape(ext_line)}</p>
<img src="timeline.png" width="100%">
<h2>Shortlisted events ({k0})</h2>{''.join(cards) or '<p>None.</p>'}
<h2>Why windows were rejected</h2>{reason_html}
<p>Every number per window: <a href="windows.csv">windows.csv</a></p>"""
    (rep / "index.html").write_text(page)
