"""Miner outputs: candidates.csv, summary.json, timeline.png, sheets/<event>.png, index.html, and exported clips."""
import base64
import csv
import html
import json
import os

import numpy as np

from .. import media
from ..persist import csv_cell
from ..plotting import pyplot
from .common import finite, fmt_t

CANDIDATE_COLS = ["id", "category", "shortlist", "rank", "start", "end", "dur", "salience_db", "peak_db", "coherence",
                  "wind_idx", "side_mid_db", "ild_med", "ild_start", "ild_end", "ild_delta", "ild_range", "ild_trend",
                  "crosses", "tdoa_med_us", "tdoa_range_us", "valid_frac", "yaw_deg", "vis_motion", "vis_valid",
                  "vis_trend", "av_corr", "yolo_class", "yolo_trend", "av_corr_yolo", "yolo_frames", "tags", "music_p",
                  "match_classes", "nuisance", "pan_score", "sheet"]
CATEGORY_COLORS = {"A": "#27ae60", "B": "#2f80ed", "C": "#bbbbbb", "R": "#eb5757"}



def sheet(workdir, c, F, D):
    """Contact sheet of one event: 6 thumbnails, coherent excess, ILD and screen-motion trajectories."""
    import cv2
    plt = pyplot()
    cap = cv2.VideoCapture(os.path.join(workdir, "proxy.mp4"))
    times = np.linspace(c["start"], c["end"], 6)
    thumbs = []
    for tt in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, tt * 1000)
        ok, fr = cap.read()
        thumbs.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if ok else np.zeros((10, 10, 3), np.uint8))
    cap.release()
    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(4, 6, height_ratios=[1.3, 1, 1, 1], hspace=0.55)
    for i, (im, tt) in enumerate(zip(thumbs, times)):
        ax = fig.add_subplot(gs[0, i]); ax.imshow(im); ax.set_axis_off(); ax.set_title(fmt_t(tt), fontsize=8)
    fs = 1 / F["frame_s"]
    a, b = int(max(0, c["start"] - 2) * fs), int((c["end"] + 2) * fs)
    ax = fig.add_subplot(gs[1, :])
    ax.plot((np.arange(a, b) + 0.5) / fs, D["score"][a:b], lw=1, color="#333")
    ax.axhline(D["thr"], ls="--", lw=0.8, color="#c44")
    ax.axvspan(c["start"], c["end"], color="#f2c94c", alpha=0.25)
    ax.set_ylabel("coherent\nexcess dB", fontsize=8)
    tr = c["_traj"]
    ax = fig.add_subplot(gs[2, :], sharex=ax)
    if len(tr["ild"]):
        ax.plot(tr["t"], tr["ild"], "o-", ms=3, lw=1, color="#2f6db3", label="ILD (+ = right)")
    ax.axhline(0, lw=0.6, color="#999"); ax.set_ylabel("ILD dB", fontsize=8); ax.legend(fontsize=7, loc="upper left")
    ax = fig.add_subplot(gs[3, :], sharex=ax)
    ax.plot(tr["vt"], tr["vx"], "o-", ms=3, lw=1, color="#b3452f", label="visual motion x (+ = right)")
    ax.set_ylim(-1.05, 1.05); ax.axhline(0, lw=0.6, color="#999")
    ax.set_ylabel("x", fontsize=8); ax.set_xlabel("time (s)", fontsize=8); ax.legend(fontsize=7, loc="upper left")
    f = lambda v, p="{:+.2f}": p.format(v) if finite(v) else "—"
    fig.suptitle(f"{c['id']}  {fmt_t(c['start'])}–{fmt_t(c['end'])}   [{c['category']}]   "
                 f"ILD range {f(c.get('ild_range'), '{:.1f}')} dB, trend {f(c.get('ild_trend'))}, "
                 f"AV corr {f(c.get('av_corr'))}, yaw {f(c.get('yaw_deg'), '{:+.0f}')}°"
                 + (f"\n{c['tags']}" if c.get("tags") else ""), fontsize=9)
    p = os.path.join(workdir, "sheets", f"{c['id']}.png")
    fig.savefig(p, dpi=90, bbox_inches="tight"); plt.close(fig)
    c["sheet"] = os.path.relpath(p, workdir)


def _timeline(path, cands, F, D, V, yaw_rate, per_s_sm):
    plt = pyplot()
    t = (np.arange(len(D["score"])) + 0.5) * F["frame_s"]
    fig, axs = plt.subplots(5, 1, figsize=(15, 9), sharex=True)
    axs[0].plot(t, D["score"], lw=0.7, color="#333"); axs[0].axhline(D["thr"], ls="--", color="#c44", lw=0.8)
    for c in cands:
        for ax in axs:
            ax.axvspan(c["start"], c["end"], color=CATEGORY_COLORS[c["category"][0]], alpha=0.18, lw=0)
        axs[0].text(c["start"], D["score"].max() * 0.95, c["id"][2:], fontsize=6)
    axs[0].set_ylabel("coherent\nexcess dB")
    ildb = np.where(D["excess"][:, D["evb"]].mean(1) > 1, np.nanmedian(D["ild"][:, D["evb"]], 1), np.nan)
    axs[1].plot(t, ildb, lw=0.6, color="#2f6db3"); axs[1].axhline(0, color="#999", lw=0.5)
    axs[1].set_ylabel("broadband\nILD dB")
    axs[2].plot(t, D["wind"], lw=0.6, color="#8e44ad"); axs[2].set_ylabel("wind idx")
    if per_s_sm is not None:
        ax2 = axs[2].twinx(); ax2.plot(np.arange(len(per_s_sm)) + 0.5, per_s_sm, lw=0.8, color="#e67e22")
        ax2.set_ylabel("side/mid dB", color="#e67e22", fontsize=8)
    axs[3].plot(V["t"], np.cumsum(yaw_rate) / V["fps"], lw=0.8, color="#16a085")
    axs[3].set_ylabel("head yaw °\n(cumulative)")
    axs[4].plot(V["t"], V["x"], ".", ms=1.5, color="#b3452f"); axs[4].set_ylim(-1.05, 1.05)
    axs[4].set_ylabel("visual\nmotion x"); axs[4].set_xlabel("time (s)")
    fig.suptitle("Timeline — green: A (AV-consistent moving source), blue: B (panning audio), grey: C (static), "
                 "red: rejected", fontsize=10)
    fig.savefig(path, dpi=90, bbox_inches="tight"); plt.close(fig)



def write_outputs(workdir, meta, audit, per_s_sm, cands, F, D, V, yaw_rate, G, orient_note, args, sr):
    _timeline(os.path.join(workdir, "timeline.png"), cands, F, D, V, yaw_rate, per_s_sm)
    with open(os.path.join(workdir, "candidates.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, CANDIDATE_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows({k: csv_cell(v) for k, v in c.items() if k in CANDIDATE_COLS} for c in cands)
    summary = dict(source=meta["inputs"], duration_s=meta["duration"], sample_rate=sr, audio=audit,
                   gyro=None if not G else {k: G[k] for k in ("axis", "corr", "reliable")},
                   n_candidates=len(cands),
                   by_category={k: sum(c["category"] == k for c in cands) for k in sorted({c["category"] for c in cands})},
                   orientation_warning=orient_note, threshold_db=D["thr"], params=vars(args))
    json.dump(summary, open(os.path.join(workdir, "summary.json"), "w"), indent=2, default=str)
    _html(workdir, meta, summary, [] if args.no_report else cands)
    print(f"[out] candidates.csv, summary.json, timeline.png, sheets/, index.html in {workdir}")
    for k, v in summary["by_category"].items():
        print(f"      {v:3d}  {k}")


def _html(workdir, meta, summary, cands):
    def img(p):
        return "data:image/png;base64," + base64.b64encode(open(os.path.join(workdir, p), "rb").read()).decode()

    rows = []
    for c in cands:
        vid = (f'<video src="clips/{c["id"]}.mp4" controls preload="none" width="420"></video>'
               if c["shortlist"] else "")
        mets = " · ".join(f"{k} {c[k]:.2f}" if isinstance(c.get(k), float) and np.isfinite(c[k]) else f"{k} {c[k]}"
                          for k in ("rank", "salience_db", "coherence", "ild_range", "ild_trend", "av_corr",
                                    "yaw_deg", "wind_idx") if k in c)
        rows.append(f'<section class="{c["category"][0]}"><h3>{c["id"]} · {fmt_t(c["start"])}–{fmt_t(c["end"])} '
                    f'· {html.escape(c["category"])}</h3><p>{html.escape(mets)}'
                    f'{"<br>" + html.escape(c["tags"]) if c.get("tags") else ""}</p>'
                    f'<img src="{img(c["sheet"])}" width="100%">{vid}</section>')
    head = {k: summary[k] for k in ("duration_s", "sample_rate", "audio", "gyro", "by_category", "orientation_warning")}
    page = f"""<!doctype html><meta charset="utf-8"><title>SELD clip mining</title>
<style>body{{font:14px system-ui;max-width:1200px;margin:2em auto;padding:0 1em}}section{{border-left:5px solid #ccc;padding:.2em 1em;margin:1.5em 0}}
.A{{border-color:#27ae60}}.B{{border-color:#2f80ed}}.R{{border-color:#eb5757;opacity:.7}}pre{{background:#f6f6f6;padding:1em;overflow:auto}}</style>
<h1>SELD clip mining — {html.escape(os.path.basename(meta['inputs'][0]))}</h1>
<pre>{html.escape(json.dumps(head, indent=2, default=str))}</pre>
<img src="{img('timeline.png')}" width="100%">{''.join(rows)}"""
    open(os.path.join(workdir, "index.html"), "w").write(page)


# ----------------------------------------------------------------------------- export
def export(workdir, top, pad):
    """Cut the top shortlisted events from the ORIGINAL video (or the proxy if it isn't here) + a 24-bit wav each."""
    import soundfile as sf
    meta = json.load(open(os.path.join(workdir, "meta.json")))
    rows = [r for r in csv.DictReader(open(os.path.join(workdir, "candidates.csv"))) if r["shortlist"] == "True"][:top]
    clips = os.path.join(workdir, "clips")
    os.makedirs(clips, exist_ok=True)
    x, sr = sf.read(os.path.join(workdir, "audio.flac"), dtype="float32", always_2d=True)
    has_orig = all(os.path.exists(p) for p in meta["inputs"])
    if not has_orig:
        print("[export] original video not found here — exporting WAVs + proxy-based previews only")
    for r in rows:
        s, e = max(0.0, float(r["start"]) - pad), min(meta["duration"], float(r["end"]) + pad)
        wav = os.path.join(clips, f"{r['id']}.wav")
        sf.write(wav, x[int(s * sr):int(e * sr)], sr, subtype="PCM_24")
        if has_orig:
            cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{s:.3f}", *meta["ffmpeg_src"], "-t", f"{e - s:.3f}",
                   "-map", "0:v:0", "-map", "0:a:0", "-vf", "scale=-2:720"]
        else:
            cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{s:.3f}", "-i", os.path.join(workdir, "proxy.mp4"),
                   "-i", wav, "-t", f"{e - s:.3f}", "-map", "0:v:0", "-map", "1:a:0"]
        media.run(cmd + ["-c:a", "aac", "-b:a", "256k", *media.h264_args(22), "-pix_fmt", "yuv420p", "-shortest",
                         os.path.join(clips, f"{r['id']}.mp4")])
        print(f"[export] {r['id']}  {fmt_t(s)}–{fmt_t(e)}  {r['category']}")
    print(f"[export] {len(rows)} clips -> {clips}")
