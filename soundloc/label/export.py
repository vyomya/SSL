"""Step 4, the label: the matched object's direction is the sound's direction of arrival. Per clip, in <out>/<clip>/:
  audio.wav   the trim's audio, as recorded (channels and rate kept)
  video.mp4   the trim's video, no audio
  doa.csv     one row per 100 ms frame of the trim (DCASE frame rate): time from the trim start, whether the object is
              on screen, its class and track, azimuth / elevation (deg, + = left / up; empty while off screen), its
              box, and the sound's own ILD and level in that frame
  label.json  how the label was made: source clip, spike, trim, tags, the matched track and its scores, camera FOV
  preview.mp4 (--preview) the trim with the matched box and its azimuth drawn, with sound, for checking by eye
"""
import csv
import os

import numpy as np

from .. import media
from ..persist import r3, write_json_atomic
from .audio import HOP_S

DOA_COLS = ["time_s", "frame", "visible", "class", "track_id", "azimuth_deg", "elevation_deg", "box_x0", "box_y0",
            "box_x1", "box_y1", "box_h_frac", "ild_lr_db", "level_db"]


def cut(clip, t0, t1, out_dir):
    """audio.wav and video.mp4 of [t0, t1) of the clip."""
    span = ["-ss", f"{t0:.3f}", "-i", clip, "-t", f"{t1 - t0:.3f}"]
    media.run(["ffmpeg", "-y", "-v", "error", *span, "-map", "0:a:0", "-c:a", "pcm_s16le",
               os.path.join(out_dir, "audio.wav")])
    media.run(["ffmpeg", "-y", "-v", "error", *span, "-map", "0:v:0", "-an", *media.h264_args(20),
               "-pix_fmt", "yuv420p", os.path.join(out_dir, "video.mp4")])


def doa_rows(snd, tid, d):
    lo, hi = snd["hop_range"]
    rows = []
    for k, i in enumerate(range(lo, hi)):
        seen = bool(d["visible"][k])
        b = d["box"][k]
        rows.append(dict(time_s=r3((k + 0.5) * HOP_S), frame=k, visible=int(seen), **{"class": d["cls"]},
                         track_id=tid, azimuth_deg=r3(d["az"][k]), elevation_deg=r3(d["el"][k]),
                         box_x0=r3(b[0]), box_y0=r3(b[1]), box_x1=r3(b[2]), box_y1=r3(b[3]),
                         box_h_frac=r3(d["size"][k]), ild_lr_db=r3(snd["ild_lr_db"][i]),
                         level_db=r3(snd["level_db"][i])))
    return rows


def save(clip, out_dir, snd, tid, d, meta, preview=False):
    os.makedirs(out_dir, exist_ok=True)
    t0, t1 = snd["trim"]
    cut(clip, t0, t1, out_dir)
    rows = doa_rows(snd, tid, d)
    with open(os.path.join(out_dir, "doa.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, DOA_COLS)
        w.writeheader()
        w.writerows(rows)
    write_json_atomic(os.path.join(out_dir, "label.json"), meta)
    if preview:
        draw_preview(out_dir, rows)
    return rows


def draw_preview(out_dir, rows):
    """The trim with the matched box and its azimuth drawn, muxed with the trim's audio."""
    import cv2
    cap = cv2.VideoCapture(os.path.join(out_dir, "video.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tmp = os.path.join(out_dir, "_preview.avi")
    writer, i = None, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if writer is None:
            writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), fps, (fr.shape[1], fr.shape[0]))
        r = rows[min(int(i / fps / HOP_S), len(rows) - 1)]
        if r["visible"]:
            x0, y0, x1, y1 = (int(float(r[k])) for k in ("box_x0", "box_y0", "box_x1", "box_y1"))
            cv2.rectangle(fr, (x0, y0), (x1, y1), (0, 255, 0), 3)
            cv2.putText(fr, f"{r['class']} az {float(r['azimuth_deg']):+.0f} el {float(r['elevation_deg']):+.0f}",
                        (x0, max(30, y0 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        ild = r["ild_lr_db"]
        cv2.putText(fr, "sound ILD " + (f"{float(ild):+.1f} dB (+ = left)" if ild != "" else "-"), (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        writer.write(fr)
        i += 1
    cap.release()
    if writer is None:
        return
    writer.release()
    media.run(["ffmpeg", "-y", "-v", "error", "-i", tmp, "-i", os.path.join(out_dir, "audio.wav"), "-map", "0:v",
               "-map", "1:a", *media.h264_args(23), "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
               os.path.join(out_dir, "preview.mp4")])
    os.remove(tmp)


def summary(rows):
    """Mean, first and last on-screen azimuth and how many frames have one."""
    az = np.array([float(r["azimuth_deg"]) for r in rows if r["visible"]])
    if not len(az):
        return dict(azimuth_mean="", azimuth_start="", azimuth_end="", labelled_frames=0)
    return dict(azimuth_mean=r3(az.mean()), azimuth_start=r3(az[0]), azimuth_end=r3(az[-1]), labelled_frames=len(az))