"""Rank an event and give it a category.

  A    panning audio confirmed by vision (with --require-match: a tracked object of a class that can make the sound)
  B    panning audio, no visual confirmation
  B2   panning audio while the head turned (probably the head, not the source)
  C    static / centred event
  R    rejected: music, nuisance tag, wind / handling noise, or the stereo image collapsed (Hero7 wind mic mode)
"""
import numpy as np


def is_panning(c, args, mono):
    return not mono and c.get("ild_range", 0) >= args.pan_db and abs(c.get("ild_trend") or 0) >= 0.5


def classify(c, args, mono):
    pan = 0.0
    if not mono and "ild_range" in c:
        pan = min(c["ild_range"] / 6.0, 1.0) * abs(c.get("ild_trend") or 0)
    if args.require_match:  # only a tracked object of a class that can make this sound counts as confirmation
        av = c.get("av_corr_yolo", np.nan) if c.get("yolo_frames", 0) >= args.min_track_frames else np.nan
    else:
        av = c.get("av_corr_yolo", c.get("av_corr", np.nan))
    av = 0.0 if not np.isfinite(av) else av
    c["pan_score"] = round(pan, 3)
    c["rank"] = round(c["salience_db"] / 3 + 2 * pan + 1.5 * max(av, 0) * min(1, c["vis_valid"] * 2)
                      + 0.5 * bool(c.get("crosses")) - 3 * c["wind_idx"]
                      - 3 * bool(c.get("nuisance") or c.get("music")) - 2 * (c["coherence"] < 0.3), 3)
    is_pan = is_panning(c, args, mono)
    if c.get("music"):
        cat = "R: music"
    elif c.get("nuisance"):
        cat = "R: nuisance (tagger)"
    elif c["wind_idx"] > 0.35 or c["coherence"] < 0.3:
        cat = "R: wind/handling (incoherent)"
    elif not mono and c.get("side_mid_db", 0) < -25:
        cat = "R: stereo collapsed here (wind mic mode?)"
    elif is_pan and av > 0.4:
        cat = "A: visible source matches sound" if args.require_match else "A: moving source, audio+visual agree"
    elif is_pan and abs(c.get("yaw_deg") or 0) > args.yaw_deg:
        cat = "B2: panning, likely head turn"
    elif is_pan:
        cat = "B: panning audio, no visual confirmation"
    else:
        cat = "C: static/centred event"
    c["category"] = cat
    c["shortlist"] = cat[0] in "AB"
