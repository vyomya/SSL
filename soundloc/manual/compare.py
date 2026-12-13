"""Step 3: how well does our DOA labeller agree with the manual labels?

Per labelled clip it runs the labeller's own steps (label.audio.follow -> label.match.score_tracks -> label.match.pick,
same defaults as python -m soundloc.label) with the clip's saved tracks, twice:
  mix   on the clip's stereo mix, as it would run on real data
  stem  on the stereo stem you picked: the same question with the other sounds taken away, so a miss here is the
        matcher's fault, not the mix's
and per manual label (one stem -> one object over a span) it reports, for each run:
  status / reason   labelled, ambiguous, unmatched, no_sound (as soundloc.label)
  same_object       it picked the very track you clicked (empty if you clicked a spot, not a box)
  manual_rank       where your track ranked among its scored candidates (1 = its pick; empty = not a candidate)
  trim_iou          time overlap of its trim with your span (intersection over union)
  spike_in_span     its loudest spike falls inside your span
  az_err            mean |its object's azimuth - your object's azimuth| over the 100 ms hops of your span where
                    both are on screen, deg
  side_agree        both azimuths on the same side (left / centre within +-SIDE_DEG / right), by their means
and the audio cue alone, with no vision: the ILD (L - R, recording lean removed, + = left) over your span, of the
mix and of the stem, whether its sign agrees with your azimuth, and for a source that moves across the frame, its correlation with
sin(azimuth) (the matcher's side term). compare.csv has one row per manual label; summary.md the rates.
"""
import json
import os

import numpy as np

from ..label.audio import HOP_S, _spectra, follow
from ..label.match import _side, pick, score_tracks
from ..label.vision import direction, on_hops
from ..persist import r3
from .prepare import load_tracks

SR = 48000
SIDE_DEG = 5.0   # |azimuth| below this is 'centre'
ILD_DB = 0.5     # |ILD| below this has no side
MOVING_DEG = 2.0  # corr(ILD, sin az) only for sources whose azimuth varies at least this much (std) over the span


def side(az):
    if az is None or not np.isfinite(az):
        return ""
    return "centre" if abs(az) < SIDE_DEG else ("left" if az > 0 else "right")


def hops_in(t0, t1):
    k0, k1 = int(np.floor(t0 / HOP_S)), int(np.ceil(t1 / HOP_S))
    return (np.arange(k0, max(k1, k0 + 1)) + 0.5) * HOP_S


def manual_azimuth(lab, tracks, w, h, hfov):
    """Per-hop azimuth of the manual source over its span (nan while off screen)."""
    c = hops_in(lab["t0"], lab["t1"])
    if lab.get("track_id") is not None and int(lab["track_id"]) in tracks:
        return c, on_hops(tracks[int(lab["track_id"])], c, w, h, hfov)[1]
    x, y = lab["point"]
    return c, np.full(len(c), direction((x, y, x, y), "point", w, h, hfov)[0])


def ours(x, tracks, w, h, hfov, a):
    """The DOA labeller on one stereo signal: dict(status, reason, track, cls, spike, trim, scored)."""
    snd = follow(x, SR, a.fmin, a.fmax, a.spike_db, a.keep_db, a.max_gap, a.max_len, a.bg_pct, a.sig_db)
    if snd is None:
        return dict(status="no_sound", reason="nothing above the background", scored=[])
    top = ()
    if a.tagger:
        from ..semantic import tag_clip
        t0, t1 = snd["trim"]
        top = tag_clip(x[int(t0 * SR):int(t1 * SR)].mean(1), SR)[0]
    scored, _ = score_tracks(snd, tracks, w, h, hfov, top, a.tag_min_p, a.spike_win, a.min_near)
    status, tid, d, _ = pick(scored, a.min_coverage, a.min_score, a.min_margin)
    out = dict(status=status, reason=d if isinstance(d, str) else "", spike=snd["spike_s"], trim=snd["trim"],
               scored=[t for _, t, _ in scored])
    if status == "labelled":
        out.update(track=tid, cls=d["cls"])
    return out


def ild_over(x, t0, t1, fmin, fmax):
    """Per-hop power-weighted ILD (L - R dB, the clip's median lean removed) and level weights over [t0, t1)."""
    t, pl, pr = _spectra(x, SR, fmin, fmax)
    ild = 10 * np.log10(pl.sum(0) / pr.sum(0))
    bias = float(np.median(ild))
    c = hops_in(t0, t1)
    out, wt = np.full(len(c), np.nan), np.zeros(len(c))
    for i, ci in enumerate(c):
        m = np.abs(t - ci) <= HOP_S / 2
        if m.any():
            pw = (pl[:, m] + pr[:, m]).sum(0)
            out[i] = float(np.sum(pw * (ild[m] - bias)) / pw.sum())
            wt[i] = float(pw.sum())
    return out, wt


def score_run(r, lab, c, az_man, tracks, w, h, hfov):
    row = dict(status=r["status"], reason=r.get("reason", ""), track=r.get("track", ""), cls=r.get("cls", ""))
    mt = lab.get("track_id")
    if mt is not None and r.get("scored"):
        row["manual_rank"] = r["scored"].index(int(mt)) + 1 if int(mt) in r["scored"] else ""
    if "trim" in r:
        a0, a1 = r["trim"]
        inter = max(0.0, min(a1, lab["t1"]) - max(a0, lab["t0"]))
        row["trim_iou"] = r3(inter / (max(a1, lab["t1"]) - min(a0, lab["t0"])))
        row["spike_in_span"] = int(lab["t0"] <= r["spike"] <= lab["t1"])
    if r["status"] == "labelled":
        row["same_object"] = "" if mt is None else int(int(mt) == r["track"])
        az = on_hops(tracks[r["track"]], c, w, h, hfov)[1]
        both = np.isfinite(az) & np.isfinite(az_man)
        row["az_mean"] = r3(np.nanmean(az)) if np.isfinite(az).any() else ""
        row["az_err"] = r3(np.mean(np.abs(az[both] - az_man[both]))) if both.any() else ""
        if np.isfinite(az).any() and np.isfinite(az_man).any():
            row["side_agree"] = int(side(np.nanmean(az)) == side(np.nanmean(az_man)))
    return row


def ild_cols(prefix, x, lab, c, az_man, a):
    ild, wt = ild_over(x, lab["t0"], lab["t1"], a.fmin, a.fmax)
    ok = np.isfinite(ild) & (wt > 0)
    if not ok.any():
        return {}
    m = float(np.sum(wt[ok] * ild[ok]) / wt[ok].sum())
    out = {f"{prefix}_db": r3(m)}
    if np.nanstd(az_man) >= MOVING_DEG:  # a correlation needs the source to move across the frame
        out[f"{prefix}_corr"] = r3(_side(ild, az_man, wt))
    am = np.nanmean(az_man) if np.isfinite(az_man).any() else np.nan
    if abs(m) >= ILD_DB and np.isfinite(am) and abs(am) >= SIDE_DEG:
        out[f"{prefix}_side_agree"] = int(np.sign(m) == np.sign(am))
    return out


def run(a):
    import soundfile as sf
    man_dir, clips_dir = os.path.join(a.work, "manual"), os.path.join(a.work, "clips")
    rows = []
    for fn in sorted(os.listdir(man_dir)) if os.path.isdir(man_dir) else []:
        if not fn.endswith(".json"):
            continue
        man = json.load(open(os.path.join(man_dir, fn)))
        if man.get("status") != "labelled" or not man.get("labels"):
            continue
        d = os.path.join(clips_dir, man["clip"])
        meta = json.load(open(os.path.join(d, "clip.json")))
        hfov = a.hfov or meta["hfov"]
        tracks, w, h = load_tracks(d)
        mix, sr = sf.read(os.path.join(d, "mix.wav"), dtype="float32", always_2d=True)
        assert sr == SR, f"{d}/mix.wav is {sr} Hz, expected {SR}"
        r_mix = ours(mix, tracks, w, h, hfov, a)
        stems = {s["name"]: s for s in meta.get("stems", [])}
        for i, lab in enumerate(man["labels"]):
            c, az_man = manual_azimuth(lab, tracks, w, h, hfov)
            row = dict(clip=man["clip"], label=i + 1, stem=lab["stem"], stem_text=stems.get(lab["stem"], {}).get("text", "mix"),
                       manual_track=lab.get("track_id") if lab.get("track_id") is not None else "",
                       manual_cls=lab.get("cls") or ("spot" if lab.get("point") else ""),
                       manual_t0=lab["t0"], manual_t1=lab["t1"],
                       manual_az=r3(np.nanmean(az_man)) if np.isfinite(az_man).any() else "",
                       manual_side=side(np.nanmean(az_man)) if np.isfinite(az_man).any() else "")
            row.update({f"mix_{k}": v for k, v in score_run(r_mix, lab, c, az_man, tracks, w, h, hfov).items()})
            row.update(ild_cols("ild_mix", mix, lab, c, az_man, a))
            if lab["stem"] != "mix" and lab["stem"] in stems:
                x, ssr = sf.read(os.path.join(d, stems[lab["stem"]]["file"]), dtype="float32", always_2d=True)
                r_stem = ours(x, tracks, w, h, hfov, a)
                row.update({f"stem_{k}": v for k, v in score_run(r_stem, lab, c, az_man, tracks, w, h, hfov).items()})
                row.update(ild_cols("ild_stem", x, lab, c, az_man, a))
            rows.append(row)
            print(f"  {man['clip']} #{i + 1} {lab['stem']} -> {row['manual_cls']} {row['manual_track']}: "
                  f"mix {row['mix_status']} {row.get('mix_cls', '')} {row.get('mix_track', '')}"
                  + (f", stem {row.get('stem_status')} {row.get('stem_cls', '')} {row.get('stem_track', '')}"
                     if "stem_status" in row else ""))
    if not rows:
        print(f"[compare] no labelled clips in {man_dir}")
        return
    write(rows, a.work)


COLS = ["clip", "label", "stem", "stem_text", "manual_track", "manual_cls", "manual_t0", "manual_t1", "manual_az",
        "manual_side"]
RUN_COLS = ["status", "reason", "track", "cls", "same_object", "manual_rank", "trim_iou", "spike_in_span", "az_mean",
            "az_err", "side_agree"]
ILD_COLS = ["db", "corr", "side_agree"]


def _rate(vals):
    v = [float(x) for x in vals if x != "" and x is not None]
    return (f"{100 * np.mean(v):.0f}% ({int(sum(v))}/{len(v)})") if v else "n/a"


def _mean(vals):
    v = [float(x) for x in vals if x != "" and x is not None]
    return f"{np.mean(v):.2f} (n={len(v)})" if v else "n/a"


def write(rows, work):
    import csv
    cols = COLS + [f"{p}_{c}" for p in ("mix", "stem") for c in RUN_COLS] + \
        [f"{p}_{c}" for p in ("ild_mix", "ild_stem") for c in ILD_COLS]
    path = os.path.join(work, "compare.csv")
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    n = len(rows)
    lines = ["# Manual labels vs the DOA labeller", "", f"{n} manual labels in {len({r['clip'] for r in rows})} clips.",
             "", "| | on the mix | on the chosen stem |", "|---|---|---|"]
    for name, key, fn in [("labelled (not ambiguous / unmatched / no sound)", "status", None),
                          ("picked the same object", "same_object", _rate),
                          ("same side (left / centre / right)", "side_agree", _rate),
                          ("spike inside the manual span", "spike_in_span", _rate),
                          ("mean trim IoU with the manual span", "trim_iou", _mean),
                          ("mean azimuth error, deg", "az_err", _mean)]:
        cells = []
        for p in ("mix", "stem"):
            vals = [r.get(f"{p}_{key}", "") for r in rows if f"{p}_status" in r]
            if key == "status":
                cells.append(_rate([int(v == "labelled") for v in vals]) if vals else "n/a")
            else:
                cells.append(fn(vals))
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    lines += ["", "Audio cue alone (ILD over the manual span vs the manual azimuth):", "",
              "| | mix | stem |", "|---|---|---|",
              f"| ILD sign agrees with the side | {_rate([r.get('ild_mix_side_agree', '') for r in rows])} | "
              f"{_rate([r.get('ild_stem_side_agree', '') for r in rows])} |",
              f"| mean corr(ILD, sin az), moving sources only | {_mean([r.get('ild_mix_corr', '') for r in rows])} | "
              f"{_mean([r.get('ild_stem_corr', '') for r in rows])} |", "",
              "Rates count only the labels where the measure applies (e.g. same object needs a clicked box and a "
              "labelled run). Per-label detail: compare.csv."]
    with open(os.path.join(work, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[compare] {n} labels -> {path}, {os.path.join(work, 'summary.md')}")
    print("\n".join(lines))
