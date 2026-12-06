"""analyze: work folder from `ingest` -> one candidate row per sound event, categorised and ranked."""
import json
import math
import os

import numpy as np
import soundfile as sf

from .. import semantic
from ..stereo import is_mono, stereo_audit
from .audio import audio_features, detect_events, segment_spatial
from .classify import classify, is_panning
from .common import spearman
from .report import sheet, write_outputs
from .video import gyro_yaw, video_pass

SPATIAL_KEYS = ("ild_med", "ild_range", "ild_start", "ild_end", "ild_delta", "ild_trend", "crosses",
                "tdoa_med_us", "tdoa_range_us", "valid_frac")


def analyze(workdir, args):
    meta = json.load(open(os.path.join(workdir, "meta.json")))
    proxy = os.path.join(workdir, "proxy.mp4")
    x, sr = sf.read(os.path.join(workdir, "audio.flac"), dtype="float32", always_2d=True)
    if args.swap_lr and x.shape[1] == 2:
        x = x[:, ::-1].copy()
    audit = stereo_audit(x, sr)
    per_s_sm = audit.pop("_per_s_side_mid", None)
    print(f"[audio] {audit['channels']} ch @ {sr} Hz — {audit['verdict']}")
    mono = is_mono(audit)
    F = audio_features(x if x.shape[1] == 2 else np.repeat(x, 2, 1), sr)
    D = detect_events(F, args)
    print(f"[audio] {len(D['segments'])} candidate events (threshold {D['thr']:.1f} dB coherent excess)")

    print("[video] ego-motion + residual motion pass on proxy ...")
    V = video_pass(proxy, args)
    G = gyro_yaw(workdir, V)
    if G:
        print(f"[gyro] yaw axis = {G['axis']} (corr with video yaw {G['corr']:+.2f}, "
              f"{'reliable' if G['reliable'] else 'NOT reliable, using video yaw'})")
    yaw_rate = G["yaw_rate"] if G and G["reliable"] else V["yaw_rate"]

    if args.require_match and not (args.tagger and args.yolo):
        raise SystemExit("--require-match needs --tagger panns and --yolo <weights>")
    if args.tagger:
        semantic.panns()
    yolo = semantic.load_yolo(args.yolo) if args.yolo else None

    os.makedirs(os.path.join(workdir, "sheets"), exist_ok=True)
    fs = 1 / F["frame_s"]
    cands = []
    for k, (s, e) in enumerate(D["segments"]):
        c = _candidate(k, s, e, fs, x, sr, F, D, V, yaw_rate, per_s_sm, mono)
        # with --require-match the models only run on panning events: nothing else can become A
        if not args.require_match or is_panning(c, args, mono):
            _semantic_check(c, x, sr, proxy, V["fps"], args, yolo)
        classify(c, args, mono)
        cands.append(c)

    orient_note = _orientation_check(cands)
    cands.sort(key=lambda c: -c["rank"])
    if not args.no_report:
        for c in cands:
            sheet(workdir, c, F, D)
    write_outputs(workdir, meta, audit, per_s_sm, cands, F, D, V, yaw_rate, G, orient_note, args, sr)
    return cands


def _candidate(k, s, e, fs, x, sr, F, D, V, yaw_rate, per_s_sm, mono):
    """Audio stats, spatial trajectory, head yaw and screen-motion agreement of one event."""
    t0, t1 = s / fs, e / fs
    c = dict(id=f"ev{k:03d}", start=round(t0, 2), end=round(t1, 2), dur=round(t1 - t0, 2),
             salience_db=float(np.mean(D["score"][s:e])), peak_db=float(D["score"][s:e].max()),
             coherence=float(D["coh"][s:e][:, D["evb"]].mean()), wind_idx=float(np.mean(D["wind"][s:e])))
    if per_s_sm is not None and len(per_s_sm):
        # Hero7 "Auto" mic mode drops to one mic in wind -> stereo collapses. Judge from the 3 s of background either
        # side (a centred source legitimately has a tiny side channel).
        ctx = np.r_[np.arange(int(t0) - 3, int(t0)), np.arange(int(math.ceil(t1)), int(math.ceil(t1)) + 3)]
        ctx = ctx[(ctx >= 0) & (ctx < len(per_s_sm))]
        if len(ctx):
            c["side_mid_db"] = float(np.median(per_s_sm[ctx]))
    sp = segment_spatial(F, D, s, e) if not mono else dict(t=np.array([]), ild=np.array([]), valid_frac=0)
    c.update({key: sp[key] for key in SPATIAL_KEYS if key in sp})
    vm = (V["t"] >= t0) & (V["t"] < t1)
    vx = V["x"][vm]
    c["yaw_deg"] = float(np.sum(yaw_rate[vm]) / V["fps"]) if vm.any() else np.nan
    c["vis_motion"] = float(np.mean(V["motion_mass"][vm])) if vm.any() else 0.0
    c["vis_valid"] = float(np.isfinite(vx).mean()) if vm.any() else 0.0
    c["vis_trend"] = spearman(V["t"][vm], vx)
    c["av_corr"] = _ild_corr(sp, V["t"][vm], vx)
    c["_sp"], c["_t"] = sp, (t0, t1)
    c["_traj"] = dict(t=sp["t"], ild=sp["ild"], vt=V["t"][vm], vx=vx)
    return c


def _ild_corr(sp, t, x):
    """Rank correlation of the event's ILD (interpolated to times t) with an x trajectory."""
    ok = np.isfinite(sp["ild"])
    if not len(sp["ild"]) or ok.sum() < 4:
        return np.nan
    return spearman(np.interp(t, sp["t"][ok], sp["ild"][ok]), x)


def _semantic_check(c, x, sr, proxy, fps, args, yolo):
    """AudioSet tags of the event and the tracked object of a class that could make the sound."""
    targets = None
    if args.tagger:
        t0, t1 = c["_t"]
        a, b = int(max(0, t0 - 0.5) * sr), int((t1 + 0.5) * sr)
        top, p = semantic.tag_clip(x[a:b].mean(1), sr)
        c["tags"] = "; ".join(f"{label} {q:.2f}" for label, q in top)
        c["music_p"] = semantic.music_probability(p)
        c["music"] = c["music_p"] >= args.music_thr
        c["nuisance"] = top[0][0] in semantic.NUISANCE
        targets = semantic.visible_sources(top, args.tag_min_p, args.exclude_speech)
        c["match_classes"] = ",".join(sorted(targets))
    if yolo is not None:
        Y = semantic.track_largest(yolo, proxy, *c["_t"], fps, targets if args.require_match else None)
        c["yolo_class"], c["yolo_frames"] = Y["cls"], Y["n"]
        c["yolo_trend"] = spearman(Y["t"], Y["x"])
        sp = c["_sp"]
        if Y["n"] >= 4 and len(sp["ild"]) and np.isfinite(sp["ild"]).sum() >= 4:
            c["av_corr_yolo"] = _ild_corr(sp, Y["t"], Y["x"])


def _orientation_check(cands):
    """Audio L/R swapped relative to the image (upside-down mount)? Then strong events correlate negatively."""
    strong = [c["av_corr"] for c in cands if np.isfinite(c.get("av_corr", np.nan))
              and abs(c.get("ild_trend", 0) or 0) > 0.5 and c["vis_valid"] > 0.3]
    if len(strong) >= 3 and np.median(strong) < -0.3:
        note = ("AV correlation is systematically NEGATIVE — audio L/R may be swapped relative to the image "
                "(upside-down mount?). Re-run with --swap-lr.")
        print("[warn] " + note)
        return note
    return ""
