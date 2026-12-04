#!/usr/bin/env python3
"""
gopro_seld_mine.py — mine SELD-worthy clips from helmet-mounted GoPro footage.

Stages
  ingest   ffmpeg only: probe streams, decode audio losslessly (FLAC), extract the
           GPMF gyro track, make a small low-fps proxy video. Outputs are small
           enough to copy to a cluster / upload.
  analyze  1) mono/stereo audit of the audio track
           2) event detection: energy excess over a rolling (bike/road/wind)
              background, weighted by inter-channel coherence (wind and handling
              noise are incoherent between mics; real acoustic sources are not)
           3) spatial cues per event: per-band ILD (+ = right louder) and
              GCC-PHAT TDOA trajectories -> panning / L<->R crossing flags
           4) head yaw from the video (and from the gyro, axis auto-calibrated)
           5) ego-motion-compensated residual visual motion -> horizontal
              position trajectory of independently moving things
           6) audio-visual agreement (rank corr of ILD vs visual x), ranking,
              shortlist categories, contact sheets, timeline, HTML index
           Optional: --tagger panns  (AudioSet labels, nuisance filter)
                     --yolo <weights> (object class + box trajectory)
  export   cut shortlisted clips from the ORIGINAL file(s): preview mp4 + 24-bit wav
  run      ingest + analyze + export

Conventions
  ILD_dB  = 10*log10(P_right / P_left)  -> positive means source on the RIGHT
  x_norm  in [-1, 1], -1 = left image edge, +1 = right image edge
  yaw     positive = head turning RIGHT
  If the camera was mounted upside-down (auto-rotated image), audio L/R may be
  swapped relative to the image: use --swap-lr (the report warns when the AV
  correlation is systematically negative).
"""
import argparse
import base64
import csv
import html
import json
import math
import os
import shutil
import struct
import subprocess
import sys

import numpy as np

EPS = 1e-12


# ----------------------------------------------------------------------------- utils
def sh(cmd, capture=False):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-3000:])
        raise RuntimeError("command failed: " + " ".join(cmd[:6]) + " ...")
    return r.stdout if capture else None


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return np.nan
    a, b = a[ok], b[ok]
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def runs(mask):
    """[(start, end_exclusive), ...] of True runs."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def fmt_t(s):
    return f"{int(s // 60):02d}:{s % 60:05.2f}"


# ----------------------------------------------------------------------------- ingest
def ffprobe(path):
    out = sh(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams",
              "-show_format", path], capture=True)
    return json.loads(out)


def parse_gpmf(buf):
    """Minimal GPMF KLV walker. Returns gyro samples (N,3) in rad/s (camera axes as stored)."""
    gyro = []

    def walk(b, ctx):
        i = 0
        while i + 8 <= len(b):
            key = b[i:i + 4]
            if key == b"\x00\x00\x00\x00":
                break
            typ, size = b[i + 4], b[i + 5]
            rep = struct.unpack(">H", b[i + 6:i + 8])[0]
            n = size * rep
            payload = b[i + 8:i + 8 + n]
            if len(payload) < n:
                break
            if typ == 0:  # nested
                walk(payload, {} if key == b"STRM" else ctx)
            elif key == b"SCAL":
                fmt = {ord("s"): ">h", ord("S"): ">H", ord("l"): ">i", ord("L"): ">I",
                       ord("f"): ">f"}.get(typ)
                if fmt:
                    w = struct.calcsize(fmt)
                    ctx["scal"] = np.array([struct.unpack(fmt, payload[k:k + w])[0]
                                            for k in range(0, n, w)], float)
            elif key == b"GYRO" and typ == ord("s"):
                v = np.frombuffer(payload, ">i2").astype(float).reshape(rep, -1)
                sc = ctx.get("scal", np.array([1.0]))
                v = v / (sc if sc.size == v.shape[1] else sc[0])
                gyro.append(v[:, :3])
            i += 8 + ((n + 3) & ~3)

    walk(buf, {})
    return np.concatenate(gyro) if gyro else np.zeros((0, 3))


def ingest(inputs, out, proxy_fps=10, proxy_w=480):
    os.makedirs(out, exist_ok=True)
    probes = [ffprobe(p) for p in inputs]
    durs = [float(p["format"]["duration"]) for p in probes]
    meta = {"inputs": [os.path.abspath(p) for p in inputs], "durations": durs,
            "duration": sum(durs), "streams": []}
    for p in probes[:1]:
        for s in p["streams"]:
            meta["streams"].append({k: s.get(k) for k in (
                "index", "codec_type", "codec_name", "codec_tag_string", "channels",
                "channel_layout", "sample_rate", "width", "height", "avg_frame_rate",
                "bit_rate")} | {"handler": s.get("tags", {}).get("handler_name")})
    if len(inputs) > 1:  # GoPro chapters -> concat demuxer
        lst = os.path.join(out, "concat.txt")
        with open(lst, "w") as f:
            for p in meta["inputs"]:
                f.write(f"file '{p}'\n")
        src = ["-f", "concat", "-safe", "0", "-i", lst]
    else:
        src = ["-i", inputs[0]]
    meta["ffmpeg_src"] = src

    print("[ingest] audio -> audio.flac (lossless decode, original channels/rate)")
    sh(["ffmpeg", "-y", "-v", "error", *src, "-map", "0:a:0", "-c:a", "flac",
        "-sample_fmt", "s32", os.path.join(out, "audio.flac")])
    print(f"[ingest] proxy video -> proxy.mp4 ({proxy_w}px, {proxy_fps} fps)")
    sh(["ffmpeg", "-y", "-v", "error", *src, "-map", "0:v:0", "-vf",
        f"fps={proxy_fps},scale={proxy_w}:-2", "-c:v", "libx264", "-crf", "26",
        "-preset", "veryfast", "-an", os.path.join(out, "proxy.mp4")])

    gyro_all, t_all, t0 = [], [], 0.0
    for path, pr, d in zip(meta["inputs"], probes, durs):
        gs = [s for s in pr["streams"] if s.get("codec_tag_string") == "gpmd"
              or "GoPro MET" in (s.get("tags", {}).get("handler_name") or "")]
        if gs:
            tmp = os.path.join(out, "_gpmf.bin")
            sh(["ffmpeg", "-y", "-v", "error", "-i", path, "-map", f"0:{gs[0]['index']}",
                "-c", "copy", "-f", "rawvideo", tmp])
            g = parse_gpmf(open(tmp, "rb").read())
            os.remove(tmp)
            if len(g):  # GPMF payloads are ~1 s each; linear timing is accurate to a few ms
                gyro_all.append(g)
                t_all.append(t0 + (np.arange(len(g)) + 0.5) * d / len(g))
        t0 += d
    if gyro_all:
        g, t = np.concatenate(gyro_all), np.concatenate(t_all)
        np.savez(os.path.join(out, "gyro.npz"), t=t, gyro=g)
        meta["gyro_rate_hz"] = len(g) / meta["duration"]
        print(f"[ingest] gyro: {len(g)} samples (~{meta['gyro_rate_hz']:.0f} Hz)")
    else:
        print("[ingest] no GPMF gyro track found (fine: yaw is estimated from video)")
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=2)
    return meta


# ----------------------------------------------------------------------------- audio
def mel_fb(sr, n_fft, n_mels=64, fmin=50.0, fmax=None):
    fmax = fmax or min(sr / 2, 16000)
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700.0)
    mel2hz = lambda m: 700 * (10 ** (m / 2595.0) - 1)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n_mels, len(freqs)))
    for m in range(n_mels):
        lo, c, hi = pts[m:m + 3]
        fb[m] = np.clip(np.minimum((freqs - lo) / (c - lo + EPS), (hi - freqs) / (hi - c + EPS)), 0, None)
    return fb, pts[1:-1]


def audio_features(x, sr, hop_s=0.02, n_fft=2048, pool=5, max_lag_ms=1.0, up=4):
    """x: (samples, 2). Returns 10 Hz frame features (pool*hop_s = 0.1 s)."""
    hop = int(round(sr * hop_s))
    win = np.hanning(n_fft).astype(np.float32)
    fb, centers = mel_fb(sr, n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    gband = (freqs >= 300) & (freqs <= 6000)
    n_frames = max(0, (len(x) - n_fft) // hop + 1)
    n_frames -= n_frames % pool
    max_lag = int(round(max_lag_ms * 1e-3 * sr * up))
    Pll, Prr, Plr, tdoa, gpk = [], [], [], [], []
    chunk = 3000
    for f0 in range(0, n_frames, chunk):
        f1 = min(n_frames, f0 + chunk)
        seg = x[f0 * hop:(f1 - 1) * hop + n_fft]
        fr = np.lib.stride_tricks.sliding_window_view(seg, n_fft, axis=0)[::hop]  # (F, 2, n_fft)
        X = np.fft.rfft(fr * win, axis=-1)
        XL, XR = X[:, 0], X[:, 1]
        C = XL * np.conj(XR)
        k = (f1 - f0) // pool
        pl = (np.abs(XL) ** 2).reshape(k, pool, -1).sum(1)
        pr = (np.abs(XR) ** 2).reshape(k, pool, -1).sum(1)
        cc = C.reshape(k, pool, -1).sum(1)
        Pll.append(pl @ fb.T); Prr.append(pr @ fb.T); Plr.append(cc @ fb.T)
        ph = (C / (np.abs(C) + EPS)) * gband
        ph = ph.reshape(k, pool, -1).sum(1)
        g = np.fft.irfft(ph, n=n_fft * up, axis=-1)
        g = np.concatenate([g[:, -max_lag:], g[:, :max_lag + 1]], axis=1)  # lags -max..+max
        idx = np.argmax(g, axis=1)
        # lag>0 means L leads R? With C = XL*conj(XR), peak at +lag => left delayed vs right
        # i.e. source closer to the RIGHT mic. Report tdoa_us: + = right side.
        tdoa.append((idx - max_lag) / (sr * up) * 1e6)
        gpk.append(g.max(1))  # only used relatively (percentile gate)
    cat = lambda L: np.concatenate(L) if L else np.zeros((0,))
    return dict(Pll=cat(Pll), Prr=cat(Prr), Plr=cat(Plr), tdoa_us=cat(tdoa), gcc_peak=cat(gpk),
                band_hz=centers, frame_s=hop_s * pool)


def stereo_audit(x, sr):
    res = {"channels": int(x.shape[1])}
    if x.shape[1] == 1:
        res["verdict"] = "mono (single channel)"
        return res
    L, R = x[:, 0].astype(np.float64), x[:, 1].astype(np.float64)
    M, S = (L + R) / 2, (L - R) / 2
    sm = 10 * np.log10((S ** 2).mean() / ((M ** 2).mean() + EPS) + EPS)
    corr = float(np.corrcoef(L, R)[0, 1])
    per_s = []
    n = sr
    for i in range(0, len(L) - n + 1, n):
        m, s = M[i:i + n], S[i:i + n]
        per_s.append(10 * np.log10((s ** 2).mean() / ((m ** 2).mean() + EPS) + EPS))
    per_s = np.array(per_s)
    res.update(side_to_mid_db=float(sm), lr_corr=corr,
               side_to_mid_db_per_s_p10_p50_p90=[float(v) for v in np.percentile(per_s, [10, 50, 90])],
               rms_db_L=float(10 * np.log10((L ** 2).mean() + EPS)),
               rms_db_R=float(10 * np.log10((R ** 2).mean() + EPS)))
    if np.sqrt((S ** 2).mean()) < 1e-4 * np.sqrt((M ** 2).mean()) + 1e-9:
        res["verdict"] = "mono (identical L/R — duplicated mono)"
    elif sm < -30:
        res["verdict"] = "effectively mono (side channel < -30 dB)"
    elif corr > 0.98:
        res["verdict"] = "stereo but very narrow (L/R corr > 0.98)"
    else:
        res["verdict"] = "stereo"
    res["_per_s_side_mid"] = per_s
    return res


def rolling_pct(a, win, pct):
    from scipy.ndimage import percentile_filter
    size = (win,) + (1,) * (a.ndim - 1)
    return percentile_filter(a, pct, size=size, mode="nearest")


def detect_events(F, args):
    Pll, Prr, Plr = F["Pll"], F["Prr"], F["Plr"]
    fs = 1 / F["frame_s"]
    k = 3  # 0.3 s smoothing of cross-spectra for coherence
    ker = np.ones(k) / k
    sm = lambda A: np.apply_along_axis(lambda v: np.convolve(v, ker, "same"), 0, A)
    sll, srr = sm(Pll), sm(Prr)
    slr = sm(Plr.real) + 1j * sm(Plr.imag)
    coh = np.clip(np.abs(slr) ** 2 / (sll * srr + EPS), 0, 1)
    logE = 10 * np.log10((Pll + Prr) / 2 + EPS)
    bg = rolling_pct(logE, int(args.bg_win * fs) | 1, 30)
    excess = np.clip(logE - bg, 0, None)
    ild = 10 * np.log10((sll + EPS) / (srr + EPS)) * -1  # + = right
    hz = F["band_hz"]
    evb = (hz >= args.fmin) & (hz <= args.fmax)
    low = hz < args.fmin
    score = (excess[:, evb] * coh[:, evb]).mean(1)
    from scipy.ndimage import median_filter
    score = median_filter(score, 3, mode="nearest")
    E = Pll + Prr
    low_share = E[:, low].sum(1) / (E.sum(1) + EPS)
    wind = low_share * (1 - coh[:, low].mean(1)) if low.any() else np.zeros(len(score))
    med = np.median(score)
    mad = 1.4826 * np.median(np.abs(score - med)) + EPS
    thr = max(args.min_db, med + args.k_mad * mad)
    lo_thr = 0.6 * thr
    segs = []
    for s, e in runs(score > lo_thr):
        if score[s:e].max() > thr:
            segs.append([s, e])
    merged = []
    gap = int(args.merge_gap * fs)
    for s, e in segs:
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    merged = [(s, e) for s, e in merged if (e - s) / fs >= args.min_dur]
    return dict(coh=coh, excess=excess, ild=ild, score=score, wind=wind, thr=thr,
                segments=merged, evb=evb)


def segment_spatial(F, D, s, e):
    ex, coh, ild = D["excess"][s:e], D["coh"][s:e], D["ild"][s:e]
    evb = D["evb"]
    w = ex * coh * (ex > 3) * (coh > 0.4) * evb[None, :]
    wsum = w.sum(1)
    ild_f = np.where(wsum > 0, (w * ild).sum(1) / (wsum + EPS), np.nan)
    pk = F["gcc_peak"][s:e]
    td = np.where((pk > np.nanpercentile(F["gcc_peak"], 60)) & (wsum > 0), F["tdoa_us"][s:e], np.nan)
    t = (np.arange(s, e) + 0.5) * F["frame_s"]
    v = np.isfinite(ild_f)
    out = dict(t=t, ild=ild_f, tdoa=td, valid_frac=float(v.mean()))
    if v.sum() >= 4:
        iv, tv = ild_f[v], t[v]
        q = max(1, len(iv) // 4)
        st, en = float(np.mean(iv[:q])), float(np.mean(iv[-q:]))
        out.update(ild_med=float(np.median(iv)), ild_range=float(np.percentile(iv, 90) - np.percentile(iv, 10)),
                   ild_start=st, ild_end=en, ild_delta=en - st, ild_trend=spearman(tv, iv),
                   crosses=bool(abs(st) > 1 and abs(en) > 1 and np.sign(st) != np.sign(en)))
    tv = np.isfinite(td)
    if tv.sum() >= 4:
        out.update(tdoa_med_us=float(np.median(td[tv])), tdoa_range_us=float(np.ptp(np.percentile(td[tv], [10, 90]))))
    return out


# ----------------------------------------------------------------------------- video
def video_pass(proxy, args):
    import cv2
    cap = cv2.VideoCapture(proxy)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    orb = cv2.ORB_create(1500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    NB = 32
    prev = prev_kp = prev_des = None
    rows, cols = [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.GaussianBlur(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        H, W = g.shape
        roi = np.ones_like(g, np.uint8)
        if args.ignore_bottom > 0:
            roi[int(H * (1 - args.ignore_bottom)):] = 0
        if args.ignore_top > 0:
            roi[:int(H * args.ignore_top)] = 0
        kp, des = orb.detectAndCompute(g, roi)
        tx = ty = rot = 0.0
        scale, inl, colv = 1.0, 0.0, np.zeros(NB)
        if prev is not None and des is not None and prev_des is not None and len(kp) > 20:
            m = bf.match(prev_des, des)
            if len(m) > 20:
                p0 = np.float32([prev_kp[i.queryIdx].pt for i in m])
                p1 = np.float32([kp[i.trainIdx].pt for i in m])
                M, mask = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                if M is not None:
                    tx, ty = float(M[0, 2]), float(M[1, 2])
                    scale = float(math.hypot(M[0, 0], M[1, 0]))
                    rot = float(math.degrees(math.atan2(M[1, 0], M[0, 0])))
                    inl = float(mask.mean())
                    # residual-motion on the de-rotated/translated frame
                    wp = cv2.warpAffine(prev, M, (W, H))
                    val = cv2.warpAffine(np.ones_like(prev) * 255, M, (W, H))
                    val = cv2.erode(val, np.ones((9, 9), np.uint8)) > 0
                    d = (cv2.absdiff(g, wp) > args.diff_thr) & val & (roi > 0)
                    colv = d.reshape(H, NB, -1).mean(axis=(0, 2)) if W % NB == 0 else \
                        np.array([d[:, int(i * W / NB):int((i + 1) * W / NB)].mean() for i in range(NB)])
        rows.append((tx, ty, rot, scale, inl))
        cols.append(colv)
        prev, prev_kp, prev_des = g, kp, des
    cap.release()
    rows = np.array(rows) if rows else np.zeros((0, 5))
    cols = np.array(cols) if cols else np.zeros((0, NB))
    n = len(rows)
    t = (np.arange(n) + 0.5) / fps
    W = int(cv2.VideoCapture(proxy).get(cv2.CAP_PROP_FRAME_WIDTH))
    yaw_rate = -rows[:, 0] * (args.hfov / max(W, 1)) * fps  # deg/s, + = turning right
    base = rolling_pct(cols, int(10 * fps) | 1, 30) if n else cols
    exc = np.clip(cols - base, 0, None)
    centers = (np.arange(NB) + 0.5) / NB * 2 - 1
    mass = exc.sum(1)
    x = np.where(mass > args.vis_min_mass, (exc * centers).sum(1) / (mass + EPS), np.nan)
    return dict(t=t, fps=fps, tx=rows[:, 0] if n else rows, inlier=rows[:, 4] if n else rows,
                yaw_rate=yaw_rate, motion_mass=mass, x=x, width=W)


def gyro_yaw(workdir, V):
    p = os.path.join(workdir, "gyro.npz")
    if not os.path.exists(p) or len(V["t"]) < 20:
        return None
    z = np.load(p)
    gt, g = z["t"], np.degrees(z["gyro"])
    gi = np.stack([np.interp(V["t"], gt, g[:, a]) for a in range(3)], 1)
    vy = V["yaw_rate"]
    ok = np.isfinite(vy) & (V["inlier"] > 0.3)
    cs = [np.corrcoef(gi[ok, a], vy[ok])[0, 1] if ok.sum() > 20 else 0 for a in range(3)]
    a = int(np.nanargmax(np.abs(cs)))
    return dict(axis=a, corr=float(cs[a]), yaw_rate=gi[:, a] * np.sign(cs[a]),
                reliable=bool(abs(cs[a]) > 0.3))


# ----------------------------------------------------------------------------- optional models
NUISANCE = {"Wind", "Wind noise (microphone)", "Rustle", "Rustling leaves", "Bicycle", "Bird",
            "Bird vocalization, bird call, bird song", "Chirp, tweet", "Insect", "Cricket",
            "Silence", "Outside, rural or natural", "Noise", "Environmental noise", "Static",
            "Mechanisms", "Clicking", "Tick", "Rain", "Water", "Stream", "Breathing",
            "Pink noise", "White noise", "Hum", "Mains hum", "Microphone"}


def load_tagger(name):
    if name != "panns":
        return None
    from panns_inference import AudioTagging, labels  # pip install panns_inference torch
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        dev = "cpu"
    return AudioTagging(checkpoint_path=None, device=dev), labels


def tag_clip(tagger, mono, sr):
    """Returns (top-5 [(label, p)], full probability vector)."""
    from scipy.signal import resample_poly
    model, labels = tagger
    g = math.gcd(32000, sr)
    y = resample_poly(mono, 32000 // g, sr // g).astype(np.float32)
    clipwise, _ = model.inference(y[None, :])
    p = clipwise[0]
    top = np.argsort(p)[::-1][:5]
    return [(labels[i], float(p[i])) for i in top], p


# AudioSet label (PANNs naming) -> COCO classes YOLO can see producing that sound. A sound whose labels map
# to nothing here (music, wind, an unmapped class) can never be visually confirmed under --require-match.
_SEM_GROUPS = [
    ({"car", "truck", "bus", "motorcycle"},
     ["Vehicle", "Motor vehicle (road)", "Car", "Car passing by", "Truck", "Bus", "Motorcycle",
      "Traffic noise, roadway noise", "Engine", "Idling", "Accelerating, revving, vroom",
      "Vehicle horn, car horn, honking", "Toot", "Air brake", "Air horn, truck horn", "Reversing beeps",
      "Skidding", "Tire squeal", "Race car, auto racing", "Light engine (high frequency)",
      "Medium engine (mid frequency)", "Heavy engine (low frequency)", "Engine starting",
      "Emergency vehicle", "Siren", "Police car (siren)", "Ambulance (siren)", "Fire engine, fire truck (siren)"]),
    ({"train"}, ["Train", "Rail transport", "Railroad car, train wagon", "Train wheels squealing", "Train horn",
                 "Train whistle", "Subway, metro, underground"]),
    ({"airplane"}, ["Aircraft", "Aircraft engine", "Fixed-wing aircraft, airplane", "Jet engine",
                    "Propeller, airscrew", "Helicopter"]),
    ({"boat"}, ["Boat, Water vehicle", "Motorboat, speedboat", "Ship", "Sailboat, sailing ship",
                "Rowboat, canoe, kayak"]),
    # speech counts only when a visible, tracked person moves with it (the filmer's own voice cannot)
    ({"person"}, ["Speech", "Male speech, man speaking", "Female speech, woman speaking",
                  "Child speech, kid speaking", "Conversation", "Narration, monologue", "Babbling", "Shout",
                  "Bellow", "Yell", "Children shouting", "Screaming", "Laughter", "Crowd",
                  "Hubbub, speech noise, speech babble", "Chatter", "Cheering", "Applause", "Clapping", "Chant",
                  "Whistling", "Walk, footsteps", "Run"]),
    ({"dog"}, ["Dog", "Bark", "Yip", "Howl", "Bow-wow", "Growling", "Whimper (dog)"]),
    ({"cat"}, ["Cat", "Meow", "Purr", "Hiss", "Caterwaul"]),
    ({"horse"}, ["Horse", "Clip-clop", "Neigh, whinny"]),
    ({"cow"}, ["Cattle, bovinae", "Moo", "Cowbell"]),
    ({"sheep"}, ["Sheep", "Bleat"]),
]
SEMANTIC = {}
for _cls, _labs in _SEM_GROUPS:
    for _lab in _labs:
        SEMANTIC.setdefault(_lab, set()).update(_cls)


def match_targets(top, min_p):
    """COCO classes that could be the visible source of the tagged sound."""
    out = set()
    for lab, p in top:
        if p >= min_p and lab in SEMANTIC:
            out |= SEMANTIC[lab]
    return out


YOLO_KEEP = {"person", "bicycle", "car", "motorcycle", "bus", "truck", "train", "dog", "horse",
             "bird", "cat", "cow", "sheep", "airplane", "boat"}


def yolo_segment(model, proxy, t0, t1, fps, targets=None):
    """Track the largest box per frame. With `targets`, only those classes count (every frame is used,
    since short events need >= 5 points for a rank correlation)."""
    import cv2
    keep = YOLO_KEEP if targets is None else targets
    if not keep:
        return dict(t=np.array([]), x=np.array([]), cls="", n=0)
    step = 2 if targets is None else 1
    cap = cv2.VideoCapture(proxy)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
    xs, ts, cls = [], [], {}
    for i in range(int((t1 - t0) * fps)):
        ok, fr = cap.read()
        if not ok:
            break
        if i % step:
            continue
        r = model(fr, verbose=False)[0]
        best, area = None, 0
        for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            name = r.names[c]
            if name not in keep:
                continue
            a = (b[2] - b[0]) * (b[3] - b[1])
            if a > area:
                best, area = (b, name), a
        if best:
            b, name = best
            xs.append(((b[0] + b[2]) / 2) / fr.shape[1] * 2 - 1)
            ts.append(t0 + i / fps)
            cls[name] = cls.get(name, 0) + 1
    cap.release()
    return dict(t=np.array(ts), x=np.array(xs),
                cls=max(cls, key=cls.get) if cls else "", n=len(xs))


# ----------------------------------------------------------------------------- analyze
def analyze(workdir, args):
    import soundfile as sf
    meta = json.load(open(os.path.join(workdir, "meta.json")))
    x, sr = sf.read(os.path.join(workdir, "audio.flac"), dtype="float32", always_2d=True)
    if args.swap_lr and x.shape[1] == 2:
        x = x[:, ::-1].copy()
    audit = stereo_audit(x, sr)
    per_s_sm = audit.pop("_per_s_side_mid", None)
    print(f"[audio] {audit['channels']} ch @ {sr} Hz — {audit['verdict']}")
    mono = audit["channels"] == 1 or audit["verdict"].startswith(("mono", "effectively"))
    xs = x if x.shape[1] == 2 else np.repeat(x, 2, 1)
    F = audio_features(xs, sr)
    D = detect_events(F, args)
    fs = 1 / F["frame_s"]
    print(f"[audio] {len(D['segments'])} candidate events (threshold {D['thr']:.1f} dB coherent excess)")

    print("[video] ego-motion + residual motion pass on proxy ...")
    V = video_pass(os.path.join(workdir, "proxy.mp4"), args)
    G = gyro_yaw(workdir, V)
    if G:
        print(f"[gyro] yaw axis = {G['axis']} (corr with video yaw {G['corr']:+.2f}, "
              f"{'reliable' if G['reliable'] else 'NOT reliable, using video yaw'})")
    yaw_rate = G["yaw_rate"] if G and G["reliable"] else V["yaw_rate"]

    tagger = load_tagger(args.tagger) if args.tagger else None
    yolo = None
    if args.yolo:
        from ultralytics import YOLO
        yolo = YOLO(args.yolo)
    if args.require_match and (tagger is None or yolo is None):
        raise SystemExit("--require-match needs --tagger panns and --yolo <weights>")

    os.makedirs(os.path.join(workdir, "sheets"), exist_ok=True)
    cands = []
    for k, (s, e) in enumerate(D["segments"]):
        t0, t1 = s / fs, e / fs
        c = dict(id=f"ev{k:03d}", start=round(t0, 2), end=round(t1, 2), dur=round(t1 - t0, 2),
                 salience_db=float(np.mean(D["score"][s:e])), peak_db=float(D["score"][s:e].max()),
                 coherence=float(D["coh"][s:e][:, D["evb"]].mean()),
                 wind_idx=float(np.mean(D["wind"][s:e])))
        if per_s_sm is not None and len(per_s_sm):
            # Hero7 "Auto" mic mode drops to one mic in wind -> stereo collapses. Judge from the
            # 3 s of background either side (a centred source legitimately has a tiny side channel).
            ctx = np.r_[np.arange(int(t0) - 3, int(t0)), np.arange(int(math.ceil(t1)), int(math.ceil(t1)) + 3)]
            ctx = ctx[(ctx >= 0) & (ctx < len(per_s_sm))]
            if len(ctx):
                c["side_mid_db"] = float(np.median(per_s_sm[ctx]))
        sp = segment_spatial(F, D, s, e) if not mono else dict(t=np.array([]), ild=np.array([]), valid_frac=0)
        for key in ("ild_med", "ild_range", "ild_start", "ild_end", "ild_delta", "ild_trend",
                    "crosses", "tdoa_med_us", "tdoa_range_us", "valid_frac"):
            if key in sp:
                c[key] = sp[key]
        vm = (V["t"] >= t0) & (V["t"] < t1)
        c["yaw_deg"] = float(np.sum(yaw_rate[vm]) / V["fps"]) if vm.any() else np.nan
        c["vis_motion"] = float(np.mean(V["motion_mass"][vm])) if vm.any() else 0.0
        vx = V["x"][vm]
        c["vis_valid"] = float(np.isfinite(vx).mean()) if vm.any() else 0.0
        c["vis_trend"] = spearman(V["t"][vm], vx)
        av = np.nan
        if len(sp["ild"]) and np.isfinite(sp["ild"]).sum() >= 4:
            ok = np.isfinite(sp["ild"])
            ild_v = np.interp(V["t"][vm], sp["t"][ok], sp["ild"][ok])
            av = spearman(ild_v, vx)
        c["av_corr"] = av
        # with --require-match the models only run on panning events: nothing else can become A
        need_models = not args.require_match or (not mono and c.get("ild_range", 0) >= args.pan_db
                                                 and abs(c.get("ild_trend") or 0) >= 0.5)
        targets = None
        if tagger is not None and need_models:
            a, b = int(max(0, t0 - 0.5) * sr), int((t1 + 0.5) * sr)
            top, p = tag_clip(tagger, x[a:b].mean(1), sr)
            c["tags"] = "; ".join(f"{l} {q:.2f}" for l, q in top)
            c["music_p"] = float(p[list(tagger[1]).index("Music")]) if "Music" in tagger[1] else 0.0
            c["music"] = c["music_p"] >= args.music_thr
            c["nuisance"] = top[0][0] in NUISANCE
            targets = match_targets(top, args.tag_min_p)
            c["match_classes"] = ",".join(sorted(targets))
        if yolo is not None and need_models:
            Y = yolo_segment(yolo, os.path.join(workdir, "proxy.mp4"), t0, t1, V["fps"],
                             targets if args.require_match else None)
            c["yolo_class"], c["yolo_frames"] = Y["cls"], Y["n"]
            c["yolo_trend"] = spearman(Y["t"], Y["x"])
            if len(sp["ild"]) and np.isfinite(sp["ild"]).sum() >= 4 and Y["n"] >= 4:
                ok = np.isfinite(sp["ild"])
                c["av_corr_yolo"] = spearman(np.interp(Y["t"], sp["t"][ok], sp["ild"][ok]), Y["x"])
        classify(c, args, mono)
        c["_traj"] = dict(t=sp["t"], ild=sp["ild"], vt=V["t"][vm], vx=vx)
        cands.append(c)

    # global L/R orientation sanity check
    strong = [c["av_corr"] for c in cands if np.isfinite(c.get("av_corr", np.nan))
              and abs(c.get("ild_trend", 0) or 0) > 0.5 and c["vis_valid"] > 0.3]
    orient_note = ""
    if len(strong) >= 3 and np.median(strong) < -0.3:
        orient_note = ("AV correlation is systematically NEGATIVE — audio L/R may be swapped "
                       "relative to the image (upside-down mount?). Re-run with --swap-lr.")
        print("[warn] " + orient_note)

    cands.sort(key=lambda c: -c["rank"])
    if not args.no_report:
        for c in cands:
            sheet(workdir, c, x, sr, F, D, V)
    write_outputs(workdir, meta, audit, per_s_sm, cands, F, D, V, yaw_rate, G, orient_note, args, sr)
    return cands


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
    is_pan = (not mono and c.get("ild_range", 0) >= args.pan_db and abs(c.get("ild_trend") or 0) >= 0.5)
    if c.get("music"):
        cat = "R: music"
    elif c.get("nuisance"):
        cat = "R: nuisance (tagger)"
    elif c["wind_idx"] > 0.35 or c["coherence"] < 0.3:
        cat = "R: wind/handling (incoherent)"
    elif not mono and c.get("side_mid_db", 0) < -25:
        cat = "R: stereo collapsed here (wind mic mode?)"
    elif is_pan and av > 0.4:
        cat = ("A: visible source matches sound" if args.require_match
               else "A: moving source, audio+visual agree")
    elif is_pan and abs(c.get("yaw_deg") or 0) > args.yaw_deg:
        cat = "B2: panning, likely head turn"
    elif is_pan:
        cat = "B: panning audio, no visual confirmation"
    else:
        cat = "C: static/centred event"
    c["category"] = cat
    c["shortlist"] = cat[0] in "AB"


def sheet(workdir, c, x, sr, F, D, V):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cap = cv2.VideoCapture(os.path.join(workdir, "proxy.mp4"))
    thumbs = []
    for tt in np.linspace(c["start"], c["end"], 6):
        cap.set(cv2.CAP_PROP_POS_MSEC, tt * 1000)
        ok, fr = cap.read()
        thumbs.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if ok else np.zeros((10, 10, 3), np.uint8))
    cap.release()
    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(4, 6, height_ratios=[1.3, 1, 1, 1], hspace=0.55)
    for i, (im, tt) in enumerate(zip(thumbs, np.linspace(c["start"], c["end"], 6))):
        ax = fig.add_subplot(gs[0, i]); ax.imshow(im); ax.set_axis_off(); ax.set_title(fmt_t(tt), fontsize=8)
    fs = 1 / F["frame_s"]
    a, b = int(max(0, c["start"] - 2) * fs), int((c["end"] + 2) * fs)
    tt = (np.arange(a, b) + 0.5) / fs
    ax = fig.add_subplot(gs[1, :])
    ax.plot(tt, D["score"][a:b], lw=1, color="#333"); ax.axhline(D["thr"], ls="--", lw=0.8, color="#c44")
    ax.axvspan(c["start"], c["end"], color="#f2c94c", alpha=0.25)
    ax.set_ylabel("coherent\nexcess dB", fontsize=8)
    ax = fig.add_subplot(gs[2, :], sharex=ax)
    tr = c["_traj"]
    if len(tr["ild"]):
        ax.plot(tr["t"], tr["ild"], "o-", ms=3, lw=1, color="#2f6db3", label="ILD (+ = right)")
    ax.axhline(0, lw=0.6, color="#999"); ax.set_ylabel("ILD dB", fontsize=8); ax.legend(fontsize=7, loc="upper left")
    ax = fig.add_subplot(gs[3, :], sharex=ax)
    ax.plot(tr["vt"], tr["vx"], "o-", ms=3, lw=1, color="#b3452f", label="visual motion x (+ = right)")
    ax.set_ylim(-1.05, 1.05); ax.axhline(0, lw=0.6, color="#999")
    ax.set_ylabel("x", fontsize=8); ax.set_xlabel("time (s)", fontsize=8); ax.legend(fontsize=7, loc="upper left")
    f = lambda v, p="{:+.2f}": "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else p.format(v)
    fig.suptitle(f"{c['id']}  {fmt_t(c['start'])}–{fmt_t(c['end'])}   [{c['category']}]   "
                 f"ILD range {f(c.get('ild_range'), '{:.1f}')} dB, trend {f(c.get('ild_trend'))}, "
                 f"AV corr {f(c.get('av_corr'))}, yaw {f(c.get('yaw_deg'), '{:+.0f}')}°"
                 + (f"\n{c['tags']}" if c.get("tags") else ""), fontsize=9)
    p = os.path.join(workdir, "sheets", f"{c['id']}.png")
    fig.savefig(p, dpi=90, bbox_inches="tight"); plt.close(fig)
    c["sheet"] = os.path.relpath(p, workdir)


def write_outputs(workdir, meta, audit, per_s_sm, cands, F, D, V, yaw_rate, G, orient_note, args, sr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fs = 1 / F["frame_s"]
    t = (np.arange(len(D["score"])) + 0.5) / fs
    fig, axs = plt.subplots(5, 1, figsize=(15, 9), sharex=True)
    axs[0].plot(t, D["score"], lw=0.7, color="#333"); axs[0].axhline(D["thr"], ls="--", color="#c44", lw=0.8)
    for c in cands:
        col = {"A": "#27ae60", "B": "#2f80ed", "C": "#bbbbbb", "R": "#eb5757"}[c["category"][0]]
        for ax in axs:
            ax.axvspan(c["start"], c["end"], color=col, alpha=0.18, lw=0)
        axs[0].text(c["start"], D["score"].max() * 0.95, c["id"][2:], fontsize=6)
    axs[0].set_ylabel("coherent\nexcess dB")
    ildb = np.where(D["excess"][:, D["evb"]].mean(1) > 1,
                    np.nanmedian(D["ild"][:, D["evb"]], 1), np.nan)
    axs[1].plot(t, ildb, lw=0.6, color="#2f6db3"); axs[1].axhline(0, color="#999", lw=0.5)
    axs[1].set_ylabel("broadband\nILD dB")
    axs[2].plot(t, D["wind"], lw=0.6, color="#8e44ad"); axs[2].set_ylabel("wind idx")
    if per_s_sm is not None:
        ax2 = axs[2].twinx(); ax2.plot(np.arange(len(per_s_sm)) + 0.5, per_s_sm, lw=0.8, color="#e67e22")
        ax2.set_ylabel("side/mid dB", color="#e67e22", fontsize=8)
    axs[3].plot(V["t"], np.cumsum(yaw_rate) / V["fps"], lw=0.8, color="#16a085"); axs[3].set_ylabel("head yaw °\n(cumulative)")
    axs[4].plot(V["t"], V["x"], ".", ms=1.5, color="#b3452f"); axs[4].set_ylim(-1.05, 1.05)
    axs[4].set_ylabel("visual\nmotion x"); axs[4].set_xlabel("time (s)")
    fig.suptitle("Timeline — green: A (AV-consistent moving source), blue: B (panning audio), grey: C (static), red: rejected", fontsize=10)
    fig.savefig(os.path.join(workdir, "timeline.png"), dpi=90, bbox_inches="tight"); plt.close(fig)

    keys = ["id", "category", "shortlist", "rank", "start", "end", "dur", "salience_db", "peak_db",
            "coherence", "wind_idx", "side_mid_db", "ild_med", "ild_start", "ild_end", "ild_delta", "ild_range",
            "ild_trend", "crosses", "tdoa_med_us", "tdoa_range_us", "valid_frac", "yaw_deg",
            "vis_motion", "vis_valid", "vis_trend", "av_corr", "yolo_class", "yolo_trend",
            "av_corr_yolo", "yolo_frames", "tags", "music_p", "match_classes", "nuisance", "pan_score", "sheet"]
    with open(os.path.join(workdir, "candidates.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        for c in cands:
            w.writerow({k: (round(v, 3) if isinstance(v, float) and np.isfinite(v) else
                            ("" if isinstance(v, float) else v)) for k, v in c.items() if k in keys})
    summary = dict(source=meta["inputs"], duration_s=meta["duration"], sample_rate=sr, audio=audit,
                   gyro=None if not G else {k: G[k] for k in ("axis", "corr", "reliable")},
                   n_candidates=len(cands),
                   by_category={k: sum(c["category"] == k for c in cands) for k in sorted({c["category"] for c in cands})},
                   orientation_warning=orient_note, threshold_db=D["thr"], params=vars(args))
    json.dump(summary, open(os.path.join(workdir, "summary.json"), "w"), indent=2, default=str)

    def img(p):
        return "data:image/png;base64," + base64.b64encode(open(os.path.join(workdir, p), "rb").read()).decode()
    rows = []
    for c in (cands if not args.no_report else []):
        clip = f"clips/{c['id']}.mp4"
        vid = f'<video src="{clip}" controls preload="none" width="420"></video>' if c["shortlist"] else ""
        mets = " · ".join(f"{k} {c[k]:.2f}" if isinstance(c.get(k), float) and np.isfinite(c[k]) else f"{k} {c[k]}"
                          for k in ("rank", "salience_db", "coherence", "ild_range", "ild_trend", "av_corr",
                                    "yaw_deg", "wind_idx") if k in c)
        rows.append(f'<section class="{c["category"][0]}"><h3>{c["id"]} · {fmt_t(c["start"])}–{fmt_t(c["end"])} '
                    f'· {html.escape(c["category"])}</h3><p>{html.escape(mets)}'
                    f'{"<br>" + html.escape(c["tags"]) if c.get("tags") else ""}</p>'
                    f'<img src="{img(c["sheet"])}" width="100%">{vid}</section>')
    page = f"""<!doctype html><meta charset="utf-8"><title>SELD clip mining</title>
<style>body{{font:14px system-ui;max-width:1200px;margin:2em auto;padding:0 1em}}section{{border-left:5px solid #ccc;padding:.2em 1em;margin:1.5em 0}}
.A{{border-color:#27ae60}}.B{{border-color:#2f80ed}}.R{{border-color:#eb5757;opacity:.7}}pre{{background:#f6f6f6;padding:1em;overflow:auto}}</style>
<h1>SELD clip mining — {html.escape(os.path.basename(meta['inputs'][0]))}</h1>
<pre>{html.escape(json.dumps({k: summary[k] for k in ('duration_s', 'sample_rate', 'audio', 'gyro', 'by_category', 'orientation_warning')}, indent=2, default=str))}</pre>
<img src="{img('timeline.png')}" width="100%">{''.join(rows)}"""
    open(os.path.join(workdir, "index.html"), "w").write(page)
    print(f"[out] candidates.csv, summary.json, timeline.png, sheets/, index.html in {workdir}")
    for k, v in summary["by_category"].items():
        print(f"      {v:3d}  {k}")


# ----------------------------------------------------------------------------- export
def export(workdir, top, pad):
    import soundfile as sf
    meta = json.load(open(os.path.join(workdir, "meta.json")))
    rows = list(csv.DictReader(open(os.path.join(workdir, "candidates.csv"))))
    rows = [r for r in rows if r["shortlist"] == "True"][:top]
    os.makedirs(os.path.join(workdir, "clips"), exist_ok=True)
    x, sr = sf.read(os.path.join(workdir, "audio.flac"), dtype="float32", always_2d=True)
    src = meta["ffmpeg_src"]
    if not all(os.path.exists(p) for p in meta["inputs"]):
        print("[export] original video not found here — exporting WAVs + proxy-based previews only")
        src = ["-i", os.path.join(workdir, "proxy.mp4")]
        has_orig = False
    else:
        has_orig = True
    for r in rows:
        s = max(0.0, float(r["start"]) - pad)
        e = min(meta["duration"], float(r["end"]) + pad)
        sf.write(os.path.join(workdir, "clips", f"{r['id']}.wav"), x[int(s * sr):int(e * sr)], sr, subtype="PCM_24")
        out = os.path.join(workdir, "clips", f"{r['id']}.mp4")
        if has_orig:
            cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{s:.3f}", *src, "-t", f"{e - s:.3f}",
                   "-map", "0:v:0", "-map", "0:a:0", "-vf", "scale=-2:720"]
        else:
            cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{s:.3f}", *src,
                   "-i", os.path.join(workdir, "clips", f"{r['id']}.wav"), "-t", f"{e - s:.3f}",
                   "-map", "0:v:0", "-map", "1:a:0"]
        cmd += ["-c:a", "aac", "-b:a", "256k", "-c:v", "libx264", "-crf", "22", "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-shortest", out]
        sh(cmd)
        print(f"[export] {r['id']}  {fmt_t(s)}–{fmt_t(e)}  {r['category']}")
    print(f"[export] {len(rows)} clips -> {os.path.join(workdir, 'clips')}")


# ----------------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def an_args(p):
        p.add_argument("--fmin", type=float, default=250, help="event band low edge Hz (wind lives below)")
        p.add_argument("--fmax", type=float, default=8000)
        p.add_argument("--bg-win", type=float, default=15, help="rolling background window, s")
        p.add_argument("--k-mad", type=float, default=3.0, help="threshold = median + k*MAD")
        p.add_argument("--min-db", type=float, default=2.0, help="absolute min threshold (coherent dB)")
        p.add_argument("--merge-gap", type=float, default=1.0)
        p.add_argument("--min-dur", type=float, default=0.5)
        p.add_argument("--pan-db", type=float, default=3.0, help="min ILD p10-p90 range to call it panning")
        p.add_argument("--yaw-deg", type=float, default=25, help="head-turn threshold during an event")
        p.add_argument("--hfov", type=float, default=118, help="horizontal FOV deg (Hero7 Wide ~118)")
        p.add_argument("--ignore-bottom", type=float, default=0.12, help="mask bottom fraction (helmet/bars)")
        p.add_argument("--ignore-top", type=float, default=0.0)
        p.add_argument("--diff-thr", type=int, default=22)
        p.add_argument("--vis-min-mass", type=float, default=0.01)
        p.add_argument("--swap-lr", action="store_true")
        p.add_argument("--tagger", choices=["panns"], help="AudioSet tagging (needs torch + panns_inference)")
        p.add_argument("--yolo", help="ultralytics weights, e.g. yolo11n.pt")
        p.add_argument("--no-report", action="store_true",
                       help="skip per-event contact sheets + HTML cards (batch mode: tables only)")
        p.add_argument("--require-match", action="store_true",
                       help="A only if a YOLO-tracked object of a class that makes the tagged sound moves with it "
                            "(needs --tagger panns --yolo W)")
        p.add_argument("--music-thr", type=float, default=0.5, help="event P(Music) at/above this -> 'R: music'")
        p.add_argument("--tag-min-p", type=float, default=0.2, help="min tag probability for sound->object matching")
        p.add_argument("--min-track-frames", type=int, default=5, help="min frames the matched object is tracked")

    p = sub.add_parser("ingest"); p.add_argument("inputs", nargs="+"); p.add_argument("-o", "--out", required=True)
    p = sub.add_parser("analyze"); p.add_argument("workdir"); an_args(p)
    p = sub.add_parser("export"); p.add_argument("workdir"); p.add_argument("--top", type=int, default=30)
    p.add_argument("--pad", type=float, default=1.0)
    p = sub.add_parser("run"); p.add_argument("inputs", nargs="+"); p.add_argument("-o", "--out", required=True)
    an_args(p); p.add_argument("--top", type=int, default=30); p.add_argument("--pad", type=float, default=1.0)
    a = ap.parse_args()
    if a.cmd == "ingest":
        ingest(a.inputs, a.out)
    elif a.cmd == "analyze":
        analyze(a.workdir, a)
    elif a.cmd == "export":
        export(a.workdir, a.top, a.pad)
    else:
        ingest(a.inputs, a.out); analyze(a.out, a); export(a.out, a.top, a.pad)


if __name__ == "__main__":
    main()