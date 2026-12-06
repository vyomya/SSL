"""Audio half of the miner: 10 Hz mel-band features, event detection and per-event spatial trajectories."""
import numpy as np

from .common import EPS, rolling_pct, runs, spearman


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
    """x: (samples, 2). Per 0.1 s frame (pool * hop_s): L/R power and cross-spectrum per mel band, and the GCC-PHAT
    TDOA (us, + = source on the RIGHT) with its peak height."""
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
        ph = ((C / (np.abs(C) + EPS)) * gband).reshape(k, pool, -1).sum(1)
        g = np.fft.irfft(ph, n=n_fft * up, axis=-1)
        g = np.concatenate([g[:, -max_lag:], g[:, :max_lag + 1]], axis=1)  # lags -max..+max
        # With C = XL*conj(XR) a peak at +lag means the left channel is delayed: the source is nearer the RIGHT mic.
        tdoa.append((np.argmax(g, axis=1) - max_lag) / (sr * up) * 1e6)
        gpk.append(g.max(1))  # only used relatively (percentile gate)
    cat = lambda L: np.concatenate(L) if L else np.zeros((0,))
    return dict(Pll=cat(Pll), Prr=cat(Prr), Plr=cat(Plr), tdoa_us=cat(tdoa), gcc_peak=cat(gpk),
                band_hz=centers, frame_s=hop_s * pool)


def detect_events(F, args):
    """Coherent energy excess over a rolling background -> event segments (frame index ranges)."""
    Pll, Prr, Plr = F["Pll"], F["Prr"], F["Plr"]
    fs = 1 / F["frame_s"]
    ker = np.ones(3) / 3  # 0.3 s smoothing of cross-spectra for coherence
    sm = lambda A: np.apply_along_axis(lambda v: np.convolve(v, ker, "same"), 0, A)
    sll, srr = sm(Pll), sm(Prr)
    slr = sm(Plr.real) + 1j * sm(Plr.imag)
    coh = np.clip(np.abs(slr) ** 2 / (sll * srr + EPS), 0, 1)
    logE = 10 * np.log10((Pll + Prr) / 2 + EPS)
    excess = np.clip(logE - rolling_pct(logE, int(args.bg_win * fs) | 1, 30), 0, None)
    ild = 10 * np.log10((sll + EPS) / (srr + EPS)) * -1  # + = right
    hz = F["band_hz"]
    evb = (hz >= args.fmin) & (hz <= args.fmax)
    low = hz < args.fmin
    from scipy.ndimage import median_filter
    score = median_filter((excess[:, evb] * coh[:, evb]).mean(1), 3, mode="nearest")
    E = Pll + Prr
    low_share = E[:, low].sum(1) / (E.sum(1) + EPS)
    wind = low_share * (1 - coh[:, low].mean(1)) if low.any() else np.zeros(len(score))
    med = np.median(score)
    mad = 1.4826 * np.median(np.abs(score - med)) + EPS
    thr = max(args.min_db, med + args.k_mad * mad)
    segs = [[s, e] for s, e in runs(score > 0.6 * thr) if score[s:e].max() > thr]  # hysteresis
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] <= int(args.merge_gap * fs):
            merged[-1][1] = e
        else:
            merged.append([s, e])
    merged = [(s, e) for s, e in merged if (e - s) / fs >= args.min_dur]
    return dict(coh=coh, excess=excess, ild=ild, score=score, wind=wind, thr=thr, segments=merged, evb=evb)


def segment_spatial(F, D, s, e):
    """ILD (coherent, above-background bands) and TDOA trajectories of one event + their summary statistics."""
    ex, coh, ild = D["excess"][s:e], D["coh"][s:e], D["ild"][s:e]
    w = ex * coh * (ex > 3) * (coh > 0.4) * D["evb"][None, :]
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
        out.update(tdoa_med_us=float(np.median(td[tv])),
                   tdoa_range_us=float(np.ptp(np.percentile(td[tv], [10, 90]))))
    return out
