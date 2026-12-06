"""Audio side of the window labeller: inter-channel intensity difference (IID, + = right louder) per second of a
window, summarised into a dominant side.

Two ways to get the per-second IID:
  raw              whole-band RMS of L vs R per second (VGGSound default)
  ego-suppressed   only time-frequency bins that rise above the recording's own steady background (the engine,
                   exhaust, tyres and wind of the vehicle carrying the camera move with it, so they carry no direction)
"""
import numpy as np

SILENCE_RMS = 1e-4     # a second quieter than this on either channel is skipped
IID_DEADZONE_DB = 1.0  # |mean IID| below this -> no side


def read_segment(audio_path, start_sec, duration_sec):
    """(samples, channels) float32 and the sample rate, read with a seek (no full decode)."""
    import soundfile as sf
    with sf.SoundFile(str(audio_path)) as f:
        sr = f.samplerate
        f.seek(int(start_sec * sr))
        return f.read(int(duration_sec * sr), dtype="float32", always_2d=True), sr


def load_audio_segment(audio_path, start_sec, duration_sec):
    """Stereo torch waveform [2, N] for training (mono is duplicated, extra channels dropped)."""
    import torch
    data, sr = read_segment(audio_path, start_sec, duration_sec)
    return as_stereo(torch.from_numpy(data.T)), sr


def as_stereo(waveform):
    if waveform.shape[0] == 1:
        return waveform.repeat(2, 1)
    return waveform[:2]


def summarize_iid(series, num_seconds, deadzone_db=IID_DEADZONE_DB, extra=None, keep_short_series=False):
    """Per-second IID values of one window -> mean, dominant side, consistency, temporal energy."""
    series = np.asarray(series)
    extra = extra or {}
    if len(series) < 2:  # not enough active seconds to trust a side
        return {"mean_iid_db": 0.0, "abs_mean_iid_db": 0.0, "dominant_side": "ambiguous",
                "iid_consistency": 0.0, "iid_per_second": series.tolist() if keep_short_series else [],
                "num_active_windows": int(len(series)), "num_seconds": num_seconds,
                "temporal_iid_energy": 0.0, **extra}
    mean_iid = float(np.mean(series))
    if abs(mean_iid) < deadzone_db:
        side, consistency = "ambiguous", 0.0
    else:
        side = "right" if mean_iid > 0 else "left"
        consistency = float(np.mean(np.sign(series) == (1 if side == "right" else -1)))
    energy = 0.0
    for t in range(2, len(series)):
        energy += abs(series[t - 1] - series[t - 2]) * abs(series[t] - series[t - 1])
    return {"mean_iid_db": mean_iid, "abs_mean_iid_db": abs(mean_iid), "dominant_side": side,
            "iid_consistency": consistency, "iid_per_second": series.tolist(),
            "num_active_windows": int(len(series)), "num_seconds": num_seconds,
            "temporal_iid_energy": float(energy), **extra}


# ----------------------------------------------------------------------------- raw IID
def compute_audio_stats_segment(audio_path, start_sec=0, duration_sec=5, window_sec=1):
    data, sr = read_segment(audio_path, start_sec, duration_sec)
    if data.shape[1] != 2:
        raise RuntimeError("Audio must be stereo")
    left, right = data[:, 0], data[:, 1]
    n = int(sr * window_sec)
    num_windows = len(left) // n
    if num_windows < 3:
        raise RuntimeError("Audio segment too short")
    series = []
    for i in range(num_windows):
        l_rms = np.sqrt(np.mean(left[i * n:(i + 1) * n] ** 2))
        r_rms = np.sqrt(np.mean(right[i * n:(i + 1) * n] ** 2))
        if l_rms < SILENCE_RMS or r_rms < SILENCE_RMS:  # don't inject 0.0 for silent seconds
            continue
        series.append(20 * np.log10(r_rms / l_rms))
    return summarize_iid(np.array(series, dtype=np.float32) if series else [], num_windows)


# ----------------------------------------------------------------------------- ego-suppressed IID
_SPECTRA = {}


def _block_spectra(audio_path, n_fft=2048):
    """Per 1-second block: summed power L/R and summed cross-spectrum per frequency bin (cached per file)."""
    import soundfile as sf
    from numpy.lib.stride_tricks import sliding_window_view
    key = (str(audio_path), n_fft)
    if key in _SPECTRA:
        return _SPECTRA[key]
    x, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    if x.shape[1] < 2:
        raise RuntimeError("Audio must be stereo")
    x = x[:, :2]
    hop, fpb = sr // 50, 50  # exactly 50 frames per second -> blocks stay on the 1 s grid
    win = np.hanning(n_fft).astype(np.float32)
    n_blocks = max(0, (len(x) - n_fft) // (fpb * hop))
    nb = n_fft // 2 + 1
    PL, PR = np.zeros((n_blocks, nb)), np.zeros((n_blocks, nb))
    C = np.zeros((n_blocks, nb), np.complex128)
    for b in range(n_blocks):
        seg = x[b * fpb * hop:((b + 1) * fpb - 1) * hop + n_fft]
        X = np.fft.rfft(sliding_window_view(seg, n_fft, axis=0)[::hop] * win, axis=-1)  # (fpb, 2, bins)
        PL[b] = (np.abs(X[:, 0]) ** 2).sum(0)
        PR[b] = (np.abs(X[:, 1]) ** 2).sum(0)
        C[b] = (X[:, 0] * np.conj(X[:, 1])).sum(0)
    _SPECTRA[key] = dict(sr=sr, freqs=np.fft.rfftfreq(n_fft, 1 / sr), PL=PL, PR=PR, C=C)
    return _SPECTRA[key]


def ego_suppressed_iid_per_second(audio_path, bg_sec=21, bg_pct=20, margin_db=6.0, fmin=300.0, fmax=8000.0,
                                  min_coh=0.5, min_bins=10, rev_band=(40.0, 300.0), rev_db=4.0):
    """Whole-recording table, one row per second:
       iid_db   IID from above-background, coherent bins only (nan if inactive)
       ext_db   mean excess (dB) of those bins over the background
       n_bins   how many bins survived
       rev      the coherent low engine band jumped too (throttle), or the second next to such a jump -> ignored"""
    from scipy.ndimage import percentile_filter
    S = _block_spectra(audio_path)
    PL, PR, C, f = S["PL"], S["PR"], S["C"], S["freqs"]
    eps = 1e-20
    logP = 10 * np.log10((PL + PR) / 2 + eps)
    excess = logP - percentile_filter(logP, bg_pct, size=(bg_sec | 1, 1), mode="nearest")
    coh = np.abs(C) ** 2 / (PL * PR + eps)
    band = (f >= fmin) & (f <= fmax)
    low = (f >= rev_band[0]) & (f < rev_band[1])
    mask = band[None, :] & (excess > margin_db) & (coh > min_coh)
    n_bins = mask.sum(1)
    if low.any():  # coherent (same-in-both-mics) low-band energy: wind is incoherent, the engine is not
        lc = 10 * np.log10(np.abs(C[:, low]).sum(1) + eps)
        rev = (lc - percentile_filter(lc, bg_pct, size=bg_sec | 1, mode="nearest")) > rev_db
        rev = rev | np.r_[False, rev[:-1]] | np.r_[rev[1:], False]
    else:
        rev = np.zeros(len(PL), bool)
    pr, pl = np.where(mask, PR, 0).sum(1), np.where(mask, PL, 0).sum(1)
    ext = np.where(n_bins > 0, np.where(mask, excess, 0).sum(1) / np.maximum(n_bins, 1), 0.0)
    active = (n_bins >= min_bins) & ~rev
    iid = np.where(active, 10 * np.log10((pr + eps) / (pl + eps)), np.nan)
    return dict(iid_db=iid, ext_db=ext, n_bins=n_bins, rev=rev, active=active)


def compute_audio_stats_segment_ego(audio_path, start_sec=0, duration_sec=5, deadzone_db=IID_DEADZONE_DB, **kw):
    """Same keys as compute_audio_stats_segment, ignoring the recording vehicle's own steady noise. Extra keys say
    which seconds were kept."""
    T = ego_suppressed_iid_per_second(audio_path, **kw)
    s0, n = int(start_sec), int(duration_sec)
    if s0 + n > len(T["iid_db"]) or n < 3:
        raise RuntimeError("Audio segment too short")
    sl = slice(s0, s0 + n)
    act = T["active"][sl]
    extra = {"ego_suppressed": True,
             "active_seconds": [int(i) for i in np.where(act)[0]],
             "external_db_per_second": [round(float(v), 2) for v in T["ext_db"][sl]],
             "rev_seconds": [int(i) for i in np.where(T["rev"][sl])[0]]}
    return summarize_iid(T["iid_db"][sl][act], n, deadzone_db, extra, keep_short_series=True)
