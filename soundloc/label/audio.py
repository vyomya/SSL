"""Step 1, the sound: the loudest spike, and the span over which that same sound can still be followed.

Everything is measured on time-frequency bins against each bin's own background (its median over the clip, i.e. the
steady street bed), so a sound 3 dB above the street noise in its own bands is still followed after its broadband
level has sunk back into the noise. The recording's fixed left/right lean (median ILD over the clip) is subtracted
before any direction is read off the ILD."""
import numpy as np
from scipy.signal import stft

HOP_S = 0.1  # label resolution: DCASE uses 100 ms frames
EPS = 1e-12


def _spectra(x, sr, fmin, fmax, nfft=1024):
    f, t, zl = stft(x[:, 0], sr, nperseg=nfft, noverlap=nfft // 2)
    _, _, zr = stft(x[:, 1], sr, nperseg=nfft, noverlap=nfft // 2)
    band = (f >= fmin) & (f <= fmax)
    return t, np.abs(zl[band]) ** 2 + EPS, np.abs(zr[band]) ** 2 + EPS


def _hops(t, dur):
    """Index of the 100 ms hop each STFT column falls in, and the hop centres."""
    n = max(1, int(np.ceil(dur / HOP_S)))
    return np.minimum((t / HOP_S).astype(int), n - 1), (np.arange(n) + 0.5) * HOP_S


def _extent(on, k, gap, step):
    """Last 'on' hop reached walking from k in direction step, crossing at most `gap` 'off' hops in a row."""
    i = last = k
    while 0 <= i + step < len(on):
        i += step
        if on[i]:
            last = i
        elif abs(i - last) > gap:
            break
    return last


def follow(x, sr, fmin=250.0, fmax=8000.0, spike_db=6.0, keep_db=3.0, max_gap_s=0.3, max_len_s=10.0,
           bg_pct=50.0, sig_db=10.0):
    """x: (samples, 2). Returns None if nothing rises spike_db above the background, else a dict:
    spike_s, trim (t0, t1), t (hop centres), level_db (the sound's own bands vs background), ild_lr_db (L-R, lean
    removed, + = left; nan where the sound's bands are not active), bias_db (the removed lean, L-R).
    The sound's bands ("signature") are those >= sig_db above background around the spike: in a busy street almost
    every band is a little above background, so a lower bar would follow the street instead of the sound."""
    t, pl, pr = _spectra(x, sr, fmin, fmax)
    p = (pl + pr) / 2
    floor = np.percentile(p, bg_pct, axis=1, keepdims=True)
    snr = 10 * np.log10(p / floor)
    ild = 10 * np.log10(pl / pr)
    bias = float(np.median(ild))
    hop, centres = _hops(t, len(x) / sr)
    n = len(centres)

    # the spike: largest broadband rise over the background, per 100 ms
    rise = 10 * np.log10(p.sum(0) / floor.sum())
    hop_rise = np.full(n, -np.inf)
    np.maximum.at(hop_rise, hop, rise)
    k = int(np.argmax(hop_rise))
    if hop_rise[k] < spike_db:
        return None

    # its signature: the bins that stand well above background around the spike
    near = np.abs(t - centres[k]) <= 0.15
    sig = snr[:, near].mean(1) > sig_db
    if not sig.any():
        sig[:] = True

    level, ild_hop = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        cols = hop == i
        if not cols.any():
            continue
        s = p[sig][:, cols]
        level[i] = 10 * np.log10(s.sum() / (floor[sig].sum() * cols.sum()))
        act = snr[sig][:, cols] > keep_db
        if act.any():
            w = (s / floor[sig]) * act
            ild_hop[i] = float(np.sum(w * (ild[sig][:, cols] - bias)) / w.sum())

    # follow it out from the spike while it stays keep_db above background, bridging gaps up to max_gap_s
    gap = int(round(max_gap_s / HOP_S))
    on = np.nan_to_num(level, nan=-np.inf) >= keep_db
    lo, hi = _extent(on, k, gap, -1), _extent(on, k, gap, +1)
    half = int(round(max_len_s / HOP_S / 2))
    lo, hi = max(lo, k - half), min(hi, k + half)
    ild_hop[~on] = np.nan
    return dict(spike_s=float(centres[k]), spike_db=float(hop_rise[k]), trim=(lo * HOP_S, (hi + 1) * HOP_S),
                t=centres, level_db=level, ild_lr_db=ild_hop, bias_db=bias, hop_range=(lo, hi + 1))