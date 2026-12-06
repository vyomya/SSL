"""Small numeric helpers used across the miner."""
import numpy as np

EPS = 1e-12


def spearman(a, b):
    """Rank correlation of the finite pairs (nan with fewer than 5, 0 if either side is constant)."""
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


def rolling_pct(a, win, pct):
    """Running percentile along axis 0 (the background estimate)."""
    from scipy.ndimage import percentile_filter
    return percentile_filter(a, pct, size=(win,) + (1,) * (a.ndim - 1), mode="nearest")


def fmt_t(s):
    return f"{int(s // 60):02d}:{s % 60:05.2f}"


def finite(v):
    return v is not None and not (isinstance(v, float) and not np.isfinite(v))
