"""Is this audio really stereo? The one stereo audit used by every source (dual-mono is common on the web)."""
import numpy as np

from . import media
from .persist import fnum, r3

EPS = 1e-12
NUM_KEYS = ("side_to_mid_db", "lr_corr", "rms_db_L", "rms_db_R")


def stereo_audit(x, sr):
    """x: (samples, channels). Verdict: mono / duplicated mono / effectively mono / narrow / stereo, plus the
    side-to-mid ratio overall and per second (`_per_s_side_mid`)."""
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


def is_mono(audit):
    return audit["channels"] == 1 or audit["verdict"].startswith(("mono", "effectively"))


def stereo_ok(verdict, allow_narrow=False):
    return verdict == "stereo" or (allow_narrow and str(verdict or "").startswith("stereo"))


def audit_stream(path, stream, max_s, silent_db=-70, max_imbalance_db=20):
    """Audit the first max_s seconds of one ffprobe audio `stream` of `path`, as a flat row: codec, channels, rate,
    verdict, side/mid, L/R corr, RMS and per-second side/mid percentiles. Adds two verdicts stereo_audit can't see:
    'silent' and 'unbalanced (one channel near-dead)'. Returns (row, decoded audio or None, sample rate)."""
    ch, sr = int(stream.get("channels", 0) or 0), int(stream.get("sample_rate", 0) or 48000)
    row = dict(acodec=stream.get("codec_name", ""), channels=ch, sample_rate=sr)
    x = media.decode_audio(path, 2 if ch >= 2 else 1, sr, max_s)
    if len(x) < sr:
        row["verdict"] = "audio too short"
        return row, None, sr
    with np.errstate(invalid="ignore", divide="ignore"):  # a dead/silent channel makes corrcoef divide by 0
        res = stereo_audit(x, sr)
    per_s = res.pop("_per_s_side_mid", None)
    rl, rr = fnum(res.get("rms_db_L")), fnum(res.get("rms_db_R"))
    if rl is not None and rr is not None:
        row.update(rms_db_L=r3(rl), rms_db_R=r3(rr))
        if max(rl, rr) < silent_db:
            res["verdict"] = "silent"
        elif res["verdict"].startswith("stereo") and abs(rl - rr) > max_imbalance_db:
            res["verdict"] = "unbalanced (one channel near-dead)"  # stereo_audit would otherwise call this stereo
    row.update(verdict=res["verdict"], side_to_mid_db=r3(res.get("side_to_mid_db")), lr_corr=r3(res.get("lr_corr")))
    if per_s is not None and len(per_s):
        row.update(zip(("side_mid_p10", "side_mid_p50", "side_mid_p90"),
                       (r3(p) for p in np.percentile(per_s, [10, 50, 90]))))
    return row, x, sr
