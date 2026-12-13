"""Step 3, matching: which tracked object made the sound in the trim?

Every track is scored over the trim's 100 ms hops, each hop weighted by the sound's amplitude over the background
there (10^(dB/20): the spike counts most, the quiet tail least, as its ILD is the least reliable):
  class     a class that can make the tagged sound (semantic.visible_sources); with no tags, any class may
  coverage  weighted share of the sound during which it is on screen
  side      weighted correlation of the sound's ILD (L-R, + = left) with sin(azimuth) (+ = left) over the hops where
            both exist; with no change in side, the sign of their mean product. Shrunk towards 0 when fewer than
            FULL_HOPS hops back it, so two lucky hops can't decide a match
  loudness  weighted correlation of the sound's level with the box height (closer = bigger = louder)
  near      its largest box within spike_win s of the spike, over the largest of any candidate there: a sound that
            stands far above the street is usually made close to the camera, not by a small figure in the distance
Only tracks on screen within spike_win s of the spike are candidates (a source never seen near its spike can't be
labelled from vision), and only those with near >= min_near (a far figure loses to a close one of an allowed class).
score = 0.25 coverage + 0.3 (side + 1) / 2 + 0.2 (loudness + 1) / 2 + 0.25 near, a missing term counting as 0.5.
The best track wins if it is on screen for >= min_coverage of the sound, is not on the other side (side >= 0), scores
>= min_score and leads the runner-up by >= min_margin (else the clip is 'ambiguous')."""
import numpy as np

from ..semantic import visible_sources
from .vision import on_hops

MIN_HOPS = 4    # fewer hops: no correlation
FULL_HOPS = 8   # the side term gets full weight from this many hops


def _corr(a, b, w):
    ok = np.isfinite(a) & np.isfinite(b) & (w > 0)
    if ok.sum() < MIN_HOPS:
        return np.nan
    a, b, w = a[ok], b[ok], w[ok] / w[ok].sum()
    da, db = a - np.sum(w * a), b - np.sum(w * b)
    va, vb = np.sum(w * da * da), np.sum(w * db * db)
    if va <= 0 or vb <= 0:
        return np.nan
    return float(np.sum(w * da * db) / np.sqrt(va * vb))


def _side(ild, az, w):
    ok = np.isfinite(ild) & np.isfinite(az) & (w > 0)
    if not ok.any():
        return np.nan
    pan = np.sin(np.radians(az))
    c = _corr(ild, pan, w)
    if not np.isfinite(c):
        c = float(np.sign(np.sum(w[ok] * ild[ok] * pan[ok])))
    return c * min(1.0, ok.sum() / FULL_HOPS)


def score_tracks(snd, tracks, w, h, hfov, tags=(), tag_min_p=0.2, spike_win=0.5, min_near=0.5):
    """[(score, track_id, details)] best first, and the classes the tags allow; details hold the per-hop samples
    for the trim."""
    lo, hi = snd["hop_range"]
    centres, ild, level = snd["t"][lo:hi], snd["ild_lr_db"][lo:hi], snd["level_db"][lo:hi]
    wt = np.where(np.isfinite(level), 10 ** (np.nan_to_num(level) / 20), 0.0)
    at_spike = np.abs(centres - snd["spike_s"]) <= spike_win
    allowed = visible_sources(tags, tag_min_p) if tags else set()
    cands = []
    for tid, tr in tracks.items():
        if allowed and tr["cls"] not in allowed:
            continue
        vis, az, el, size, box = on_hops(tr, centres, w, h, hfov)
        if not (vis & at_spike).any():
            continue
        cov = float(np.sum(wt * vis) / wt.sum()) if wt.sum() > 0 else float(vis.mean())
        cands.append((tid, dict(cls=tr["cls"], coverage=cov, side=_side(ild, az, wt),
                                loudness=_corr(level, np.log(size), wt), near_size=float(np.nanmax(size[at_spike])),
                                visible=vis, az=az, el=el, size=size, box=box)))
    biggest = max((d["near_size"] for _, d in cands), default=1.0)
    out = []
    for tid, d in cands:
        d["near"] = d["near_size"] / biggest
        if d["near"] < min_near:
            continue
        s = 0.25 * d["coverage"] + 0.3 * (0.5 if np.isnan(d["side"]) else (d["side"] + 1) / 2) \
            + 0.2 * (0.5 if np.isnan(d["loudness"]) else (d["loudness"] + 1) / 2) + 0.25 * d["near"]
        out.append((s, tid, d))
    out.sort(key=lambda r: -r[0])
    return out, sorted(allowed)


def _rejects(s, d, min_coverage, min_score):
    if d["coverage"] < min_coverage:
        return f"best object ({d['cls']}) on screen for only {100 * d['coverage']:.0f}% of the sound"
    if np.isfinite(d["side"]) and d["side"] < 0:
        return f"best object ({d['cls']}) is on the other side from the sound"
    if s < min_score:
        return f"best object ({d['cls']}) scores {s:.2f} < {min_score}"
    return ""


def pick(scored, min_coverage=0.3, min_score=0.55, min_margin=0.05):
    """(status, track_id, details, margin): status 'labelled' with the best track that passes; 'ambiguous' when the
    runner-up is within min_margin of it (details then hold the reason); 'unmatched' when none passes."""
    if not scored:
        return "unmatched", None, "no object of a class that can make this sound on screen near the spike", 0.0
    for i, (s, tid, d) in enumerate(scored):
        if not _rejects(s, d, min_coverage, min_score):
            d["score"] = s
            others = [r for j, r in enumerate(scored) if j != i]
            margin = s - others[0][0] if others else s
            if margin < min_margin:
                return "ambiguous", tid, (f"{d['cls']} #{tid} ({s:.2f}) and {others[0][2]['cls']} #{others[0][1]} "
                                          f"({others[0][0]:.2f}) fit about equally well"), margin
            return "labelled", tid, d, margin
    return "unmatched", None, _rejects(*scored[0][::2], min_coverage, min_score), 0.0