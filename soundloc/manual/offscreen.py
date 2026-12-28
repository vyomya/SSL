"""Can the labeller tell when a sound comes from off screen? Tested on the clips you checked with verify.

  python -m soundloc.manual.offscreen --work out/auto_london

Takes the labels soundloc.label gave as is, and compares those you marked right with those you marked "not on screen".
Each cue below has its expected direction fixed beforehand, so a cue can't look good by pointing the wrong way:
  higher when right   score, margin, coverage, side, loudness (the matcher's own terms), box_height (of the picked
                      object at the spike: a close source fills more of the frame), spike_db
  lower when right    ild_abs (a sound far off to one side is likely out of view), peak_gap (seconds between the
                      sound's loudest moment and the object's biggest box: a passing vehicle peaks in both together)
AUC: the chance that a right label beats an off-screen one on that cue; 0.5 = useless, 1 = perfect.
The gate: best single cue + cut-off, chosen without the clip it is tested on (leave one out), so the 'with the gate'
numbers are not fitted to themselves. The p value is how often shuffled answers give a best cue at least as good.
Writes offscreen.md and offscreen.csv (one row per clip) to --save; changes nothing else.
"""
import argparse
import csv
import os
import sys
from collections import Counter

import numpy as np

from ..label import match
from ..label.audio import follow
from ..persist import r3
from .__main__ import build_parser
from .compare import SR
from .evaluate import wilson
from .prepare import load_tracks
from .server import _read
from .verify import answer_path, clip_dirs, outcome

CUES = dict(score=1, margin=1, coverage=1, side=1, loudness=1, box_height=1, spike_db=1, ild_abs=-1, peak_gap=-1)
UNSURE = "can't tell"
MIN_EACH = 5  # fewer right or off-screen labels than this: no test


def cues(d, run, au, a):
    """The cues of the label soundloc.label gave, measured again from the clip; None if it now picks another track."""
    import soundfile as sf
    x, _ = sf.read(os.path.join(d, "mix.wav"), dtype="float32", always_2d=True)
    tracks, w, h = load_tracks(d)
    snd = follow(x, SR, a.fmin, a.fmax, a.spike_db, a.keep_db, a.max_gap, a.max_len, a.bg_pct, a.sig_db)
    if snd is None:
        return None
    scored, _ = match.score_tracks(snd, tracks, w, h, au["hfov"], [tuple(t) for t in au["tags"]], a.tag_min_p,
                                   a.spike_win, a.min_near)
    status, tid, t, margin = match.pick(scored, a.min_coverage, a.min_score, a.min_margin)
    if status != "labelled" or tid != run["track_id"]:
        return None
    lo, hi = snd["hop_range"]
    level, ild, c = snd["level_db"][lo:hi], snd["ild_lr_db"][lo:hi], snd["t"][lo:hi]
    ok = np.isfinite(ild) & np.isfinite(level)
    seen = np.isfinite(t["size"])
    return dict(score=t["score"], margin=margin, coverage=t["coverage"], side=t["side"], loudness=t["loudness"],
                box_height=t["near_size"], spike_db=snd["spike_db"],
                ild_abs=abs(np.average(ild[ok], weights=10 ** (level[ok] / 20))) if ok.any() else np.nan,
                peak_gap=abs(c[np.nanargmax(t["size"])] - snd["spike_s"]) if seen.any() else np.nan)


def gather(works, a):
    rows, n = [], Counter()
    for work, cid, _ in clip_dirs(works):
        ans, au = _read(answer_path(work, cid)), _read(os.path.join(work, "auto", cid + ".json"))
        if not ans or not au:
            continue
        run = au["runs"]["as_is"]
        if run["status"] != "labelled":
            continue
        if ans.get("spike_s") != au.get("spike_s"):
            n["out of date"] += 1
            continue
        what = UNSURE if ans["verdict"] == "unclear" else outcome(run, ans)
        try:
            c = cues(os.path.join(work, "clips", cid), run, au, a)
        except Exception as e:  # one bad clip must not stop the test
            print(f"  {cid}: skipped, {type(e).__name__}: {str(e)[:150]}")
            c = None
        if c is None:
            n["not reproduced"] += 1
            continue
        rows.append(dict(video=au["video"], clip=cid, start_s=au["start_s"], cls=run["cls"], answer=what, **c))
    return rows, n


def matrix(rows):
    """Cues as columns, turned so that higher = more likely right; a missing value counts as the column's median."""
    X = np.array([[CUES[k] * float(r[k]) for k in CUES] for r in rows], float).reshape(-1, len(CUES))
    for j in range(X.shape[1]):
        bad = ~np.isfinite(X[:, j])
        X[bad, j] = np.median(X[~bad, j]) if (~bad).any() else 0.0
    return X


def aucs(X, y):
    """AUC of every column at once; ties count half."""
    d = X[y][:, None, :] - X[~y][None, :, :]
    return ((d > 0) + 0.5 * (d == 0)).mean((0, 1))


def fit(X, y):
    """(column, cut-off) of the best cue: the cut-off with the best mean of right kept and off-screen dropped."""
    j = int(np.argmax(aucs(X, y)))
    v = np.unique(X[:, j])
    cuts = np.concatenate([[v[0] - 1], (v[1:] + v[:-1]) / 2])
    gain = [(X[y, j] > c).mean() + (X[~y, j] <= c).mean() for c in cuts]
    return j, float(cuts[int(np.argmax(gain))])


def test(rows, shuffles, seed=0):
    """AUCs, the p value of the best one, and per row whether a gate fitted without it keeps its label."""
    X = matrix(rows)
    what = np.array([r["answer"] for r in rows])
    use = np.isin(what, ("right", "source not on screen"))
    y = what == "right"
    auc = aucs(X[use], y[use])
    rng = np.random.default_rng(seed)
    best = [aucs(X[use], rng.permutation(y[use])).max() for _ in range(shuffles)]
    p = (1 + sum(b >= auc.max() for b in best)) / (1 + shuffles)
    keep = np.zeros(len(rows), bool)
    for i in range(len(rows)):
        m = use.copy()
        m[i] = False
        j, cut = fit(X[m], y[m])
        keep[i] = X[i, j] > cut
    j, cut = fit(X[use], y[use])
    return auc, p, keep, list(CUES)[j], cut * list(CUES.values())[j]


def report_text(rows, n, shuffles):
    c = Counter(r["answer"] for r in rows)
    L = ["# Can the labeller tell when the source is off screen?", "",
         f"Labels it gave: {c['right']} right, {c['source not on screen']} off screen, {c['wrong object']} wrong object, "
         f"{c[UNSURE]} can't tell." + "".join(f" {k}: {v}." for k, v in n.items()), ""]
    if min(c["right"], c["source not on screen"]) < MIN_EACH:
        return "\n".join(L + [f"Too few to test: it takes at least {MIN_EACH} right and {MIN_EACH} off screen."]) + "\n"
    auc, p, keep, name, cut = test(rows, shuffles)
    med = lambda k, w: np.nanmedian([float(r[k]) for r in rows if r["answer"] == w] or [np.nan])
    L += ["| cue | median when right | median when off screen | AUC |", "|---|---|---|---|"]
    for i in np.argsort(-auc):
        k = list(CUES)[i]
        L.append(f"| {k} | {med(k, 'right'):.2f} | {med(k, 'source not on screen'):.2f} | {auc[i]:.2f} |")
    sure = [i for i, r in enumerate(rows) if r["answer"] != UNSURE]
    ok = lambda idx: wilson([int(rows[i]["answer"] == "right") for i in idx])
    kept = [i for i in sure if keep[i]]
    drop = lambda w: f"{sum(1 for i, r in enumerate(rows) if r['answer'] == w and not keep[i])}/{c[w]}"
    L += ["", f"Best cue: **{name}**, p = {p:.3f} (below 0.05: unlikely to be luck).", "",
          "| | labels that are right |", "|---|---|", f"| now | {ok(sure)} |", f"| with the gate (leave one out) | {ok(kept)} |",
          "", f"The gate drops {drop('source not on screen')} off-screen labels, {drop('wrong object')} wrong objects, "
          f"{drop(UNSURE)} can't-tells, and loses {drop('right')} right ones.",
          f"Fitted on all clips it would be: keep a label if {name} {'>' if CUES[name] > 0 else '<'} {cut:.3g}."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m soundloc.manual.offscreen", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", nargs="+", required=True)
    ap.add_argument("--save", default="out/verified")
    ap.add_argument("--shuffles", type=int, default=2000)
    b = ap.parse_args(argv)
    rows, n = gather(b.work, build_parser().parse_args(["compare", "--work", "-"]))
    if not rows:
        sys.exit(f"[offscreen] no checked labels to test {dict(n) or ''}")
    os.makedirs(b.save, exist_ok=True)
    text = report_text(rows, n, b.shuffles)
    with open(os.path.join(b.save, "offscreen.md"), "w") as f:
        f.write(text)
    with open(os.path.join(b.save, "offscreen.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows({k: r3(v) if k in CUES else v for k, v in r.items()} for r in rows)
    print(text + f"\n[offscreen] saved offscreen.md and offscreen.csv in {b.save}")


if __name__ == "__main__":
    main()
