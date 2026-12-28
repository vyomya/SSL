"""Does the stereo sound point at the sources you confirmed? If not, an audio-only model can't learn from these clips.

  python -m soundloc.manual.cue --work out/vikk5 out/auto_london   # review-page answers, WORK/verified/
  python -m soundloc.manual.cue --work out/vikk3                   # labels made from scratch, WORK/manual/

Reads both kinds of answers wherever they exist and reports each on its own, per video:
  side        for sources at least 5 deg off centre: is the sound louder (or earlier) on the source's side? 50 % = a coin
  angle       can a straight line from the level difference to the angle, fitted on the other clips, beat always
              guessing their mean angle?
The level difference (ILD, L - R dB) is that of the sound itself: the bands that stood out at the spike, averaged over
the span of your answer (the labeller's trim, unless you moved its ends) with the loud moments counting most. Its usual
value over the video's clips, the recording's lean, is taken off, not each clip's, so a source that stays on one side
keeps its side. The lag is GCC-PHAT over that span.
Labels made from scratch have no spike or trim: there both are measured over the span you marked, all bands together,
once on the full mix and once on the sound (stem) you picked, i.e. with the other sounds taken away. A label whose
picked sound is the mix itself counts only in the first. Because of this, compare the mix row with the picked-sound row
rather than with the review-page numbers.
After separate_checked, the review-page clips it separated get the same pair of rows, over that span: the full mix and
the confirmed object's sound alone, on the same clips. Judge separation by that pair, not by the first review row.
The angle comes from the box you confirmed and the FOV, not from a measurement. Writes cue.md and cue.csv to --save.
"""
import argparse
import csv
import os
import sys
from collections import Counter

import numpy as np

from ..label.audio import follow
from ..persist import r3
from .__main__ import build_parser
from .compare import ILD_DB, SIDE_DEG, SR, manual_azimuth, side
from .evaluate import corr_text, held_out, lean, sign_hits, span_ild, span_lag, video_name, wilson
from .prepare import load_tracks
from .separate_checked import folder
from .server import _read
from .verify import answer_path, clip_dirs

LAG_MS = 0.04  # |lag| below this (2 samples) has no side
REVIEW, MIX, STEM = "review page", "from scratch: full mix", "from scratch: picked sound"
SAME, ALONE = "review page, separated clips: full mix", "review page, separated clips: source's sound"


def gather_verified(works, a):
    import soundfile as sf
    rows, leans, n = [], {}, Counter()
    for work, cid, meta in clip_dirs(works):
        ans, au = _read(answer_path(work, cid)), _read(os.path.join(work, "auto", cid + ".json"))
        if not ans or not au:
            continue
        if ans.get("spike_s") != au.get("spike_s"):
            n["out of date"] += 1
            continue
        d = os.path.join(work, "clips", cid)
        try:
            x, _ = sf.read(os.path.join(d, "mix.wav"), dtype="float32", always_2d=True)
            snd = follow(x, SR, a.fmin, a.fmax, a.spike_db, a.keep_db, a.max_gap, a.max_len, a.bg_pct, a.sig_db)
            if snd is None:
                n["no sound"] += 1
                continue
            leans.setdefault(au["video"], []).append(snd["bias_db"])
            if ans["verdict"] != "source":
                continue
            tracks, w, h = load_tracks(d)
            t0, t1 = ans["t0"], ans["t1"]  # the span you left or set on the review page
            az = manual_azimuth(ans, tracks, w, h, au["hfov"])[1]
            if not np.isfinite(az).any():
                n["source not on screen during the sound"] += 1
                continue
            m = (snd["t"] >= t0) & (snd["t"] < t1)
            ild, lev = snd["ild_lr_db"][m], snd["level_db"][m]
            ok = np.isfinite(ild) & np.isfinite(lev)
            v = np.average(ild[ok], weights=10 ** (lev[ok] / 20)) + snd["bias_db"] if ok.any() else np.nan
            am = float(np.nanmean(az))
            rows.append(dict(how=REVIEW, source=au["video"], work=work, clip=cid, cls=ans["cls"], az=r3(am), side=side(am),
                             mix_ild=r3(v), clip_lean=r3(snd["bias_db"]), lag_ms=r3(span_lag(x, t0, t1))))
            sep = os.path.join(folder(work, cid), "source_stereo.wav")
            if os.path.exists(sep):
                y, sr = sf.read(sep, dtype="float32", always_2d=True)
                if sr != SR or y.shape != x.shape:
                    raise ValueError("separated sound does not match mix.wav: run separate_checked --redo")
                rows += [dict(rows[-1], how=how, mix_ild=r3(span_ild(s, t0, t1, a)),
                              lag_ms=r3(span_lag(s, t0, t1))) for how, s in ((SAME, x), (ALONE, y))]
        except Exception as e:  # one bad clip must not stop the report
            n["unreadable"] += 1
            print(f"  {cid}: skipped, {type(e).__name__}: {str(e)[:150]}")
    for r in rows:
        r["video_lean"] = r3(np.median(leans[r["source"]]))
    return rows, n


def gather_manual(works, a):
    """Two rows per label made from scratch: on the mix, and on the picked stem."""
    import soundfile as sf
    rows, leans, n = [], {}, Counter()
    for work, cid, meta in clip_dirs(works):
        man = _read(os.path.join(work, "manual", cid + ".json"))
        if not man or man.get("status") != "labelled" or not man.get("labels"):
            continue
        d, vid = os.path.join(work, "clips", cid), video_name(meta, work)
        try:
            mix, sr = sf.read(os.path.join(d, "mix.wav"), dtype="float32", always_2d=True)
            if sr != SR or mix.shape[1] != 2:
                raise ValueError(f"mix.wav is {sr} Hz, {mix.shape[1]} channels")
            tracks, w, h = load_tracks(d)
            files = {s["name"]: s["file"] for s in meta.get("stems", [])}
            cl, new = lean(mix, a), []
            for lab in man["labels"]:
                az = manual_azimuth(lab, tracks, w, h, meta["hfov"])[1]
                if not np.isfinite(az).any():
                    n["source not on screen in the marked span"] += 1
                    continue
                am = float(np.nanmean(az))
                sounds = [(MIX, mix)]
                if lab["stem"] in files:
                    x, sr = sf.read(os.path.join(d, files[lab["stem"]]), dtype="float32", always_2d=True)
                    if sr != SR or x.shape[1] != 2:
                        raise ValueError(f"stem {lab['stem']} is {sr} Hz, {x.shape[1]} channels")
                    sounds.append((STEM, x))
                elif lab["stem"] != "mix":
                    n["picked sound's file is missing"] += 1
                new += [dict(how=how, source=vid, work=work, clip=cid, cls=lab.get("cls") or "spot", az=r3(am),
                             side=side(am), mix_ild=r3(span_ild(x, lab["t0"], lab["t1"], a)), clip_lean=r3(cl),
                             lag_ms=r3(span_lag(x, lab["t0"], lab["t1"]))) for how, x in sounds]
        except Exception as e:  # one bad clip must not stop the report
            n["unreadable"] += 1
            print(f"  {cid}: skipped, {type(e).__name__}: {str(e)[:150]}")
            continue
        leans.setdefault(vid, []).append(cl)
        rows += new
    for r in rows:
        r["video_lean"] = r3(np.median(leans[r["source"]]))
    return rows, n


def lag_hits(rows):
    return [int((float(r["lag_ms"]) > 0) == (r["side"] == "left")) for r in rows
            if r["side"] in ("left", "right") and r["lag_ms"] not in ("", None) and abs(float(r["lag_ms"])) >= LAG_MS]


def report_text(rows, n):
    groups = []
    for how in (REVIEW, SAME, ALONE, MIX, STEM):
        mine = [r for r in rows if r["how"] == how]
        vids = sorted({r["source"] for r in mine})
        groups += [(v, how, [r for r in mine if r["source"] == v]) for v in vids]
        if len(vids) > 1:
            groups.append(("**all**", how, mine))
    count = Counter(r["how"] for r in rows)
    L = ["# Does the stereo sound point at the confirmed sources?", "",
         f"{count[REVIEW]} clips with a source confirmed on the review page, {count[MIX]} labels made from scratch."
         + "".join(f" {k}: {v}." for k, v in n.items()), "",
         "| video | answers | left / centre / right | louder on its side | earlier on its side | "
         "corr(level difference, angle) |", "|---|---|---|---|---|---|"]
    for v, how, g in groups:
        s = Counter(r["side"] for r in g)
        L.append(f"| {v} | {how} | {s['left']} / {s['centre']} / {s['right']} | {wilson(sign_hits(g, 'mix', 'video'))} | "
                 f"{wilson(lag_hits(g))} | {corr_text(g, 'mix', 'video')} |")
    L += ["", f"Side: sources at least {SIDE_DEG:g} deg off centre whose level difference is at least {ILD_DB:g} dB (or "
          f"lag {LAG_MS:g} ms). 50% is a coin flip. Brackets are 95 % intervals.", "",
          "| video | answers | angle error of the sound | angle error of always guessing the mean | labels |",
          "|---|---|---|---|---|"]
    for v, how, g in groups:
        h = held_out(g, "clip", "mix", "video")
        L.append(f"| {v} | {how} | " + (f"{h[0]:.1f} deg | {h[1]:.1f} deg | {h[2]} |" if h else "n/a | n/a | 0 |"))
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m soundloc.manual.cue", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", nargs="+", required=True)
    ap.add_argument("--save", default="out/verified")
    b = ap.parse_args(argv)
    a = build_parser().parse_args(["compare", "--work", "-"])
    works = []  # WORK/manual and WORK/verified mean WORK
    for w in b.work:
        w = os.path.normpath(w)
        w = os.path.dirname(w) or "." if os.path.basename(w) in ("manual", "verified") else w
        works += [w] if w not in works else []
    (rows, n), (more, m) = gather_verified(works, a), gather_manual(works, a)
    rows, n = rows + more, n + m
    if not rows:
        sys.exit(f"[cue] no confirmed or hand-labelled source {dict(n) or ''}")
    os.makedirs(b.save, exist_ok=True)
    text = report_text(rows, n)
    with open(os.path.join(b.save, "cue.md"), "w") as f:
        f.write(text)
    with open(os.path.join(b.save, "cue.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(text + f"\n[cue] saved cue.md and cue.csv in {b.save}")


if __name__ == "__main__":
    main()
