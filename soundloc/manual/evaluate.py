"""What are the manual labels worth so far? Pools every labelled work folder and answers three questions:
  1. labeller   how often does soundloc.label find the object you clicked, per video, with 95 % intervals, and is it
                better than two rules that never listen (always the biggest box; a random box)?
  2. cue        is there a left/right cue in the audio that matches your labels? ILD (and lag) vs your azimuth
  3. training   can azimuth be predicted from that cue on a video it was not fitted on, better than a constant?

  python -m soundloc.manual.evaluate --root out                       # finds every */manual/*.json below out
  python -m soundloc.manual.evaluate --root out /fs/.../out --save out/eval1
Reads clips/ and manual/ only and changes nothing in them. Writes report.md and labels.csv (numbers only, no audio
or video) to --save. CPU is enough. compare.py stays the per-folder check; the scoring here is its own code.

Reading the numbers:
  - Your labels say WHICH object made the sound; its angle still comes from the YOLO box and --hfov. So 'azimuth
    error' here is the error of picking a wrong object, not the error against a measured angle.
  - The labeller subtracts each clip's median ILD as a 'recording lean'. Someone who talks from the left for the whole
    clip is subtracted too. The cue table therefore shows the ILD three ways: raw, minus the clip's median (what the
    labeller uses), minus the median over the video's clips.
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

from ..label.audio import _spectra
from ..label.match import _rejects
from ..label.vision import on_hops
from ..persist import r3
from .__main__ import build_parser
from .compare import ILD_DB, SIDE_DEG, SR, manual_azimuth, ours, score_run, side
from .prepare import load_tracks

MAX_LAG_S = 0.001  # inter-channel lag searched: +-1 ms covers phones, cameras and heads


# ---------- measuring one label ----------

def lean(x, a):
    """The clip's median ILD (L - R, dB): what label.audio.follow subtracts as the recording's lean."""
    _, pl, pr = _spectra(x, SR, a.fmin, a.fmax)
    return float(np.median(10 * np.log10(pl / pr)))


def span_ild(x, t0, t1, a):
    """Raw ILD over [t0, t1): total left over total right power, L - R dB. nan if the span is silent."""
    t, pl, pr = _spectra(x, SR, a.fmin, a.fmax)
    m = (t >= t0) & (t < t1)
    if not m.any() or (pl[:, m] + pr[:, m]).mean() < 1e-11:
        return np.nan
    return float(10 * np.log10(pl[:, m].sum() / pr[:, m].sum()))


def span_lag(x, t0, t1):
    """GCC-PHAT lag over the span in ms, + = the left channel leads (source on the left)."""
    s = x[int(t0 * SR):int(t1 * SR)]
    if len(s) < SR // 10:
        return np.nan
    n = 2 ** int(np.ceil(np.log2(2 * len(s))))
    c = np.fft.rfft(s[:, 1], n) * np.conj(np.fft.rfft(s[:, 0], n))
    f = np.fft.rfftfreq(n, 1 / SR)
    c = np.where((f > 200) & (f < 8000), c / (np.abs(c) + 1e-12), 0)
    g = np.fft.irfft(c, n)
    k = int(MAX_LAG_S * SR)
    return float((np.argmax(np.concatenate([g[-k:], g[:k + 1]])) - k) / SR * 1000)


def pick_without_rejected(r, a):
    """The labeller's choice if a track it already rejected could not make the winner 'ambiguous' (see report)."""
    ok = [(s, t) for s, t, d in r["full"] if not _rejects(s, d, a.min_coverage, a.min_score)]
    if not ok or (len(ok) > 1 and ok[0][0] - ok[1][0] < a.min_margin):
        return None
    return ok[0][1]


def run_labeller(x, tracks, w, h, hfov, a):
    """compare.ours, keeping the scored candidates' details as well."""
    from . import compare
    kept = []
    orig = compare.pick

    def spy(scored, *args):
        kept.append(scored)
        return orig(scored, *args)
    compare.pick = spy
    try:
        r = ours(x, tracks, w, h, hfov, a)
    finally:
        compare.pick = orig
    r["full"] = kept[0] if kept else []
    return r


def visible_in_span(tracks, c, w, h, hfov):
    """{track_id: mean box area} of the tracks on screen in at least a quarter of the span."""
    out = {}
    for tid, tr in tracks.items():
        vis, _, _, _, box = on_hops(tr, c, w, h, hfov)
        if vis.mean() >= 0.25:
            b = box[vis]
            out[tid] = float(np.mean((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))
    return out


def label_row(man, i, lab, src, mix, r_mix, clip_lean, stems, d, tracks, w, h, hfov, a):
    import soundfile as sf
    c, az = manual_azimuth(lab, tracks, w, h, hfov)
    seen = np.isfinite(az).any()
    am = float(np.nanmean(az)) if seen else np.nan
    mt = lab.get("track_id")
    row = dict(source=src, clip=man["clip"], label=i + 1, stem=lab["stem"],
               stem_text=stems.get(lab["stem"], {}).get("text", lab["stem"]), kind="spot" if mt is None else "box",
               cls=lab.get("cls") or "spot", t0=lab["t0"], t1=lab["t1"], az=r3(am), side=side(am),
               az_move=r3(np.nanmax(az) - np.nanmin(az)) if seen else "", clip_lean=r3(clip_lean),
               note=lab.get("note", ""))
    vis = visible_in_span(tracks, c, w, h, hfov)
    row["n_boxes"] = len(vis)
    if mt is not None and vis:
        row["big_same"] = int(max(vis, key=vis.get) == int(mt))
        row["chance"] = r3(1 / len(vis) if int(mt) in vis else 0)

    def add(prefix, x, r):
        row.update({f"{prefix}_{k}": v for k, v in score_run(r, lab, c, az, tracks, w, h, hfov).items()})
        t = pick_without_rejected(r, a)
        row[f"{prefix}_fix_labelled"] = int(t is not None)
        if t is not None and mt is not None:
            row[f"{prefix}_fix_same"] = int(t == int(mt))
        row[f"{prefix}_ild"] = r3(span_ild(x, lab["t0"], lab["t1"], a))
        row[f"{prefix}_lag_ms"] = r3(span_lag(x, lab["t0"], lab["t1"]))
    add("mix", mix, r_mix)
    if lab["stem"] == "mix":
        add("stem", mix, r_mix)
    elif lab["stem"] in stems:
        x, sr = sf.read(os.path.join(d, stems[lab["stem"]]["file"]), dtype="float32", always_2d=True)
        if sr != SR:
            raise ValueError(f"stem is {sr} Hz, expected {SR}")
        add("stem", x, run_labeller(x, tracks, w, h, hfov, a))
    return row


# ---------- reading the folders ----------

def works_below(roots):
    out = set()
    for r in roots:
        for f in glob.glob(os.path.join(r, "**", "manual", "*.json"), recursive=True):
            w = os.path.dirname(os.path.dirname(os.path.realpath(f)))
            if os.path.isdir(os.path.join(w, "clips")):
                out.add(w)
    return sorted(out)


def video_name(meta, work):
    s = str(meta.get("source") or "")
    for mark in ("v=", "youtu.be/", "shorts/"):
        if mark in s:
            return s.split(mark)[1][:11]
    return os.path.splitext(os.path.basename(s))[0] or os.path.basename(work)


def collect(roots, a):
    import soundfile as sf
    rows, marks, problems, seen, leans = [], defaultdict(Counter), [], {}, defaultdict(dict)
    for work in works_below(roots):
        for jf in sorted(glob.glob(os.path.join(work, "manual", "*.json"))):
            try:
                man = json.load(open(jf))
                d = os.path.join(work, "clips", man["clip"])
                meta = json.load(open(os.path.join(d, "clip.json")))
                src = video_name(meta, work)
                if man.get("status") != "labelled" or not man.get("labels"):
                    marks[src][man.get("status") or "no labels"] += 1
                    continue
                key = (src, round(float(meta.get("start_s", 0)), 1))
                if key in seen:
                    problems.append(f"{jf}: same video and time as {seen[key]}, counted once")
                    continue
                hfov = a.hfov or meta["hfov"]
                tracks, w, h = load_tracks(d)
                mix, sr = sf.read(os.path.join(d, "mix.wav"), dtype="float32", always_2d=True)
                if sr != SR or mix.shape[1] != 2:
                    raise ValueError(f"mix.wav is {sr} Hz, {mix.shape[1]} channels")
                r_mix = run_labeller(mix, tracks, w, h, hfov, a)
                stems, cl = {s["name"]: s for s in meta.get("stems", [])}, lean(mix, a)
                new = [label_row(man, i, lab, src, mix, r_mix, cl, stems, d, tracks, w, h, hfov, a)
                       for i, lab in enumerate(man["labels"])]
            except Exception as e:  # one bad clip must not stop the report; it is listed there
                problems.append(f"{jf}: skipped, {type(e).__name__}: {str(e)[:200]}")
                continue
            seen[key], leans[src][man["clip"]] = jf, cl
            marks[src]["labelled"] += 1
            for r in new:
                r.update(work=work, stereo=meta.get("stereo", ""), side_to_mid_db=meta.get("side_to_mid_db", ""))
            rows += new
            print(f"  {src} {man['clip']}: {len(new)} label(s)", flush=True)
    for r in rows:  # the lean of a whole video: the median over its labelled clips
        r["video_lean"] = r3(np.median(list(leans[r["source"]].values())))
    return rows, marks, problems


# ---------- statistics ----------

def nums(rows, key):
    return [float(r[key]) for r in rows if r.get(key, "") not in ("", None)]


def wilson(v):
    """'62% [48-74], 28/45' with a 95 % Wilson interval."""
    n = len(v)
    if not n:
        return "n/a"
    p, z = float(np.mean(v)), 1.96
    mid, half = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return f"{100 * p:.0f}% [{100 * max(0, mid - half):.0f}-{100 * min(1, mid + half):.0f}], {int(sum(v))}/{n}"


def labelled_flags(rows, p):
    return [int(r[f"{p}_status"] == "labelled") for r in rows if f"{p}_status" in r]


def end_to_end(rows, p, fix=False):
    """1 only if it gave a label AND it is the clicked box; silence counts as a miss. Box labels only."""
    k = f"{p}_fix_same" if fix else f"{p}_same_object"
    return [int(r.get(k, "") == 1) for r in rows if r["kind"] == "box" and f"{p}_status" in r]


CUES = ("raw", "clip", "video")


def cue(r, p, lean_kind):
    v = r.get(f"{p}_ild", "")
    if v in ("", None):
        return np.nan
    return float(v) - {"raw": 0.0, "clip": float(r["clip_lean"]), "video": float(r["video_lean"])}[lean_kind]


def sign_hits(rows, p, kind):
    """For labels off centre with a readable ILD: does its sign point to the labelled side?"""
    out = []
    for r in rows:
        v = cue(r, p, kind)
        if r["side"] in ("left", "right") and np.isfinite(v) and abs(v) >= ILD_DB:
            out.append(int((v > 0) == (r["side"] == "left")))
    return out


def held_out(rows, group, p, kind):
    """Leave one group out: fit azimuth = b0 + b1 * ILD on the rest. (MAE of the fit, MAE of the rest's mean
    azimuth, n), each video weighing its own labels; None if there is too little to fit."""
    d = [(r[group] if group == "source" else (r["source"], r["clip"]), cue(r, p, kind), float(r["az"]))
         for r in rows if r["az"] != ""]
    d = [x for x in d if np.isfinite(x[1])]
    fit, const = [], []
    for g in sorted({x[0] for x in d}, key=str):
        tr = np.array([x[1:] for x in d if x[0] != g], float).reshape(-1, 2)
        te = np.array([x[1:] for x in d if x[0] == g], float)
        if len(tr) < 8 or np.std(tr[:, 0]) < 1e-6:
            continue
        b1, b0 = np.polyfit(tr[:, 0], tr[:, 1], 1)
        fit += list(np.abs(b0 + b1 * te[:, 0] - te[:, 1]))
        const += list(np.abs(tr[:, 1].mean() - te[:, 1]))
    return (float(np.mean(fit)), float(np.mean(const)), len(fit)) if fit else None


def corr_text(rows, p, kind):
    v = np.array([(cue(r, p, kind), float(r["az"])) for r in rows if r["az"] != ""], float).reshape(-1, 2)
    v = v[np.isfinite(v).all(1)]
    if len(v) < 5 or v.std(0).min() < 1e-6:
        return "n/a"
    r = float(np.corrcoef(v.T)[0, 1])
    if len(v) < 6 or abs(r) > 0.9999:
        return f"{r:+.2f}, n={len(v)}"
    z, s = np.arctanh(r), 1.96 / np.sqrt(len(v) - 3)
    return f"{r:+.2f} [{np.tanh(z - s):+.2f} to {np.tanh(z + s):+.2f}], n={len(v)}"


# ---------- the report ----------

def report(rows, marks, problems):
    srcs = sorted({r["source"] for r in rows})
    groups = [(s, [r for r in rows if r["source"] == s]) for s in srcs] + [("**all**", rows)]
    L = ["# What the manual labels are worth so far", "",
         f"{len(rows)} labels in {len({(r['source'], r['clip']) for r in rows})} clips from {len(srcs)} videos. "
         "Brackets are 95 % intervals. Labels from one clip are not independent, so the true ones are a bit wider.",
         "", "## 1. What was labelled", "",
         "| video | clips labelled / no source / skipped | labels | seconds | left / centre / right | off screen | "
         "spots (no box) | classes |", "|---|---|---|---|---|---|---|---|"]
    for s, g in groups:
        m = marks[s] if s in marks else sum((marks[k] for k in marks), Counter())
        sd = Counter(r["side"] for r in g)
        L.append(f"| {s} | {m['labelled']} / {m['no_source']} / {m['skip']} | {len(g)} | "
                 f"{sum(float(r['t1']) - float(r['t0']) for r in g):.0f} | {sd['left']} / {sd['centre']} / {sd['right']}"
                 f" | {sd['']} | {sum(r['kind'] == 'spot' for r in g)} | "
                 f"{', '.join(f'{k} {v}' for k, v in Counter(r['cls'] for r in g).most_common(5))} |")
    L += ["", "## 2. Does the automatic labeller agree?", "",
          "'Found' = it gave a label and it is the box you clicked; giving no label counts as a miss. 'Right when it "
          "answers' is the quality of the labels training would get. A rule that beats it means the audio adds nothing.",
          "", "| video | answers (mix) | right when it answers (mix) | found (mix) | found (chosen stem) | "
          "rule: biggest box | rule: random box |", "|---|---|---|---|---|---|---|"]
    for s, g in groups:
        ch = nums(g, "chance")
        L.append(f"| {s} | {wilson(labelled_flags(g, 'mix'))} | {wilson(nums(g, 'mix_same_object'))} | "
                 f"{wilson(end_to_end(g, 'mix'))} | {wilson(end_to_end(g, 'stem'))} | {wilson(nums(g, 'big_same'))} | "
                 f"{f'{100 * np.mean(ch):.0f}%' if ch else 'n/a'} |")
    why = Counter(r["mix_status"] for r in rows)
    err, stem_err = nums(rows, "mix_az_err"), nums(rows, "stem_az_err")
    L += ["", f"Mix outcomes: {', '.join(f'{k} {v}' for k, v in why.most_common())}. Azimuth error when it answers "
          f"(wrong object, not wrong angle): " + "; ".join(
              f"{n} median {np.median(e):.1f}, mean {np.mean(e):.1f} deg (n={len(e)})" if e else f"{n} n/a"
              for n, e in (("mix", err), ("stem", stem_err))) + ".",
          "", "If a track the labeller has already rejected could no longer make the winner 'ambiguous': "
          f"answers {wilson(nums(rows, 'mix_fix_labelled'))}, right when it answers "
          f"{wilson(nums(rows, 'mix_fix_same'))}, found {wilson(end_to_end(rows, 'mix', True))} (mix)."]
    L += ["", "## 3. Is there a left/right cue?", "",
          f"ILD sign vs your side, labels at least {SIDE_DEG:g} deg off centre with |ILD| >= {ILD_DB:g} dB; 50 % is a "
          "coin flip.", "",
          "| video | mix, raw | mix, minus clip median (labeller) | mix, minus video median | stem, raw | "
          "stem, minus video median |", "|---|---|---|---|---|---|"]
    for s, g in groups:
        L.append(f"| {s} | " + " | ".join(wilson(sign_hits(g, p, k)) for p, k in (
            ("mix", "raw"), ("mix", "clip"), ("mix", "video"), ("stem", "raw"), ("stem", "video"))) + " |")
    L += ["", "| video | corr(ILD, azimuth), mix minus video median | same, chosen stem | median lag, mix |",
          "|---|---|---|---|"]
    for s, g in groups:
        lag = nums(g, "mix_lag_ms")
        L.append(f"| {s} | {corr_text(g, 'mix', 'video')} | {corr_text(g, 'stem', 'video')} | "
                 f"{f'{np.median(np.abs(lag)):.2f} ms' if lag else 'n/a'} |")
    L += ["", "## 4. Could a model learn from it?", "",
          "A straight line from ILD to azimuth, tested on data it was not fitted on. If it is not clearly below the "
          "constant, these labels do not yet hold a cue that carries over.", "",
          "| held out | signal | error of the line | error of a constant | n |", "|---|---|---|---|---|"]
    for g, name in (("clip", "one clip at a time"), ("source", "one video at a time")):
        for p in ("mix", "stem"):
            r = held_out(rows, g, p, "video")
            L.append(f"| {name} | {p} | " + (f"{r[0]:.1f} deg | {r[1]:.1f} deg | {r[2]} |" if r else "n/a | n/a | 0 |"))
    n = sum(r["kind"] == "box" for r in rows)
    L += ["", "## 5. How many more labels?", "",
          f"Worst case (a rate near 50 %), {n} box labels pin a rate down to about +-{98 / np.sqrt(max(n, 1)):.0f} points. "
          "+-10 points takes about 96, +-5 about 384. That is per rate you report: per scene type, if you split by scene."]
    if problems:
        L += ["", "## Not counted", ""] + [f"- {p}" for p in problems]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m soundloc.manual.evaluate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", nargs="+", default=["out"], help="folder(s) searched for work folders (default: out)")
    ap.add_argument("--save", default="", help="where report.md and labels.csv go (default: <first root>/manual_eval)")
    ap.add_argument("--hfov", type=float, help="override the FOV saved at prepare")
    ap.add_argument("--tagger", choices=["panns"], help="tag each trim with PANNs, as soundloc.label --tagger")
    b = ap.parse_args(argv)
    a = build_parser().parse_args(["compare", "--work", "-"])  # soundloc.label's thresholds, from one place
    a.hfov, a.tagger = b.hfov, b.tagger
    rows, marks, problems = collect(b.root, a)
    if not rows:
        print("\n".join(problems))
        sys.exit(f"[evaluate] no labelled clips below {', '.join(b.root)}")
    save = b.save or os.path.join(b.root[0], "manual_eval")
    os.makedirs(save, exist_ok=True)
    text = report(rows, marks, problems)
    with open(os.path.join(save, "report.md"), "w") as f:
        f.write(text)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(save, "labels.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, cols)
        wr.writeheader()
        wr.writerows(rows)
    print("\n" + text + f"\n[evaluate] saved {save}/report.md and {save}/labels.csv")


if __name__ == "__main__":
    main()
