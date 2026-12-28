"""Label clips you already reviewed again, from scratch, and see how much of it agrees.

  # 1. GPU node: a new folder with a random sample of the reviewed clips, plus their separated sounds
  python -m soundloc.manual.overlap pick --from out/vikk5 --work out/vikk5_hand --n 40 \\
      --sep-python ~/miniconda3/envs/samaudio/bin/python
  # 2. label them on the from-scratch page, which never shows the automatic pick
  python -m soundloc.manual serve --work out/vikk5_hand --port 8765
  # 3. compare
  python -m soundloc.manual.overlap report --from out/vikk5 --work out/vikk5_hand

pick    copies clips with a review-page answer (WORK/verified/) and separates the sounds in the copies. --from is only
        read. Run it again to go on after an interruption, or with a larger --n to add clips; labels are kept.
report  your from-scratch labels against (1) the automatic label and (2) your review-page answer. Those two are about
        one sound per clip, its loudest spike, while from scratch you may label any sound. So only a label whose span
        holds the spike (+-0.3 s) counts as the same moment. The same object means the same track, or boxes that overlap
        by half or more at the spike, since the tracker can give one person several ids. Writes overlap.md and
        overlap.csv to WORK. Clips you skipped are left out.
"""
import argparse
import csv
import hashlib
import os
import shutil
import sys
from collections import Counter

import numpy as np

from ..persist import write_json_atomic
from . import separate
from .compare import SR
from .evaluate import wilson
from .prepare import load_tracks, restereo_clip
from .server import _read
from .verify import answer_path, clip_dirs

SLACK = 0.3     # s a span may miss the spike by: spans are set by ear
SEEN = 0.5      # s from the spike within which a track must have a box
FILES = ("video.mp4", "mix.wav", "tracks.json")
HAND = ("same object", "other object", "only another moment", "no clear source")


# ---------- pick ----------

def pick(src, work, n, extra, backend, sep_python, sep_model, device):
    import soundfile as sf
    if os.path.realpath(src) == os.path.realpath(work):
        sys.exit("[overlap] --work must be a new folder, not --from")
    done = [(c, m) for _, c, m in clip_dirs([src]) if _read(answer_path(src, c))]
    if not done:
        sys.exit(f"[overlap] no review-page answers in {src}/verified")
    done.sort(key=lambda r: hashlib.md5(f"hand{r[0]}".encode()).hexdigest())  # fixed random order: --n can grow
    done = done[:n] if n else done
    items = []
    for cid, meta in done:
        a, d = os.path.join(src, "clips", cid), os.path.join(work, "clips", cid)
        os.makedirs(os.path.join(d, "stems"), exist_ok=True)
        for f in FILES:
            if not os.path.exists(os.path.join(d, f)):
                shutil.copyfile(os.path.join(a, f), os.path.join(d, f + ".part"))
                os.replace(os.path.join(d, f + ".part"), os.path.join(d, f))
        if not os.path.exists(os.path.join(d, "clip.json")):
            prompts = separate.clip_prompts(meta.get("classes", []), meta.get("tags", []), extra)
            write_json_atomic(os.path.join(d, "clip.json"),
                              {**{k: v for k, v in meta.items() if k != "residuals"}, "stems": [], "prompts": prompts})
        prompts = _read(os.path.join(d, "clip.json"))["prompts"]
        if backend != "none" and prompts and not os.path.exists(os.path.join(d, "stems", "_sep_done.json")):
            x, sr = sf.read(os.path.join(d, "mix.wav"), dtype="float32", always_2d=True)
            if sr != SR or x.shape[1] != 2:
                sys.exit(f"[overlap] {cid}: mix.wav is {sr} Hz, {x.shape[1]} channels")
            mono = os.path.abspath(os.path.join(d, "stems", "_mix_mono.wav"))
            sf.write(mono, x.mean(1), SR, subtype="FLOAT")
            items.append(dict(mix=mono, out_dir=os.path.dirname(mono),
                              prompts=[dict(name=p["name"], text=p["text"]) for p in prompts]))
    print(f"[overlap] {len(done)} reviewed clips in {work}, {len(items)} to separate")
    if items:
        separate.run_worker(items, backend, sep_python, sep_model, device, {}, os.path.join(work, "sep_job.json"))
    for cid, _ in done:
        restereo_clip(os.path.join(work, "clips", cid))
    print(f"[overlap] done. Next: python -m soundloc.manual serve --work {work}")


# ---------- report ----------

def box_at(tracks, tid, t):
    tr = tracks.get(int(tid)) if tid is not None else None
    if tr is None or not len(tr["t"]):
        return None
    j = int(np.argmin(np.abs(tr["t"] - t)))
    return tr["box"][j] if abs(tr["t"][j] - t) <= SEEN else None


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, w) * max(0.0, h)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def same(a, b, tracks, t, w):
    """Are two sources (dict(track_id, point)) the same object at time t?"""
    ia, ib = a.get("track_id"), b.get("track_id")
    if ia is not None and ib is not None and int(ia) == int(ib):
        return True
    ba, bb = box_at(tracks, ia, t), box_at(tracks, ib, t)
    if ba is not None and bb is not None:
        return iou(ba, bb) >= 0.5
    if ia is None and ib is None:
        return float(np.hypot(*np.subtract(a["point"], b["point"]))) <= 0.1 * w
    box, p = (ba, b.get("point")) if ib is None else (bb, a.get("point"))
    return bool(box is not None and p and box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3])


def biggest(tracks, t):
    size = {tid: (b[2] - b[0]) * (b[3] - b[1]) for tid in tracks for b in [box_at(tracks, tid, t)] if b is not None}
    return max(size, key=size.get) if size else None


def against(source, here, man, tracks, t, w):
    """What your from-scratch labels say about one source at the spike."""
    if man["status"] == "no_source":
        return "no clear source"
    if not here:
        return "only another moment"
    return "same object" if any(same(source, x, tracks, t, w) for x in here) else "other object"


def gather(src, work):
    rows, n = [], Counter()
    for _, cid, _ in clip_dirs([work]):
        man, au = _read(os.path.join(work, "manual", cid + ".json")), _read(os.path.join(src, "auto", cid + ".json"))
        if not man or man.get("status") not in ("labelled", "no_source"):
            n["skipped" if man else "not labelled yet"] += 1
            continue
        t = (au or {}).get("spike_s")
        if t is None:
            n["without an automatic result"] += 1
            continue
        tracks, w, _ = load_tracks(os.path.join(work, "clips", cid))
        here = [x for x in man.get("labels", []) if x["t0"] - SLACK <= t <= x["t1"] + SLACK]
        run, ans = au["runs"]["as_is"], _read(answer_path(src, cid)) or {}
        if ans and ans.get("spike_s") != t:  # the automatic labels were made again since: another sound
            n["with an out-of-date review answer"] += 1
            ans = {}
        r = dict(clip=cid, start_s=au["start_s"], spike_s=t, hand=man["status"] if here or man["status"] == "no_source"
                 else "another moment", hand_labels=len(man.get("labels", [])), auto=run["status"],
                 review=ans.get("verdict", ""), auto_vs_hand="", biggest_vs_hand="", time_overlap="", review_vs_hand="")
        if run["status"] == "labelled":
            r["auto_vs_hand"] = against(run, here, man, tracks, t, w)
            big = biggest(tracks, t)
            r["biggest_vs_hand"] = against(dict(track_id=big), here, man, tracks, t, w) if big is not None else ""
            if r["auto_vs_hand"] == "same object":
                a0, a1 = au["trim"]
                r["time_overlap"] = round(max((min(a1, x["t1"]) - max(a0, x["t0"])) / (max(a1, x["t1"]) - min(a0, x["t0"]))
                                              for x in here if same(run, x, tracks, t, w)), 3)
        if ans.get("verdict") == "source":
            r["review_vs_hand"] = against(ans, here, man, tracks, t, w)
        rows.append(r)
    return rows, n


def rate(rows, key):
    """(same object, of every label compared; and of those where you labelled that moment)."""
    v = [r[key] for r in rows if r[key]]
    return wilson([int(x == HAND[0]) for x in v]), wilson([int(x == HAND[0]) for x in v if x in HAND[:2]])


def report_text(rows, n):
    L = ["# How much of your from-scratch labelling agrees?", "", f"{len(rows)} clips compared."
         + "".join(f" {v} {k}." for k, v in n.items()) + " Brackets are 95 % intervals.", "",
         "| your from-scratch label against | same object | same object, where you labelled that moment | "
         + " | ".join(HAND[1:]) + " |", "|---" * 6 + "|"]
    for name, key in (("the automatic label", "auto_vs_hand"), ("always the biggest box, same clips", "biggest_vs_hand"),
                      ("the source you confirmed on the review page", "review_vs_hand")):
        c = Counter(r[key] for r in rows)
        L.append(f"| {name} | " + " | ".join(rate(rows, key)) + " | " + " | ".join(str(c[h]) for h in HAND[1:]) + " |")
    ov = [r["time_overlap"] for r in rows if r["time_overlap"] != ""]
    L += ["", "If the automatic label is no better than 'always the biggest box', its listening adds nothing here.",
          "Time overlap of the automatic span with yours, where the object is the same: "
          + (f"{100 * np.median(ov):.0f}% in the median clip (n={len(ov)})." if ov else "n/a."), "",
          "Where one of them gave no visible source:", "",
          "| | you labelled that moment | you labelled only another moment | you said no clear source |", "|---|---|---|---|"]
    for name, g in (("the labeller gave no label", [r for r in rows if r["auto"] != "labelled"]),
                    ("review page: source not on screen", [r for r in rows if r["review"] == "offscreen"]),
                    ("review page: can't tell", [r for r in rows if r["review"] == "unclear"])):
        c = Counter(r["hand"] for r in g)
        L.append(f"| {name} | {c['labelled']} | {c['another moment']} | {c['no_source']} |")
    odd = [r for r in rows if r["review_vs_hand"] in HAND[1:] and r["review_vs_hand"] != HAND[2]
           or r["review"] == "offscreen" and r["hand"] == "labelled"]
    if odd:
        L += ["", "Your two answers disagree here, worth another look:", ""]
        L += [f"- {r['clip']} at {r['spike_s']:.1f} s: review page said {r['review']}, from scratch: "
              f"{r['review_vs_hand'] or 'a visible source'}" for r in odd]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m soundloc.manual.overlap", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p, q = sub.add_parser("pick", help="a new folder of reviewed clips to label"), sub.add_parser("report", help="compare")
    for s in (p, q):
        s.add_argument("--from", dest="src", required=True, help="the reviewed work folder")
        s.add_argument("--work", required=True, help="the folder for the from-scratch labels")
    p.add_argument("--n", type=int, default=40, help="how many clips (0 = every reviewed one)")
    p.add_argument("--prompts", default="", help='extra sounds to separate in every clip, e.g. "music,wind"')
    p.add_argument("--separator", choices=["samaudio", "audiosep", "demucs", "none"], default="samaudio")
    p.add_argument("--sep-python", default="", help="python of the separator's env (default: this one)")
    p.add_argument("--sep-model", default=None)
    p.add_argument("--sep-device", default="cuda")
    b = ap.parse_args(argv)
    if b.cmd == "pick":
        return pick(b.src, b.work, b.n, [s.strip() for s in b.prompts.split(",") if s.strip()], b.separator,
                    b.sep_python, b.sep_model, b.sep_device)
    rows, n = gather(b.src, b.work)
    if not rows:
        sys.exit(f"[overlap] nothing to compare yet {dict(n)}")
    text = report_text(rows, n)
    with open(os.path.join(b.work, "overlap.md"), "w") as f:
        f.write(text)
    with open(os.path.join(b.work, "overlap.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(text + f"\n[overlap] saved overlap.md and overlap.csv in {b.work}")


if __name__ == "__main__":
    main()
