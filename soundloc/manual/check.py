"""Check the labels that sources.py made, one label at a time, and keep the ones you confirm.

  python -m soundloc.manual.sources label --work out/full_dog --asd ... --yunet ...
  python -m soundloc.manual.check serve  --work out/full_dog                    # then open localhost:8766
  python -m soundloc.manual.check report --work out/full_dog

serve   verify.html, once per label: the object in green, and the start and end of its sound. A button plays the separated
        sound alone, where the label came from one. Clips come in a fixed random order and the labels of a clip together,
        so stopping early still gives a fair sample of clips. Clips you labelled from scratch (anywhere below --hand-root)
        are left out; --unmarked shows only those, and in them only the labels at moments where you marked nothing.
        The leftover labels are guesses and are shown only with --leftover.
        Answers are saved at once to WORK/checked/<clip>.json. They stay when the labels are made again: a new label on
        the same object and at mostly the same time takes the old answer over.
report  report.md (how often each finder is right), labels.csv (the sources you confirmed or corrected) and frames.csv
        (their azimuth per 100 ms).
"""
import argparse
import glob
import json
import os
import re
import sys
import threading
from collections import Counter
from http.server import ThreadingHTTPServer
from urllib.parse import unquote

import numpy as np

from ..persist import r3, write_json_atomic
from . import verify
from .compare import manual_azimuth
from .evaluate import wilson
from .overlap import same
from .prepare import load_tracks
from .server import _read
from .sources import KINDS, MAIN, chosen, common, out_path, score

VERDICTS = verify.VERDICTS + ("no_sound",)
KEEP = ("kind", "track_id", "cls", "point", "t0", "t1", "stem", "sound")
LOCK = threading.Lock()
RESULTS = ("right", "wrong object", "source not on screen", "no real sound")


def answer_path(work, cid):
    return os.path.join(work, "checked", cid + ".json")


def slim(m):
    return dict({k: m[k] for k in KEEP if m.get(k) is not None}, t0=r3(m["t0"]), t1=r3(m["t1"]),
                track_id=m.get("track_id"), point=m.get("point"))


def alike(a, b, w):
    """0 when two labels cannot be the same one made twice, else the share of time they have in common."""
    if a["kind"] != b["kind"] or a["track_id"] != b["track_id"]:
        return 0.0
    if a["point"] and b["point"] and np.hypot(*np.subtract(a["point"], b["point"])) > 0.1 * w:
        return 0.0
    share = common(a, b) / (max(a["t1"], b["t1"]) - min(a["t0"], b["t0"]))
    return share if share >= 0.5 else 0.0


def pair(labs, answers, w):
    """{label index: answer index}, the closest pairs first, each used once."""
    near = sorted(((alike(m, q["label"], w), i, j) for i, m in enumerate(labs) for j, q in enumerate(answers)), reverse=True)
    out = {}
    for s, i, j in near:
        if s and i not in out and j not in out.values():
            out[i] = j
    return out


def load(work, cid):
    """(sources json, every label it holds, answers, {label index: answer index}, frame width) of one clip."""
    src = _read(out_path(work, cid)) or dict(labels=[])
    labs = sorted((slim(m) for m in chosen(src["labels"], kinds=KINDS)), key=lambda m: (m["t0"], m["kind"]))
    answers = _read(answer_path(work, cid)) or []
    w = _read(os.path.join(work, "clips", cid, "tracks.json"), {}).get("width", 640)
    return src, labs, answers, pair(labs, answers, w), w


# ---------- serve ----------

def queue(works, hand_root, unmarked=False, leftover=False):
    """[dict(id, k, work, clip, label, video, start_s, end_s, verdict)] in review order."""
    hand = verify.hand_labelled(hand_root) if hand_root else {}
    out = []
    for k, work in enumerate(works):
        for f in glob.glob(os.path.join(work, "sources", "*.json")):
            cid = os.path.basename(f)[:-5]
            meta = _read(os.path.join(work, "clips", cid, "clip.json"))
            if not meta:
                continue
            src, labs, answers, got, w = load(work, cid)
            t0, t1 = meta["start_s"], meta["end_s"]
            man = _read(os.path.join(work, "manual", cid + ".json")) or {}
            mine = man.get("status") in ("labelled", "no_source")
            if unmarked != mine:
                continue
            if not unmarked and any(min(t1, b) - max(t0, a) > 0 for a, b in hand.get(src["video"], ())):
                continue
            keep = range(len(labs))
            if unmarked:
                verdict = score(man.get("labels", []) if man["status"] == "labelled" else [], labs,
                                load_tracks(os.path.join(work, "clips", cid))[0], w)[1]
                keep = [i for i in keep if verdict[i] == "nothing marked"]
            order = verify.fraction(dict(video=src["video"], start_s=t0), "order")
            for i in keep:
                m = labs[i]
                if m["kind"] not in (KINDS if leftover else MAIN):
                    continue
                out.append((order, k, cid, i, dict(
                    id=f"{k}.{cid}~{i}", k=k, work=work, clip=cid, label=m, video=src["video"], start_s=t0, end_s=t1,
                    verdict=answers[got[i]]["verdict"] if i in got else "")))
    return [r[-1] for r in sorted(out, key=lambda r: r[:4])]


def sound_file(work, cid, m):
    """The separated sound a label came from, as a path below the clip's folder, or None."""
    name = m.get("stem") or m.get("sound")
    s = next((s for s in _read(os.path.join(work, "clips", cid, "clip.json"), {}).get("stems", []) if s["name"] == name), None)
    return dict(name=name, file=s["file"]) if s and os.path.exists(os.path.join(work, "clips", cid, s["file"])) else None


def item(q):
    """What verify.html needs for one label."""
    m = q["label"]
    who = f"{m['cls']} #{m['track_id']}" if m["track_id"] is not None else "circled face"
    ask = f"Is the green {who} talking here?" if m["kind"] == "speech" else f"Does the green {who} make a sound here?"
    return dict(clip=q["clip"], video=q["video"], start_s=q["start_s"], end_s=q["end_s"], trim=[m["t0"], m["t1"]], tags=[],
                proposal=m, files=f"{q['k']}.{q['clip']}", ask=ask, found_by=m["kind"],
                sound=sound_file(q["work"], q["clip"], m))


def make_check_handler(works, items):
    works = [os.path.abspath(w) for w in works]
    by_id = {q["id"]: q for q in items}

    class C(verify.make_verify_handler(works)):
        def do_GET(self):
            p = unquote(self.path.split("?")[0])
            if p == "/api/queue":
                return self._json([dict(id=q["id"], verdict=q["verdict"], noun="Label") for q in items])
            m = re.match(r"^/api/item/([^/]+)$", p)
            if m:
                q = by_id.get(m.group(1))
                if not q:
                    return self._json({"error": "no such label"}, 404)
                answers = _read(answer_path(q["work"], q["clip"])) or []
                return self._json(dict(auto=item(q), tracks=_read(os.path.join(q["work"], "clips", q["clip"], "tracks.json"), {}),
                                       answer=next((a for a in answers if a["label"] == q["label"]), None) or q.get("old")))
            return super().do_GET()

        def do_POST(self):
            m = re.match(r"^/api/answer/([^/]+)$", unquote(self.path))
            q = by_id.get(m.group(1)) if m else None
            if not q:
                return self._json({"error": "no such label"}, 404)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                out = verify.clean_answer(body, dict(clip=q["clip"], proposal=None), VERDICTS)
            except (ValueError, KeyError, TypeError, IndexError) as e:
                return self._json({"error": str(e)}, 400)
            for k in ("proposal", "spike_s"):
                out.pop(k)
            with LOCK:
                answers = _read(answer_path(q["work"], q["clip"])) or []
                gone = [q["label"]] + ([q["old"]["label"]] if q.get("old") else [])
                answers = [a for a in answers if a["label"] not in gone] + [dict(out, label=q["label"])]
                os.makedirs(os.path.join(q["work"], "checked"), exist_ok=True)
                write_json_atomic(answer_path(q["work"], q["clip"]), answers)
            q["verdict"] = out["verdict"]
            self._json({"ok": True})

    return C


def serve(b):
    import mimetypes
    mimetypes.add_type("audio/wav", ".wav")
    mimetypes.add_type("video/mp4", ".mp4")
    items = queue(b.work, b.hand_root, b.unmarked, b.leftover)
    if not items:
        sys.exit("[check] no labels to check" + (" in the clips you labelled from scratch" if b.unmarked else
                 ": run sources label on clips you have not labelled from scratch"))
    for q in items:  # an answer given to an earlier version of this label
        _, labs, answers, got, _ = load(q["work"], q["clip"])
        i = labs.index(q["label"])
        q["old"] = answers[got[i]] if i in got else None
    srv = ThreadingHTTPServer((b.host, b.port), make_check_handler(b.work, items))
    n = Counter(q["label"]["kind"] for q in items)
    print(f"[check] {len(items)} labels in {len({(q['k'], q['clip']) for q in items})} clips ("
          + ", ".join(f"{k} {n[k]}" for k in KINDS if n[k]) + f"), {sum(bool(q['verdict']) for q in items)} checked, "
          f"on http://{b.host}:{b.port}  (Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


# ---------- report ----------

def outcome(q, tracks, w):
    if q["verdict"] != "source":
        return {"offscreen": "source not on screen", "no_sound": "no real sound", "unclear": "can't tell"}[q["verdict"]]
    return "right" if same(q["label"], q, tracks, (q["t0"] + q["t1"]) / 2, w) else "wrong object"


def report(works, save):
    rows, frames, seen, drawn = [], [], Counter(), set()
    for work, cid, meta in verify.clip_dirs(works):
        answers = _read(answer_path(work, cid)) or []
        if not answers:
            continue
        src = _read(out_path(work, cid)) or {}
        vid, hfov = src.get("video", work), src.get("hfov") or meta["hfov"]
        tracks, w, h = load_tracks(os.path.join(work, "clips", cid))
        seen["clips"] += 1
        for q in sorted(answers, key=lambda q: q["label"]["t0"]):
            m = q["label"]
            r = outcome(q, tracks, w)
            row = dict(video=vid, work=work, clip=cid, start_s=meta["start_s"], found_by=m["kind"], label_cls=m["cls"], result=r,
                       sound=m.get("stem") or m.get("sound") or "", note=q.get("note", ""))
            if q["verdict"] == "source":
                c, az = manual_azimuth(q, tracks, w, h, hfov)
                on = np.isfinite(az)
                row.update(t0=q["t0"], t1=q["t1"], cls=q["cls"], track_id="" if q["track_id"] is None else q["track_id"],
                           point=json.dumps(q["point"]) if q["point"] else "",
                           moved=int(abs(q["t0"] - m["t0"]) > 0.1 or abs(q["t1"] - m["t1"]) > 0.1),
                           azimuth_mean=r3(np.nanmean(az)) if on.any() else "", seen_share=r3(on.mean()) if len(on) else 0)
                for t, z in zip(c, az):
                    key = (work, cid, str(q["track_id"] if q["track_id"] is not None else q["point"]), r3(t))
                    if key not in drawn:  # two labels on one object may overlap
                        drawn.add(key)
                        frames.append(dict(video=vid, work=work, clip=cid, time_s=r3(t), source_time_s=r3(meta["start_s"] + t),
                                           cls=q["cls"], track_id=row["track_id"], visible=int(np.isfinite(z)), azimuth_deg=r3(z)))
            rows.append(row)
    if not rows:
        sys.exit("[check] no checked labels yet")
    kept = [r for r in rows if "t0" in r]

    def line(name, g):
        o = Counter(r["result"] for r in g)
        ok = [int(r["result"] == "right") for r in g if r["result"] in RESULTS]
        return f"| {name} | {wilson(ok)} | " + " | ".join(str(o[k]) for k in RESULTS[1:] + ("can't tell",)) + " |"

    L = ["# The new labels, checked by hand", "", f"{len(rows)} labels checked in {seen['clips']} clips.", "",
         "| | right | wrong object | source not on screen | no real sound | can't tell (not counted) |", "|---" * 6 + "|"]
    L += [line(k, [r for r in rows if r["found_by"] == k]) for k in KINDS if any(r["found_by"] == k for r in rows)]
    L += [line(f"on a {c}", [r for r in rows if r["label_cls"] == c]) for c in sorted({r["label_cls"] for r in rows})]
    L += [line("**all**", rows), "",
          f"You confirmed or corrected {len(kept)} sources, and moved the start or end of {sum(r['moved'] for r in kept)}. "
          "They are in labels.csv.", "",
          "Brackets are 95 % intervals, and somewhat too narrow: labels from one clip tend to be right or wrong together. "
          "This says how often a label is right, not how many sounds were missed.",
          "The angles come from the box you confirmed and the camera FOV, not from a measurement."]
    text = "\n".join(L) + "\n"
    os.makedirs(save, exist_ok=True)
    with open(os.path.join(save, "report.md"), "w") as f:
        f.write(text)
    verify.write_csv(os.path.join(save, "checked.csv"), rows)
    if kept:
        verify.write_csv(os.path.join(save, "labels.csv"), kept)
        verify.write_csv(os.path.join(save, "frames.csv"), frames)
    print(text + f"\n[check] saved in {save}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m soundloc.manual.check", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("serve", help="the review page")
    p.add_argument("--work", nargs="+", required=True)
    p.add_argument("--hand-root", default="out", help='leave out clips labelled from scratch below here ("" = keep all)')
    p.add_argument("--unmarked", action="store_true", help="only clips you labelled from scratch, where you marked nothing")
    p.add_argument("--leftover", action="store_true", help="also show the leftover guesses")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8766)
    p = sub.add_parser("report", help="how often the labels are right, and the ones you confirmed")
    p.add_argument("--work", nargs="+", required=True)
    p.add_argument("--save", default="out/checked")
    b = ap.parse_args(argv)
    serve(b) if b.cmd == "serve" else report(b.work, b.save)


if __name__ == "__main__":
    main()
