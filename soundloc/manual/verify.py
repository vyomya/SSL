"""Run the automatic DOA labeller on prepared clips, then check its labels by hand, one click per clip.

  # clips and tracks only; no sound separation is needed here
  python -m soundloc.manual prepare --work out/auto_london --url "https://..." --limit 0 --yolo yolo11n.pt \\
      --separator none
  python -m soundloc.manual.verify label  --work out/auto_london out/auto_vikk_* --tagger panns
  python -m soundloc.manual.verify serve  --work out/auto_london out/auto_vikk_*      # then open localhost:8766
  python -m soundloc.manual.verify report --work out/auto_london out/auto_vikk_*

label   soundloc.label's own steps and thresholds on each clip's stereo mix and saved tracks -> WORK/auto/<clip>.json.
        Every clip is decided four ways, all scored on the same answers:
          as_is       what soundloc.label does
          video_lean  the ILD lean removed is the median over all the video's clips, not this clip's, so a source that
                      stays on one side for a whole clip keeps its side
          still       video_lean, and a source that hardly moves (azimuth std < 2 deg) is judged by which side it is
                      on. As is, its box jitter is correlated with the ILD, which is noise and can reject the source
          close       as_is, but no label when the picked object's box fills less than --min-box of the frame height
                      (what soundloc.label --min-box does): the source is then often off screen
        You review the as_is label, or the first other version's where as_is gave none.
        Clips that overlap one you labelled by hand below --hand-root are left out, so those stay an unseen test set.
serve   verify.html: the video with the automatic pick in green. Correct / click the right source / not on screen /
        can't tell. Clips come in a fixed random order over all videos, so stopping early still gives a fair sample.
        A share of the clips no version labelled is mixed in, to see what it misses. Answers are saved at once
        to WORK/verified/<clip>.json (never to manual/).
report  report.md (how often it is right, per video, with 95 % intervals), labels.csv (one row per checked label) and
        frames.csv (azimuth of the checked source per 100 ms), all from your answers.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from http.server import ThreadingHTTPServer
from urllib.parse import unquote

import numpy as np

from ..label import match
from ..label.audio import follow
from ..persist import r3, write_json_atomic
from .__main__ import build_parser
from .compare import ILD_DB, MOVING_DEG, SIDE_DEG, SR, manual_azimuth
from .evaluate import video_name, wilson
from .prepare import load_tracks
from .server import _read, make_handler

UI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify.html")
RUNS = (("as_is", "as is"), ("video_lean", "video lean"), ("still", "video lean + still sources by side"),
        ("close", "as is, close objects only"))
GAVE = ("right", "wrong object", "source not on screen")
VERDICTS = ("source", "offscreen", "unclear")


def clip_dirs(works):
    """[(work, clip id, clip.json)] of every prepared clip."""
    out = []
    for w in works:
        found = sorted(glob.glob(os.path.join(w, "clips", "*", "clip.json")))
        if not found:
            print(f"[verify] no prepared clips in {w}")
        out += [(w, os.path.basename(os.path.dirname(f)), _read(f, {})) for f in found]
    return out


def hand_labelled(root):
    """{video: [(start, end)]} of the clips labelled from scratch (manual/) anywhere below root."""
    out = defaultdict(list)
    for f in glob.glob(os.path.join(root, "**", "manual", "*.json"), recursive=True):
        m = _read(f, {})
        w = os.path.dirname(os.path.dirname(f))
        meta = _read(os.path.join(w, "clips", str(m.get("clip")), "clip.json"))
        if m.get("status") == "labelled" and m.get("labels") and meta:
            out[video_name(meta, w)].append((meta["start_s"], meta["end_s"]))
    return out


# ---------- label ----------

_side = match._side


def side_still(ild, az, w):
    """match._side, but a source that hardly moves scores by side alone: same side +1, other side -1, and no opinion
    (nan) when it is near the centre or the sound leans to neither side."""
    ok = np.isfinite(ild) & np.isfinite(az) & (w > 0)
    if not ok.any() or np.std(az[ok]) >= MOVING_DEG:
        return _side(ild, az, w)
    m, z = float(np.average(ild[ok], weights=w[ok])), float(np.mean(az[ok]))
    if abs(m) < ILD_DB or abs(z) < SIDE_DEG:
        return np.nan
    return float(np.sign(m * z)) * min(1.0, ok.sum() / match.FULL_HOPS)


def decide(snd, lean, side, min_box, tracks, w, h, hfov, tags, a):
    """match.score_tracks + match.pick with `lean` (dB, L - R) removed from the ILD instead of the clip's median, and
    `side` as the matcher's side term."""
    s = dict(snd, ild_lr_db=snd["ild_lr_db"] + snd["bias_db"] - lean)
    match._side = side
    try:
        scored, _ = match.score_tracks(s, tracks, w, h, hfov, tags, a.tag_min_p, a.spike_win, a.min_near)
    finally:
        match._side = _side
    status, tid, d, margin = match.pick(scored, a.min_coverage, a.min_score, a.min_margin)
    if status != "labelled":
        return dict(status=status, reason=d)
    if d["near_size"] < min_box:
        return dict(status="off_screen", reason=f"{d['cls']} fills only {d['near_size']:.2f} of the frame height")
    return dict(status=status, reason="", track_id=int(tid), cls=d["cls"], score=r3(d["score"]), margin=r3(margin),
                side_corr=r3(d["side"]), coverage=r3(d["coverage"]),
                box_height=r3(d["near_size"]))


def label(works, a, hand_root, share, min_box):
    import soundfile as sf
    hand = hand_labelled(hand_root) if hand_root else {}
    todo, leans, skipped, bad = [], defaultdict(list), 0, 0
    for work, cid, meta in clip_dirs(works):
        d, vid = os.path.join(work, "clips", cid), video_name(meta, work)
        out = os.path.join(work, "auto", cid + ".json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        try:
            x, sr = sf.read(os.path.join(d, "mix.wav"), dtype="float32", always_2d=True)
            if sr != SR or x.shape[1] != 2:
                raise ValueError(f"mix.wav is {sr} Hz, {x.shape[1]} channels")
            snd = follow(x, SR, a.fmin, a.fmax, a.spike_db, a.keep_db, a.max_gap, a.max_len, a.bg_pct, a.sig_db)
            if snd:
                leans[vid].append(snd["bias_db"])
            if any(min(meta["end_s"], t1) - max(meta["start_s"], t0) > 0 for t0, t1 in hand.get(vid, ())):
                skipped += 1
                if os.path.exists(out):  # labelled by hand since the last run
                    os.remove(out)
                continue
            tags = [tuple(t) for t in meta.get("tags", [])]
            if snd and a.tagger:
                from ..semantic import tag_clip
                t0, t1 = snd["trim"]
                tags = tag_clip(x[int(t0 * SR):int(t1 * SR)].mean(1), SR)[0]
            todo.append((out, cid, vid, meta, snd, tags, load_tracks(d)))
        except Exception as e:  # one bad clip must not stop a batch
            bad += 1
            print(f"  {work} {cid}: skipped, {type(e).__name__}: {str(e)[:200]}")
    n = defaultdict(Counter)
    for out, cid, vid, meta, snd, tags, (tracks, w, h) in todo:
        hfov = a.hfov or meta["hfov"]
        res = dict(clip=cid, video=vid, start_s=meta["start_s"], end_s=meta["end_s"], hfov=hfov,
                   stereo=meta.get("stereo", ""), tags=[[t, r3(p)] for t, p in tags])
        if snd is None:
            none = dict(status="no_sound", reason=f"nothing rises {a.spike_db:g} dB above the background")
            res["runs"] = {k: none for k, _ in RUNS}
        else:
            clip_lean, vid_lean = snd["bias_db"], float(np.median(leans[vid]))
            how = dict(as_is=(clip_lean, _side, 0), video_lean=(vid_lean, _side, 0), still=(vid_lean, side_still, 0),
                       close=(clip_lean, _side, min_box))
            res.update(spike_s=r3(snd["spike_s"]), trim=[r3(t) for t in snd["trim"]],
                       lean_db=dict(clip=r3(clip_lean), video=r3(vid_lean)),
                       runs={k: decide(snd, *how[k], tracks, w, h, hfov, tags, a) for k, _ in RUNS})
        res["proposal"] = next((dict(run=k, track_id=r["track_id"], cls=r["cls"]) for k, r in res["runs"].items()
                                if r["status"] == "labelled"), None)
        res["sampled"] = fraction(res) < share
        write_json_atomic(out, res)
        n[vid]["clips"] += 1
        n[vid].update(k for k, r in res["runs"].items() if r["status"] == "labelled")
    print(f"[verify] {len(todo)} clips labelled, {skipped} left out (overlap your hand labels below "
          f"{hand_root or '-'}), {bad} unreadable")
    for vid, c in sorted(n.items()):
        print(f"  {vid}: {c['clips']} clips; labels: " + ", ".join(f"{k} {c[k]}" for k, _ in RUNS))


# ---------- serve ----------

def fraction(auto, salt=""):
    """A fixed pseudo-random number in [0, 1) per clip: which unlabelled clips are shown, and the review order."""
    return int(hashlib.md5(f"{salt}{auto['video']}|{auto['start_s']}".encode()).hexdigest()[:8], 16) / 16 ** 8


def queue(works):
    """[(order, work index, auto)]: every clip some version labelled, and a sample of those with a sound but no label."""
    out = []
    for k, w in enumerate(works):
        for f in glob.glob(os.path.join(w, "auto", "*.json")):
            au = _read(f)
            if not au:
                continue
            if au["proposal"] or (au["sampled"] and au["runs"]["as_is"]["status"] != "no_sound"):
                out.append((fraction(au, "order"), k, au))
    return sorted(out, key=lambda r: (r[0], r[1]))


def answer_path(work, cid):
    return os.path.join(work, "verified", cid + ".json")


def clean_answer(body, au, verdicts=VERDICTS):
    """The posted answer as it is saved; ValueError if it is not usable."""
    if body.get("verdict") not in verdicts:
        raise ValueError("unknown verdict")
    out = dict(clip=au["clip"], verdict=body["verdict"], spike_s=au.get("spike_s"), note=str(body.get("note", "")),
               proposal=au["proposal"], saved_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if body["verdict"] == "source":
        t0, t1 = float(body["t0"]), float(body["t1"])
        if not 0 <= t0 < t1:
            raise ValueError("end must be after start")
        out.update(t0=t0, t1=t1, track_id=None, point=None, cls=body.get("cls") or "spot")
        if body.get("track_id") is not None:
            out["track_id"] = int(body["track_id"])
        else:
            out["point"] = [float(body["point"][0]), float(body["point"][1])]
    return out


def make_verify_handler(works):
    """server.py's handler (file serving with Range), over several work folders: a clip's id is <work index>.<clip>."""
    works = [os.path.abspath(w) for w in works]

    class V(make_handler(works[0])):
        def _clip_dir(self, key):
            m = re.match(r"^(\d+)\.([A-Za-z0-9_-][A-Za-z0-9_.-]*)$", key)
            if not m or int(m.group(1)) >= len(works):
                return None
            d = os.path.join(works[int(m.group(1))], "clips", m.group(2))
            return d if os.path.isdir(d) else None

        def _where(self, key):
            d = self._clip_dir(key)
            return (os.path.dirname(os.path.dirname(d)), os.path.basename(d)) if d else (None, None)

        def do_GET(self):
            p = unquote(self.path.split("?")[0])
            if p in ("/", "/index.html"):
                return self._file(UI)
            if p == "/api/queue":
                return self._json([dict(id=f"{k}.{au['clip']}", video=au["video"], start_s=au["start_s"],
                                        verdict=(_read(answer_path(works[k], au["clip"])) or {}).get("verdict", ""))
                                   for _, k, au in queue(works)])
            m = re.match(r"^/api/item/([^/]+)$", p)
            if m:
                w, cid = self._where(m.group(1))
                au = _read(os.path.join(w, "auto", cid + ".json")) if w else None
                if not au:
                    return self._json({"error": "no such clip"}, 404)
                return self._json(dict(auto=au, tracks=_read(os.path.join(w, "clips", cid, "tracks.json"), {}),
                                       answer=_read(answer_path(w, cid))))
            if p.startswith("/files/"):
                return super().do_GET()
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            m = re.match(r"^/api/answer/([^/]+)$", unquote(self.path))
            w, cid = self._where(m.group(1)) if m else (None, None)
            au = _read(os.path.join(w, "auto", cid + ".json")) if w else None
            if not au:
                return self._json({"error": "no such clip"}, 404)
            try:
                out = clean_answer(json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)))), au)
            except (ValueError, KeyError, TypeError, IndexError) as e:
                return self._json({"error": str(e)}, 400)
            os.makedirs(os.path.join(w, "verified"), exist_ok=True)
            write_json_atomic(answer_path(w, cid), out)
            self._json({"ok": True})

    return V


def serve(works, host, port):
    import mimetypes
    mimetypes.add_type("audio/wav", ".wav")
    mimetypes.add_type("video/mp4", ".mp4")
    q = queue(works)
    if not q:
        sys.exit("[verify] nothing to review: run the label step first")
    n = sum(bool(au["proposal"]) for _, _, au in q)
    srv = ThreadingHTTPServer((host, port), make_verify_handler(works))
    print(f"[verify] {n} automatic labels + {len(q) - n} clips without one, on http://{host}:{port}  (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


# ---------- report ----------

def outcome(run, ans):
    """One labeller decision against your answer: right / wrong object / not on screen, or for no label: missed (you
    found the source) / right to give none."""
    if run["status"] == "labelled":
        if ans["verdict"] == "offscreen":
            return "source not on screen"
        same = ans["track_id"] is not None and int(ans["track_id"]) == run["track_id"]
        return "right" if same else "wrong object"
    return "missed" if ans["verdict"] == "source" else "right to give none"


def gather(works):
    rows, frames, stale, unclear = [], [], 0, Counter()
    for work, cid, meta in clip_dirs(works):
        ans, au = _read(answer_path(work, cid)), _read(os.path.join(work, "auto", cid + ".json"))
        if not ans or not au:
            continue
        if any(k not in au["runs"] for k, _ in RUNS):
            sys.exit(f"[verify] {work}/auto is from an older version: run the label step again (your answers are kept)")
        if ans["verdict"] == "unclear":
            unclear["clips"] += 1
            unclear.update(k for k, _ in RUNS if au["runs"][k]["status"] == "labelled")
            continue
        if ans.get("spike_s") != au.get("spike_s"):  # relabelled since with other settings: a different sound
            stale += 1
            continue
        row = dict(video=au["video"], work=work, clip=cid, start_s=au["start_s"], verdict=ans["verdict"],
                   proposed_by=(au["proposal"] or {}).get("run", ""), sampled=int(au["sampled"]),
                   as_is_status=au["runs"]["as_is"]["status"], note=ans.get("note", ""))
        for k, _ in RUNS:
            r = au["runs"][k]
            row.update({f"{k}_outcome": outcome(r, ans), f"{k}_track": r.get("track_id", "")})
        if ans["verdict"] == "source":
            tracks, w, h = load_tracks(os.path.join(work, "clips", cid))
            c, az = manual_azimuth(ans, tracks, w, h, au["hfov"])
            seen = np.isfinite(az)
            row.update(t0=ans["t0"], t1=ans["t1"], cls=ans["cls"], point=json.dumps(ans["point"]) if ans["point"] else "",
                       track_id="" if ans["track_id"] is None else ans["track_id"],
                       azimuth_mean=r3(np.nanmean(az)) if seen.any() else "", seen_share=r3(seen.mean()))
            frames += [dict(video=au["video"], work=work, clip=cid, time_s=r3(t), source_time_s=r3(au["start_s"] + t),
                            cls=ans["cls"], track_id=row["track_id"], visible=int(np.isfinite(z)),
                            azimuth_deg=r3(z)) for t, z in zip(c, az)]
        rows.append(row)
    return rows, frames, stale, unclear


def report_text(rows, stale, unclear):
    vids = sorted({r["video"] for r in rows})
    groups = [(v, [r for r in rows if r["video"] == v]) for v in vids] + [("**all**", rows)]
    L = ["# Automatic labels, checked by hand", "",
         f"{len(rows)} clips checked, {unclear['clips']} more marked \"can't tell\" and left out. "
         "Brackets are 95 % intervals.", "", "## When it gives a label, is it right?", "",
         "| video | " + " | ".join(n for _, n in RUNS) + " |", "|---" * (len(RUNS) + 1) + "|"]
    for v, g in groups:
        L.append(f"| {v} | " + " | ".join(wilson([int(r[f"{k}_outcome"] == "right") for r in g
                                                  if r[f"{k}_outcome"] in GAVE]) for k, _ in RUNS) + " |")
    L += ["", "- **as is**: the labeller as it runs today.",
          "- **video lean**: subtracts the whole video's usual left/right balance, not each clip's.",
          "- **still sources by side**: also judges a source that hardly moves by the side it is on.",
          "- **close objects only**: drops a label when the picked object is small in the frame.", "",
          "You saw one version's pick while answering (as is, where it had one), which favours that version a little.",
          "", "## What goes wrong", "",
          "| version | wrong object | source not on screen | can't tell (not counted) | finds your source, of the checked clips "
          "that show one |", "|---|---|---|---|---|"]
    src = [r for r in rows if r["verdict"] == "source"]
    for k, name in RUNS:
        o = Counter(r[f"{k}_outcome"] for r in rows)
        L.append(f"| {name} | {o['wrong object']} | {o['source not on screen']} | {unclear[k]} | "
                 f"{wilson([int(r[f'{k}_outcome'] == 'right') for r in src])} |")
    none = [r for r in rows if r["sampled"] and not r["proposed_by"]]
    L += ["", "Clips no version labelled (a random sample): a source was visible after all in "
              f"{wilson([int(r['verdict'] == 'source') for r in none])}."]
    L += ["", "The angles in labels.csv and frames.csv come from the box you confirmed and the camera FOV, not from a "
              "measurement."]
    if stale:
        L += ["", f"{stale} answers not counted: the automatic labels were made again since and now follow another "
                  "sound in that clip. Review those clips again."]
    return "\n".join(L) + "\n"


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)


def report(works, save):
    rows, frames, stale, unclear = gather(works)
    if not rows:
        sys.exit(f"[verify] no checked clips to report ({unclear['clips']} can't tell, {stale} out of date)")
    os.makedirs(save, exist_ok=True)
    text = report_text(rows, stale, unclear)
    with open(os.path.join(save, "report.md"), "w") as f:
        f.write(text)
    write_csv(os.path.join(save, "labels.csv"), rows)
    write_csv(os.path.join(save, "frames.csv"), frames)
    print(text + f"\n[verify] saved report.md, labels.csv and frames.csv in {save}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m soundloc.manual.verify", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("label", help="run the automatic labeller on prepared clips")
    p.add_argument("--work", nargs="+", required=True)
    p.add_argument("--hand-root", default="out", help='leave out clips labelled by hand below here ("" = keep all)')
    p.add_argument("--tagger", choices=["panns"], help="tag each sound with PANNs, as soundloc.label --tagger "
                                                       "(else: tags saved at prepare, if any)")
    p.add_argument("--hfov", type=float, help="override the FOV saved at prepare")
    p.add_argument("--min-box", type=float, default=0.5, help="box height cut-off of the 'close' version")
    p.add_argument("--no-label-share", type=float, default=0.25,
                   help="share of the clips without any label that the review page also shows")
    p = sub.add_parser("serve", help="the review page")
    p.add_argument("--work", nargs="+", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8766)
    p = sub.add_parser("report", help="score the labeller against your answers and export the checked labels")
    p.add_argument("--work", nargs="+", required=True)
    p.add_argument("--save", default="out/verified")
    b = ap.parse_args(argv)
    if b.cmd == "label":
        a = build_parser().parse_args(["compare", "--work", "-"])  # soundloc.label's thresholds, from one place
        a.tagger, a.hfov = b.tagger, b.hfov
        label(b.work, a, b.hand_root, b.no_label_share, b.min_box)
    elif b.cmd == "serve":
        serve(b.work, b.host, b.port)
    else:
        report(b.work, b.save)


if __name__ == "__main__":
    main()
