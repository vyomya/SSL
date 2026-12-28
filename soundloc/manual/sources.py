"""Automatic labels made the way you label by hand: every sound you can tell apart gets its own object and its own
start and end, instead of one label for the loudest sound of the clip.

  python -m soundloc.manual.sources label --work out/vikk3 --asd ~/Light-ASD --yunet ~/yunet_n_640_640.onnx
  python -m soundloc.manual.sources compare --work out/vikk1 out/vikk2 out/vikk3          # needs your labels in manual/

label   five finders, each on the clip as it is; WORK/sources/<clip>.json, nothing else is written:
          speech    each visible face that is talking while speech is heard (faces.py). Two people at once give two
                    labels. Chatter in the background never drops one
          movement  a sound, however quiet, that comes and goes with an object's movement (motion.py)
          animal    a separated panting, barking or paw sound while exactly one animal is in view
          leftover  a burst in the mix minus speech (residual) while exactly one animal and no vehicle is in view. A
                    guess, so compare shows it apart
          stems     each separated sound that is not speech (stems/, where prepare made them), matched by today's
                    labeller to the objects that can make it
        Each speech label also gets a voice number, the same voice over all clips of a video, and how often that voice
        is heard while its speaker is visible.
compare your from-scratch labels against these, and against today's labeller on the same clips. Your labels need not
        list every sound, so an automatic label where you marked nothing is counted apart, not as wrong.
"""
import argparse
import csv
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

from ..label.vision import direction
from ..persist import r3, write_json_atomic
from . import faces, motion, residual, separate
from .__main__ import build_parser
from .compare import SR, ours
from .evaluate import video_name, wilson
from .overlap import same
from .prepare import load_tracks
from .server import _read
from .verify import clip_dirs

TALKING = 2.0       # Light-ASD score from which a face counts as talking; set on one 20 s video, so check it
KEEP_FROM = 0.0     # lower scores are saved too, so that compare can show other cut-offs
PAUSE, SHORT = 10, 12   # frames of 25: pauses bridged within one label, shortest label
SHARED = 0.3        # s two labels must have in common to be about the same moment
KINDS = ("speech", "movement", "stem", "animal", "leftover")
MAIN = KINDS[:4]    # leftover is a guess: on only when asked for
ANIMAL_SOUND = re.compile(r"\b(dog|bark\w*|pant\w*|breath\w*|paws?|growl\w*|howl\w*|whimper\w*|clip.?clop|hooves|animal|sniff\w*)\b")


def out_path(work, cid):
    return os.path.join(work, "sources", cid + ".json")


# ---------- label ----------

def person_of(box, first, tracks):
    """The YOLO person whose upper half holds this face most of the time, else None."""
    best = (0.5, None)
    for tid, tr in tracks.items():
        if tr["cls"] != "person" or not len(tr["t"]):
            continue
        hit = []
        for i in range(0, len(box), 5):
            j = int(np.argmin(np.abs(tr["t"] - (first + i) / faces.FPS)))
            x0, y0, x1, y1 = tr["box"][j]
            cx, cy = (box[i][0] + box[i][2]) / 2, (box[i][1] + box[i][3]) / 2
            hit.append(abs(tr["t"][j] - (first + i) / faces.FPS) < 0.1 and x0 <= cx <= x1 and y0 <= cy <= (y0 + y1) / 2)
        best = max(best, (float(np.mean(hit)), tid), key=lambda r: r[0])
    return best[1]


def speech(grey, found, cuts, mono, talk, lips, tracks, w, h, hfov):
    out = []
    heard = np.array([talk[int(k / 25 * 16000):int((k + 1) / 25 * 16000)].any() for k in range(len(grey))])
    for first, box in faces.follow_faces(found, cuts):
        s = lips.score(faces.crops(grey, first, box), mono, first)
        on = heard[first:first + len(s)]
        for i, j in faces.spans((s > KEEP_FROM) & on, PAUSE, SHORT):
            b = box[(i + j) // 2]
            az = [direction(q, "face", w, h, hfov)[0] for q in box[i:j]]
            out.append(dict(kind="speech", track_id=person_of(box[i:j], first + i, tracks), cls="person",
                            point=[r3((b[0] + b[2]) / 2), r3((b[1] + b[3]) / 2)], t0=r3((first + i) / 25),
                            t1=r3((first + j) / 25), score=r3(np.median(s[i:j])), az=r3(np.mean(az)),
                            frames=[r3(v) for v in s[i:j]]))
    return out


def other_sounds(d, meta, n):
    """[(name, audio)] of the separated sounds and residuals that are not speech, whatever their prompt."""
    import soundfile as sf
    out = []
    for s in meta.get("stems", []):
        f = os.path.join(d, s["file"])
        if s.get("kind") != "residual" and residual.SPEECH.search(s["name"].replace("_", " ") + " " + s.get("text", "").lower()):
            continue
        if os.path.exists(f):
            y, sr = sf.read(f, dtype="float32", always_2d=True)
            if sr == SR and len(y) == n:
                out.append((s["name"], y))
    return out


def from_stems(d, meta, tracks, w, h, hfov, a):
    import soundfile as sf
    makes = defaultdict(set)
    for cls, text in separate.CLASS_PROMPTS.items():
        makes[text] |= motion.ANIMALS if cls in motion.ANIMALS else {cls}
    out = []
    for s in meta.get("stems", []):
        cls = makes.get(s["text"], set()) - {"person"}
        mine = {k: v for k, v in tracks.items() if v["cls"] in cls}
        f = os.path.join(d, s["file"])
        if not mine or not os.path.exists(f):
            continue
        x, sr = sf.read(f, dtype="float32", always_2d=True)
        r = ours(x, mine, w, h, hfov, a) if sr == SR and x.shape[1] == 2 else dict(status="unreadable")
        if r["status"] == "labelled":
            out.append(dict(kind="stem", stem=s["name"], track_id=int(r["track"]), cls=r["cls"], point=None,
                            t0=r3(r["trim"][0]), t1=r3(r["trim"][1])))
    return out


def azimuth(lab, tracks, w, h, hfov):
    tr = tracks[lab["track_id"]]
    m = (tr["t"] >= lab["t0"] - 0.1) & (tr["t"] <= lab["t1"] + 0.1)
    return r3(np.mean([direction(b, tr["cls"], w, h, hfov)[0] for b in tr["box"][m]])) if m.any() else ""


def save(work, cid, vid, hfov, labs, share, why):
    os.makedirs(os.path.join(work, "sources"), exist_ok=True)
    write_json_atomic(out_path(work, cid), dict(clip=cid, video=vid, hfov=hfov, speech_share=r3(share), labels=labs,
                                             movement=why))


def label(b):
    import soundfile as sf
    from scipy.signal import resample_poly
    a = build_parser().parse_args(["compare", "--work", "-"])
    clips = [c for c in clip_dirs(b.work) if not b.only_labelled
             or (_read(os.path.join(c[0], "manual", c[1] + ".json")) or {}).get("status") in ("labelled", "no_source")]
    if not clips:
        sys.exit("[sources] no clips to label")
    import cv2
    cv2.FaceDetectorYN.create(b.yunet, "", (640, 360)).detect(np.zeros((360, 640, 3), np.uint8))  # fail now, not per clip
    lips = faces.Lips(b.asd, b.device)
    ears = faces.Voices(b.device)
    done, prints, bad = [], defaultdict(list), 0
    for n, (work, cid, meta) in enumerate(clips):
        d = os.path.join(work, "clips", cid)
        try:
            x, sr = sf.read(os.path.join(d, "mix.wav"), dtype="float32", always_2d=True)
            if sr != SR or x.shape[1] != 2:
                raise ValueError(f"mix.wav is {sr} Hz, {x.shape[1]} channels")
            tracks, w, h = load_tracks(d)
            hfov = b.hfov or meta["hfov"]
            mono = resample_poly(x.mean(1), 1, 3).astype(np.float32)
            grey, found, cuts = faces.read_video(os.path.join(d, "video.mp4"), b.yunet)
            if not grey:
                raise ValueError("no video frames")
            talk = ears.speech(mono)
            labs = speech(grey, found, cuts, mono, talk, lips, tracks, w, h, hfov)
            heard = [("mix", x)] + other_sounds(d, meta, len(x))
            moves, why = ([], dict(reason="the video cuts to another shot", objects=[])) if cuts else \
                motion.match(grey, heard, SR, tracks)
            more = [dict(m, kind="movement", point=None) for m in moves]
            more += from_stems(d, meta, tracks, w, h, hfov, a)
            kinds = {q["name"]: q for q in meta.get("stems", [])}
            named = [q for q in heard[1:] if kinds[q[0]].get("kind") != "residual"
                     and ANIMAL_SOUND.search((q[0].replace("_", " ") + " " + kinds[q[0]].get("text", "")).lower())]
            left = sorted((q for q in heard[1:] if kinds[q[0]].get("kind") == "residual"),
                          key=lambda q: -len(kinds[q[0]].get("subtracts", [])))[:1]
            for kind, snds in (("animal", named), ("leftover", left)):
                more += [dict(m, kind=kind, point=None) for m in motion.only_one(x, snds, SR, tracks, len(x) / SR, kind == "animal")]
            for m in more:
                m["az"] = azimuth(m, tracks, w, h, hfov)
            vid = video_name(meta, work)
            prints[vid] += [(len(done), t, e) for t, e in ears.prints(mono, talk)]
            done.append((work, cid, vid, hfov, labs + more, float(talk.mean()), why))
            save(*done[-1])  # now, in case the job is stopped; again below with the voices
            print(f"  {n + 1}/{len(clips)} {cid}: " + ", ".join(
                f"{k} {sum(m['kind'] == k and m.get('score', 9) >= TALKING for m in labs + more)}" for k in KINDS), flush=True)
        except Exception as e:  # one bad clip must not stop a batch
            bad += 1
            print(f"  {n + 1}/{len(clips)} {cid}: skipped, {type(e).__name__}: {str(e)[:200]}", flush=True)
    for vid, ps in prints.items():
        name_voices(ps, done)
    for r in done:
        save(*r)
    c = Counter(m["kind"] for r in done for m in r[4] if m.get("score", 9) >= TALKING)
    print(f"[sources] {len(done)} clips, {bad} unreadable; labels: " + ", ".join(f"{k} {c[k]}" for k in KINDS))


def name_voices(ps, done):
    """voice and voice_seen on each speech label: the voice print closest to its middle, and the share of that voice's
    prints during which some visible face is talking for at least half the time."""
    ids = faces.group_voices([e for _, _, e in ps])
    seen, of = defaultdict(list), defaultdict(list)
    for (k, t, _), v in zip(ps, ids):
        on = np.zeros(int(faces.WIN * 25), bool)
        for m in done[k][4]:
            if m["kind"] == "speech" and m["score"] >= TALKING:
                on[max(0, int((m["t0"] - t) * 25)):max(0, int((m["t1"] - t) * 25))] = True
        seen[v].append(on.mean() >= 0.5)
        of[k].append((t + faces.WIN / 2, int(v)))
    for k, here in of.items():
        for m in done[k][4]:
            if m["kind"] == "speech":
                mid = (m["t0"] + m["t1"]) / 2
                t, v = min(here, key=lambda r: abs(r[0] - mid))
                if abs(t - mid) <= faces.WIN / 2:
                    m.update(voice=v, voice_seen=r3(np.mean(seen[v])), voice_prints=len(seen[v]))


# ---------- compare ----------

def chosen(labs, cut=TALKING, kinds=MAIN):
    """The labels a setting keeps. A speech label is cut again at `cut` from its saved scores. Of labels on one object
    that two finders put at mostly the same time, the first in KINDS stays."""
    out = []
    for m in sorted(labs, key=lambda m: KINDS.index(m["kind"])):
        if m["kind"] not in kinds:
            continue
        if m["kind"] != "speech":
            if not any(q["kind"] != "speech" and q["track_id"] == m["track_id"]
                       and common(q, m) > 0.5 * min(q["t1"] - q["t0"], m["t1"] - m["t0"]) for q in out):
                out.append(m)
        else:
            out += [dict(m, t0=m["t0"] + i / 25, t1=m["t0"] + j / 25)
                    for i, j in faces.spans(np.array(m["frames"]) > cut, PAUSE, SHORT)]
    return out


def common(a, b):
    return min(a["t1"], b["t1"]) - max(a["t0"], b["t0"])


def agree(a, b, tracks, w):
    return same(a, b, tracks, (max(a["t0"], b["t0"]) + min(a["t1"], b["t1"])) / 2, w)


def score(hand, labs, tracks, w):
    """(per label of yours: found?, per automatic label: 'same' / 'other' / 'nothing marked')."""
    need = lambda p, q: common(p, q) >= min(SHARED, 0.5 * (p["t1"] - p["t0"]), 0.5 * (q["t1"] - q["t0"]))
    found = [int(any(need(p, q) and agree(q, p, tracks, w) for q in labs)) for p in hand]
    verdict = []
    for q in labs:
        now = [p for p in hand if need(p, q)]
        verdict.append("nothing marked" if not now else "same" if any(agree(q, p, tracks, w) for p in now) else "other")
    return found, verdict


def reason(cid, p, why):
    head = f"| {cid} | {p.get('cls') or 'spot'} | {p['t0']:.1f}-{p['t1']:.1f} | {p.get('stem', '')} | "
    if why is None:
        return head + "| | | | labelled by an older version |"
    o = next((o for o in why["objects"] if p.get("track_id") is not None and int(p["track_id"]) in o["ids"]), None)
    if o is None:
        return head + "| | | | " + ("you marked a spot, not a box" if p.get("track_id") is None else why["reason"]) + " |"
    if "r" not in o:
        return head + f"{o['seen_s']} | | | | on screen for too short a time |"
    return head + f"{o['seen_s']} | {o['r']} | {o['p']} | {o['sound']} | {why['reason'] or 'labelled something else or another moment'} |"


def compare(b):
    import soundfile as sf
    a = build_parser().parse_args(["compare", "--work", "-"])
    ways = [("today's labeller", None), ("new", dict()), ("new, plus leftover sounds", dict(kinds=KINDS))]
    ways += [(f"new, {k} only", dict(kinds=(k,))) for k in KINDS]
    res, rows, n, missed = {k: ([], Counter(), Counter()) for k, _ in ways}, [], Counter(), []
    for work, cid, meta in clip_dirs(b.work):
        man, auto = _read(os.path.join(work, "manual", cid + ".json")), _read(out_path(work, cid))
        if not man or man.get("status") not in ("labelled", "no_source"):
            continue
        if not auto:
            n["without automatic labels, run label first"] += 1
            continue
        d = os.path.join(work, "clips", cid)
        tracks, w, h = load_tracks(d)
        x, _ = sf.read(os.path.join(d, "mix.wav"), dtype="float32", always_2d=True)
        r = ours(x, tracks, w, h, auto["hfov"], a)
        old = [dict(track_id=r["track"], t0=r["trim"][0], t1=r["trim"][1])] if r["status"] == "labelled" else []
        hand = man.get("labels", []) if man["status"] == "labelled" else []
        n["clips"] += 1
        n["labels"] += len(hand)
        n["empty"] += man["status"] == "no_source"
        for name, how in ways:
            labs = old if how is None else chosen(auto["labels"], **how)
            found, verdict = score(hand, labs, tracks, w)
            res[name][0].extend(found)
            res[name][1].update(verdict)
            res[name][2]["on empty clips"] += len(labs) if man["status"] == "no_source" else 0
            if name == "new":
                missed += [reason(cid, p, auto.get("movement")) for p, f in zip(hand, found) if not f and p.get("cls") != "person"]
            if name in ("today's labeller", "new", "new, plus leftover sounds"):
                rows += [dict(work=work, clip=cid, way=name, kind="yours", cls=p.get("cls") or "spot", t0=r3(p["t0"]),
                              t1=r3(p["t1"]), result="found" if f else "missed") for p, f in zip(hand, found)]
                rows += [dict(work=work, clip=cid, way=name, kind=q.get("kind", "loudest"), cls=q.get("cls", ""),
                              t0=r3(q["t0"]), t1=r3(q["t1"]), result=v) for q, v in zip(labs, verdict)]
    if not n["clips"]:
        sys.exit(f"[sources] nothing to compare {dict(n)}")
    L = ["# Labels made your way, against your own", "",
         f"{n['labels']} labels of yours in {n['clips']} clips, {n['empty']} of them marked 'no clear source'."
         + "".join(f" {v} clips {k}." for k, v in n.items() if k.startswith("without")), "",
         "| | your labels it found | right, where you marked something then | other object | where you marked nothing | "
         "on 'no clear source' clips |", "|---" * 6 + "|"]
    for name, _ in ways:
        f, v, e = res[name]
        L.append(f"| {name} | {wilson(f)} | {wilson([1] * v['same'] + [0] * v['other'])} | {v['other']} | "
                 f"{v['nothing marked']} | {e['on empty clips']} |")
    L += ["", "Found: the same object, at a moment they have in common. Brackets are 95 % intervals. Labels where you "
          "marked nothing may be right or wrong: listen to some.",
          f"The cut-off used is {TALKING:g}. If another row looks better, check it on other clips before switching, since "
          "it was picked on these."]
    for name in ("new", "new, plus leftover sounds"):
        by = defaultdict(list)
        for r in rows:
            if r["way"] == name and r["kind"] == "yours":
                by[r["cls"]].append(int(r["result"] == "found"))
        L += ["", f"Your labels found by '{name}': " + "; ".join(f"{k} {wilson(v)}" for k, v in sorted(by.items())) + "."]
    if missed:
        L += ["", "Your labels on things that are not people that it missed, and what the movement finder saw (fit: 1 = the sound follows the "
              "movement exactly; luck: how often a shifted sound fits as well, 0.05 or less is needed):", "",
              "| clip | yours | s | your sound | seen, s | fit | luck | best heard in | reason |", "|---" * 9 + "|"] + missed
    text = "\n".join(L) + "\n"
    os.makedirs(b.save, exist_ok=True)
    with open(os.path.join(b.save, "sources.md"), "w") as f:
        f.write(text)
    if rows:
        with open(os.path.join(b.save, "sources.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    print(text + f"\n[sources] saved in {b.save}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m soundloc.manual.sources", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("label", help="make the labels")
    p.add_argument("--work", nargs="+", required=True)
    p.add_argument("--asd", required=True, help="the Light-ASD checkout")
    p.add_argument("--yunet", required=True, help="YuNet face detector, .onnx")
    p.add_argument("--device", default="auto")
    p.add_argument("--hfov", type=float, help="override the FOV saved at prepare")
    p.add_argument("--only-labelled", action="store_true", help="only clips you labelled from scratch")
    q = sub.add_parser("compare", help="against your from-scratch labels")
    q.add_argument("--work", nargs="+", required=True)
    q.add_argument("--save", default="out/sources")
    b = ap.parse_args(argv)
    if b.cmd == "label":
        if not os.path.exists(b.yunet):
            sys.exit(f"[sources] {b.yunet} not found")
        label(b)
    else:
        compare(b)


if __name__ == "__main__":
    main()
