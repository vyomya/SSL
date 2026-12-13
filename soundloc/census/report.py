"""Read a census folder back: summary report, merging parallel task folders, and spot-check clips of chosen events."""
import csv
import html
import os
import shutil
from collections import Counter

import numpy as np

from .. import media
from ..persist import fnum, read_csv
from ..semantic import is_speech_event
from .ledger import EVENT_COLS, STAT_COLS, paths

CAT_ORDER = {"A": 0, "B": 1, "B2": 2, "C": 3, "R": 4}
SPOTCHECK_COLS = ["clip", "verdict", "notes", "chunk_id", "shard", "orient", "category", "rank", "start", "end",
                  "ild_range", "ild_trend", "av_corr", "yolo_class", "av_corr_yolo", "yaw_deg", "coherence", "wind_idx",
                  "tags"]


def hours(rows):
    return sum(fnum(r.get("duration_s")) or 0 for r in rows) / 3600


def report(work):
    stats_p, events_p, shards_p = paths(work)
    if not os.path.exists(stats_p):
        print("[report] no chunk_stats.csv yet")
        return
    S = list({r["chunk_id"]: r for r in read_csv(stats_p)}.values())  # latest row per chunk (retries)
    E = read_csv(events_p)
    nd = len(open(shards_p).read().split()) if os.path.exists(shards_p) else 0
    print(f"\n[report] {len(S)} chunks ({hours(S):.1f} h) from {len({r['shard'] for r in S})} shards, "
          f"{nd} shards complete")
    errs = [r for r in S if r["status"] != "ok"]
    if errs:
        print(f"  errors: {len(errs)}  e.g. {errs[0]['status'][:120]}")
    print("  audio verdicts:")
    for k, v in Counter(r.get("verdict") or "(error)" for r in S).most_common():
        rows = [r for r in S if (r.get("verdict") or "(error)") == k]
        print(f"    {v:6d}  {100 * v / len(S):5.1f}%  {hours(rows):7.1f} h  {k}")
    st = [r for r in S if r.get("verdict") == "stereo"]
    if st:
        print("  stereo by orientation: " + ", ".join(f"{k or '?'} {v}" for k, v in Counter(r["orient"] for r in st).items()))
        sk = Counter(r.get("skip_reason") for r in st if r.get("skip_reason"))
        if sk:
            print("  stereo chunks not mined: " + ", ".join(
                f"{k} {v} ({hours([r for r in st if r.get('skip_reason') == k]):.1f} h)" for k, v in sk.items()))
    mined = [r for r in S if r.get("mined") == "True"]
    if mined:
        tot = Counter()
        for r in mined:
            for k in ("A", "B", "B2", "C", "R"):
                tot[k] += int(r.get(f"n_{k}") or 0)
        print(f"  mined {len(mined)} chunks ({hours(mined):.1f} h): "
              + ", ".join(f"{k} {tot[k]}" for k in ("A", "B", "B2", "C", "R"))
              + f"  ->  {tot['A'] / max(hours(mined), 1e-9):.1f} A-events per stereo hour")
        print(f"  chunks with >=1 A event: {sum(int(r.get('n_A') or 0) > 0 for r in mined)}")
        el = [fnum(r.get("elapsed_s")) for r in mined if fnum(r.get("elapsed_s"))]
        if el:
            print(f"  mining time per chunk: median {np.median(el):.0f} s")
    allA = [e for e in E if e["category"].startswith("A")]
    A = sorted((e for e in allA if not is_speech_event(e)), key=lambda e: -(fnum(e["rank"]) or 0))
    if allA:
        print(f"  A events without speech/crowd: {len(A)} of {len(allA)} (in {len({e['chunk_id'] for e in A})} chunks)")
        cls = Counter(e.get("yolo_class") or "(not saved)" for e in A)
        if cls:
            print("  matched object class: " + ", ".join(f"{k} {v}" for k, v in cls.most_common()))
    if A:
        print("  top A events, no speech (chunk_id  shard  start-end  rank  object  track_corr  ild_range):")
        for e in A[:15]:
            print(f"    {e['chunk_id']}  {e['shard']}  {e['start']}-{e['end']}s  {e['rank']}  "
                  f"{e.get('yolo_class') or '?'}  {e.get('av_corr_yolo') or '?'}  {e['ild_range']}")


def merge(works, out):
    """Combine the work folders of parallel tasks (e.g. a SLURM array) into one folder for report / recut."""
    out = os.path.abspath(out)
    works = [w for w in works if os.path.abspath(w) != out]
    stats, events, shards, errs = {}, {}, set(), []
    for w in works:
        stats_p, events_p, shards_p = paths(w)
        for r in read_csv(stats_p):  # a chunk retried after an error: keep its successful row
            old = stats.get(r["chunk_id"])
            if old is None or old.get("status") != "ok" or r.get("status") == "ok":
                stats[r["chunk_id"]] = r
        for r in read_csv(events_p):
            events[(r["chunk_id"], r["id"])] = r
        if os.path.exists(shards_p):
            shards |= set(open(shards_p).read().split())
        if os.path.exists(os.path.join(w, "errors.log")):
            errs.append(open(os.path.join(w, "errors.log")).read())
    os.makedirs(out, exist_ok=True)
    stats_p, events_p, shards_p = paths(out)
    for p, cols, rows in ((stats_p, STAT_COLS, stats.values()), (events_p, EVENT_COLS, events.values())):
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    with open(shards_p, "w") as f:
        f.write("".join(s + "\n" for s in sorted(shards)))
    if errs:
        with open(os.path.join(out, "errors.log"), "w") as f:
            f.write("".join(errs))
    n_err = sum(r.get("status") != "ok" for r in stats.values())
    print(f"[merge] {len(works)} folders -> {out}: {len(stats)} chunks ({n_err} still errored), "
          f"{len(events)} events, {len(shards)} shards done")
    report(out)


# ----------------------------------------------------------------------------- spot-check clips
def add_recut_args(p):
    p.add_argument("--work", required=True)
    p.add_argument("--out", default="", help="default: <work>/spotcheck")
    p.add_argument("--cats", default="A,B,B2", help="event categories to cut")
    p.add_argument("--top", type=int, default=0, help="best N events by category then rank (0 = all)")
    p.add_argument("--pad", type=float, default=2.0, help="seconds of context before and after each event")
    p.add_argument("--speech", action="store_true", help="also cut speech/crowd events (left out by default)")
    p.add_argument("--clean", action="store_true",
                   help="no red event frame drawn on the clips (for the DOA labeller, soundloc.label)")


def select_events(a):
    """The events to cut, grouped as {shard: {chunk_id: [events]}}, best first."""
    events_p = paths(a.work)[1]
    if not os.path.exists(events_p):
        raise SystemExit(f"[recut] no {events_p}")
    cats = set(a.cats.split(","))
    ev = list({(e["chunk_id"], e["id"]): e for e in read_csv(events_p)
               if e["category"].split(":")[0] in cats}.values())
    if not a.speech:
        n0 = len(ev)
        ev = [e for e in ev if not is_speech_event(e)]
        print(f"[recut] left out {n0 - len(ev)} speech/crowd events (use --speech to include them)")
    ev.sort(key=lambda e: (CAT_ORDER.get(e["category"].split(":")[0], 9), -(fnum(e["rank"]) or 0)))
    if a.top:
        ev = ev[:a.top]
    if not ev:
        raise SystemExit(f"[recut] no events in categories {sorted(cats)}")
    need = {}
    for e in ev:
        need.setdefault(e["shard"], {}).setdefault(e["chunk_id"], []).append(e)
    return need


def recut(a, fetch, handles=lambda shard: True):
    """Cut a preview clip per selected event and write a spot-check page.

    fetch(a, shard, {chunk_id: [events]}, tmp) is the source's way of getting footage back: it yields
    (event, video file, shift) where the event's times + shift are its times in that file; the file may be deleted
    once the generator resumes. Shards the source can't fetch (`handles` is False) are reported and skipped."""
    need = select_events(a)
    other = [s for s in need if not handles(s)]
    if other:
        print(f"[recut] skipping {sum(len(v) for s in other for v in need[s].values())} events from shards this "
              f"source can't fetch (e.g. {other[0]})")
        need = {s: c for s, c in need.items() if handles(s)}
    out = a.out or os.path.join(a.work, "spotcheck")
    clips_dir, tmp = os.path.join(out, "clips"), os.path.join(out, "_tmp")
    os.makedirs(clips_dir, exist_ok=True)
    os.makedirs(tmp, exist_ok=True)
    n_ev = sum(len(v) for c in need.values() for v in c.values())
    print(f"[recut] {n_ev} events in {sum(len(c) for c in need.values())} chunks across {len(need)} shards -> {out}")
    rows = []
    for shard in sorted(need):
        for e, src, shift in fetch(a, shard, need[shard], tmp):
            if src is None:
                rows.append(dict(e, clip="", verdict="", notes=""))
                continue
            moved = dict(e, start=(fnum(e["start"]) or 0.0) + shift, end=(fnum(e["end"]) or 0.0) + shift)
            row = cut_clip(a.pad, moved, src, clips_dir, box=not a.clean)
            row.update(start=e["start"], end=e["end"])  # spotcheck.csv keeps chunk-relative times
            rows.append(row)
    shutil.rmtree(tmp, ignore_errors=True)
    _spotcheck_page(out, rows, a.pad)


def cut_clip(pad, e, src, clips_dir, box=True):
    """Padded clip of one event, with a red frame while the event lasts (box=True)."""
    s0, s1 = fnum(e["start"]) or 0.0, fnum(e["end"]) or 0.0
    s = max(0.0, s0 - pad)
    name = f"{e['category'].split(':')[0]}_{e['chunk_id']}_{e['id']}.mp4"
    vf = "scale=-2:'trunc(min(720,ih)/2)*2'"
    if box:
        vf += f",drawbox=x=0:y=0:w=iw:h=ih:color=red@0.9:t=8:enable='between(t,{s0 - s:.2f},{s1 - s:.2f})'"
    try:
        media.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{s:.3f}", "-i", src, "-t", f"{(s1 - s0) + 2 * pad:.3f}",
                   "-map", "0:v:0", "-map", "0:a:0", "-vf", vf, *media.h264_args(23), "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-b:a", "192k", os.path.join(clips_dir, name)])
    except media.CommandError as err:
        print(f"[recut] cut failed for {name}: {err}")
        name = ""
    return dict(e, clip=name, verdict="", notes="")


def _spotcheck_page(out, rows, pad):
    sc = os.path.join(out, "spotcheck.csv")
    with open(sc, "w", newline="") as fh:
        w = csv.DictWriter(fh, SPOTCHECK_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    cards = []
    for r in rows:
        tr = fnum(r.get("ild_trend")) or 0
        direction = "left → right" if tr > 0 else "right → left" if tr < 0 else "—"
        meta = (f"<b>{html.escape(r['category'])}</b> · rank {r['rank']} · {r['orient'] or '?'}<br>"
                f"event {r['start']}–{r['end']} s (red frame) · sound moves <b>{direction}</b> · ILD range "
                f"{r['ild_range']} dB · "
                + (f"matched <b>{html.escape(r['yolo_class'])}</b>, track corr {r.get('av_corr_yolo') or '—'}"
                   if r.get("yolo_class") else f"screen-motion corr {r['av_corr'] or '—'}")
                + f" · yaw {r['yaw_deg'] or '—'}°<br><code>{html.escape(r['chunk_id'])}</code> · {r['shard']}"
                + (f"<br>{html.escape(r['tags'])}" if r.get("tags") else ""))
        cards.append(f'<section><video src="clips/{r["clip"]}" controls preload="metadata"></video><p>{meta}</p>'
                     f'</section>' if r["clip"] else f"<section><p>cut failed: {meta}</p></section>")
    page = f"""<!doctype html><meta charset="utf-8"><title>SELD spot check</title>
<style>body{{font:14px system-ui;max-width:1400px;margin:2em auto;padding:0 1em}}
main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:1.2em}}
section{{border:1px solid #ddd;border-radius:8px;padding:.6em}}video{{width:100%;max-height:420px;background:#000}}
p{{margin:.4em 0 0;line-height:1.45}}</style>
<h1>SELD spot check — {len(rows)} events</h1>
<p>Use <b>headphones</b>. Each clip is padded by {pad:g} s; the red frame marks the detected event. ILD trend &gt; 0 means
the sound moves left → right. Record a verdict per clip in <code>spotcheck.csv</code>
(e.g. real / off-screen-real / handling / wind / speech / music / unsure).</p><main>{''.join(cards)}</main>"""
    open(os.path.join(out, "index.html"), "w").write(page)
    print(f"[recut] {sum(bool(r['clip']) for r in rows)}/{len(rows)} clips -> {out}/index.html, verdict sheet {sc}")