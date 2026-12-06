"""YouTube — any videos, playlists, channels or searches. Labelled with the CENSUS (soundloc.census).

Most web video is mono or dual-mono, so every video is screened on its audio alone first (cheap download, the same
stereo audit as everywhere else; result in yt_videos.csv). Only stereo videos are downloaded (<= --max-height), split
into --chunk-s chunks and run through the census like MultiVENT chunks. Each video is one census "shard", yt_<id>,
with chunks yt_<id>_0000, _0001 ...; recut downloads just the event windows again (or cuts from --keep-video files).

  pip install -U "yt-dlp[default]"            # recent YouTube support also wants a JS runtime (deno or node)
  python -m soundloc.sources.youtube run --work out/yt --url "https://www.youtube.com/watch?v=..."
  python -m soundloc.sources.youtube run --work out/yt --url "ytsearch50:binaural walk 4k" --screen-only
  python -m soundloc.sources.youtube run --work out/yt --urls-file candidates.txt --hfov 80 --jobs 2
  python -m soundloc.sources.youtube recut --work out/yt --top 20
"""
import argparse
import csv
import glob
import importlib.util
import os
import shutil
import tempfile
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .. import media
from ..census.chunk import add_chunk_args, log_error, preflight, run_chunk
from ..census.ledger import Ledger
from ..census.report import add_recut_args, recut, report
from ..persist import append_csv, fnum, open_csv_ledger, r3, read_csv
from ..stereo import audit_stream, stereo_ok

PREFIX = "yt_"  # census shard of one video: yt_<video id>
VIDEOS_COLS = ["video_id", "title", "duration_s", "url", "acodec", "channels", "sample_rate", "verdict",
               "side_to_mid_db", "lr_corr", "rms_db_L", "rms_db_R", "side_mid_p10", "side_mid_p50", "side_mid_p90",
               "screened_s", "status"]


def video_format(a):
    h = int(getattr(a, "max_height", 720))
    return f"bv*[height<={h}]+ba/b[height<={h}]/b"


def ytdlp(a, args):
    return media.ytdlp(args, a.cookies_from_browser, a.ytdlp_args)


def download_video(a, vid, out_stem, section=None):
    """<out_stem>.mkv: the whole video, or just `section` = (from_s, to_s) cut on exact frames."""
    extra = ["--download-sections", f"*{section[0]:.2f}-{section[1]:.2f}", "--force-keyframes-at-cuts"] if section else []
    ytdlp(a, ["--no-playlist", "-f", video_format(a), "--merge-output-format", "mkv", "--remux-video", "mkv",
              *extra, "-o", out_stem + ".%(ext)s", media.youtube_url(vid)])
    return out_stem + ".mkv"


def resolve(a):
    """--url / --urls-file entries (video URLs or IDs, playlists, channels, "ytsearchN:query") -> unique videos."""
    items = list(a.url or [])
    if a.urls_file:
        items += [l.strip() for l in open(a.urls_file) if l.strip() and not l.lstrip().startswith("#")]
    out, seen = [], set()
    for it in items:
        try:
            lines = ytdlp(a, ["--flat-playlist", "--print", "%(id)s\t%(duration)s\t%(title)s", it]).splitlines()
        except Exception as e:
            print(f"[yt] could not resolve {it}: {e}", flush=True)
            continue
        for ln in lines:
            vid, dur, title = (ln.split("\t", 2) + ["", ""])[:3]
            if vid and vid != "NA" and vid not in seen:
                seen.add(vid)
                out.append(dict(video_id=vid, duration_s=fnum(dur), title=title))
    return out


# ----------------------------------------------------------------------------- screen + mine
def screen(a, v, tmp):
    """Download the audio only and run the stereo audit on its first --screen-s seconds."""
    vid = v["video_id"]
    row = dict(video_id=vid, title=v.get("title", ""), duration_s=r3(v.get("duration_s")),
               url=media.youtube_url(vid), status="ok")
    stem = os.path.join(tmp, f"{vid}.audio")
    try:
        ytdlp(a, ["--no-playlist", "-f", "bestaudio/best", "-o", stem + ".%(ext)s", media.youtube_url(vid)])
        path = next(p for p in glob.glob(glob.escape(stem) + ".*") if not p.endswith((".part", ".ytdl")))
        stream = media.first_stream(media.probe(path), "audio")
        if stream is None:
            row["verdict"] = "no audio stream"
        else:
            audit, x, sr = audit_stream(path, stream, a.screen_s, a.silent_db, a.max_imbalance_db)
            row.update(audit, screened_s=r3(len(x) / sr) if x is not None else 0)
    except Exception as e:
        row["status"] = f"error (screen): {e}"[:300]
        log_error(a.work, vid, getattr(e, "full", traceback.format_exc()))
    finally:
        for p in glob.glob(glob.escape(stem) + ".*"):
            os.remove(p)
    return row


def mine(a, ledger, v, tmp):
    """Download the video, split it into --chunk-s chunks (stream copy, cuts on keyframes; the true start of each
    chunk is kept as chunk_start_sec) and run every chunk through the census."""
    vid, shard = v["video_id"], PREFIX + v["video_id"]
    vdir = tempfile.mkdtemp(prefix=vid + "_", dir=tmp)
    try:
        src, seg = download_video(a, vid, os.path.join(vdir, "video")), os.path.join(vdir, "segments.csv")
        media.run(["ffmpeg", "-v", "error", "-i", src, "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-f", "segment",
                   "-segment_time", a.chunk_s, "-reset_timestamps", "1", "-segment_list", seg,
                   "-segment_list_type", "csv", os.path.join(vdir, "chunk_%04d.mkv")])
        if a.keep_video:  # recut then cuts from this file instead of downloading again
            os.makedirs(os.path.join(a.work, "videos"), exist_ok=True)
            shutil.move(src, kept_video(a, vid))
        else:
            os.remove(src)
        jobs = []
        for k, row in enumerate(csv.reader(open(seg))):
            cid, path = f"{shard}_{k:04d}", os.path.join(vdir, os.path.basename(row[0]))
            if ledger.skip(cid):  # done in an earlier run
                os.remove(path)
                continue
            ledger.enqueue(cid, shard)
            jobs.append(dict(cid=cid, shard=shard, mp4=path, meta=dict(video_id=vid, chunk_start_sec=r3(row[1]))))
        print(f"[yt] {vid}: {len(jobs)} chunks to mine", flush=True)
        with ThreadPoolExecutor(max(1, a.jobs)) as ex:
            for stat in ex.map(lambda j: run_chunk(a, ledger, j, tmp), jobs):
                n = {k: stat.get(f"n_{k}", "-") for k in ("A", "B", "B2")}
                print(f"[yt] {stat['chunk_id']}  {stat.get('verdict') or stat.get('status')}"
                      + (f"  ({stat['skip_reason']})" if stat.get("skip_reason") else "")
                      + (f"  A {n['A']} B {n['B']} B2 {n['B2']}" if stat.get("mined") else "")
                      + f"  {stat['elapsed_s']:.0f} s", flush=True)
        ledger.close_shard(shard)
    finally:
        shutil.rmtree(vdir, ignore_errors=True)


def kept_video(a, vid):
    return os.path.join(a.work, "videos", f"{vid}.mkv")


def run(a):
    if importlib.util.find_spec("yt_dlp") is None:
        raise SystemExit('[yt] needs yt-dlp in this env: pip install -U "yt-dlp[default]"')
    if not (a.url or a.urls_file):
        raise SystemExit("[yt] give --url (repeatable) and/or --urls-file")
    preflight(a)
    os.makedirs(a.work, exist_ok=True)
    tmp = os.path.join(a.work, "_yt_tmp")
    shutil.rmtree(tmp, ignore_errors=True)  # leftovers from a crash are incomplete by definition
    os.makedirs(tmp)
    ledger = Ledger(a.work)
    videos_p = os.path.join(a.work, "yt_videos.csv")
    open_csv_ledger(videos_p, VIDEOS_COLS)
    screened = {r["video_id"]: r for r in read_csv(videos_p)}
    vids = resolve(a)
    print(f"[yt] {len(vids)} videos; {sum(PREFIX + v['video_id'] in ledger.shards_done for v in vids)} already done")
    try:
        for v in vids:
            vid, shard = v["video_id"], PREFIX + v["video_id"]
            if shard in ledger.shards_done:
                continue
            d = v.get("duration_s")
            if d is not None and not (a.min_s <= d <= a.max_h * 3600):
                print(f"[yt] {vid}: skipped, duration {d / 60:.1f} min outside --min-s/--max-h", flush=True)
                continue
            r = screened.get(vid)
            if r is None or r.get("status") != "ok":  # screen once; the verdict is reused on later runs
                r = screened[vid] = screen(a, v, tmp)
                append_csv(videos_p, VIDEOS_COLS, [r])
            print(f"[yt] {vid}  {(r.get('title') or '')[:60]!r}: {r.get('verdict') or r.get('status')}  "
                  f"(side/mid {r.get('side_to_mid_db')} dB, corr {r.get('lr_corr')})", flush=True)
            if r.get("status") != "ok" or a.screen_only:
                continue
            if not stereo_ok(r.get("verdict"), a.allow_narrow):
                ledger.close_shard(shard)  # nothing to mine: mark done so it is never downloaded
                continue
            try:
                mine(a, ledger, v, tmp)
            except Exception as e:
                print(f"[yt] {vid}: download/split failed ({e}); not marked done, retried next run", flush=True)
                log_error(a.work, vid, getattr(e, "full", traceback.format_exc()))
    except KeyboardInterrupt:
        print("\n[yt] stopped; finished chunks are in the ledger, the rest is redone next run", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    wanted = {v["video_id"] for v in vids}
    rows = [r for r in {r["video_id"]: r for r in read_csv(videos_p)}.values() if r["video_id"] in wanted]
    print(f"\n[yt] screen of {len(rows)} videos: "
          + ", ".join(f"{k} {n}" for k, n in Counter(r.get("verdict") or r.get("status") for r in rows).most_common()))
    for r in sorted((r for r in rows if stereo_ok(r.get("verdict"), a.allow_narrow)),
                    key=lambda r: -(fnum(r["side_to_mid_db"]) or -99)):
        print(f"    {r['video_id']}  side/mid {r['side_to_mid_db']} dB  corr {r['lr_corr']}  {r['title'][:70]}")
    report(a.work)


# ----------------------------------------------------------------------------- recut
def fetch_for_recut(a, shard, chunks, tmp):
    """Each event's window (+ pad) from the kept video, or downloaded again on its own."""
    vid = shard[len(PREFIX):]
    starts = {r["chunk_id"]: fnum(r.get("chunk_start_sec")) or 0.0
              for r in read_csv(os.path.join(a.work, "chunk_stats.csv"))}
    kept = kept_video(a, vid)
    for cid, events in sorted(chunks.items()):
        for e in events:
            s0 = starts.get(cid, 0.0) + (fnum(e["start"]) or 0.0)  # event time in the full video
            s1 = starts.get(cid, 0.0) + (fnum(e["end"]) or 0.0)
            if os.path.exists(kept):
                yield e, kept, starts.get(cid, 0.0)
            else:
                lo, hi = max(0.0, s0 - a.pad - 1), s1 + a.pad + 1
                stem = os.path.join(tmp, f"{cid}_{e['id']}")
                try:
                    src = download_video(a, vid, stem, section=(lo, hi))
                except Exception as err:
                    print(f"[recut] {cid} {e['id']}: download failed: {err}")
                    src = None
                yield e, src, starts.get(cid, 0.0) - lo
                for p in glob.glob(glob.escape(stem) + ".*"):
                    os.remove(p)
            print(f"[recut] {cid} {e['id']} ({s0:.1f}-{s1:.1f} s in {vid})", flush=True)


# ----------------------------------------------------------------------------- cli
def add_ytdlp_args(p):
    p.add_argument("--max-height", type=int, default=720, help="video height downloaded for mining / recut")
    p.add_argument("--cookies-from-browser", default="", help="passed to yt-dlp, e.g. chrome (bot checks)")
    p.add_argument("--ytdlp-args", default="", help='extra yt-dlp options, e.g. "--js-runtimes node"')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="screen videos for stereo, then mine the stereo ones")
    p.add_argument("--work", default="out/youtube-seld")
    p.add_argument("--url", action="append", default=[],
                   help='video URL/ID, playlist, channel or "ytsearch50:binaural walk 4k" (repeatable)')
    p.add_argument("--urls-file", default="", help="one --url entry per line (# comments ok)")
    p.add_argument("--screen-only", action="store_true",
                   help="audio-only stereo screen (yt_videos.csv); no video download, no mining")
    p.add_argument("--screen-s", type=float, default=600, help="seconds of audio audited per video in the screen")
    p.add_argument("--chunk-s", type=float, default=300, help="stereo videos are mined in chunks of this length")
    p.add_argument("--min-s", type=float, default=60, help="skip videos shorter than this (Shorts)")
    p.add_argument("--max-h", type=float, default=6, help="skip videos longer than this many hours")
    p.add_argument("--keep-video", action="store_true",
                   help="keep <work>/videos/<id>.mkv (recut cuts from it instead of downloading again)")
    p.add_argument("--jobs", type=int, default=2, help="chunks of one video mined in parallel")
    add_ytdlp_args(p)
    add_chunk_args(p)
    p = sub.add_parser("recut", help="cut preview clips of selected events")
    add_recut_args(p)
    add_ytdlp_args(p)
    a = ap.parse_args()
    if getattr(a, "miner_args", None) and a.miner_args[:1] == ["--"]:
        a.miner_args = a.miner_args[1:]
    run(a) if a.cmd == "run" else recut(a, fetch_for_recut, handles=lambda s: s.startswith(PREFIX))


if __name__ == "__main__":
    main()
