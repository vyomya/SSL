#!/usr/bin/env python3
"""
multivent_mine.py — signal-based SELD census of MultiVENT-Raw (arXiv:2609.28437), streamed shard
by shard under a hard disk budget. Nothing but stats is kept.

Why streaming: audio is muxed inside each chunk's mp4, so whole shards (~6.7 GB, 121-272 chunks) have to be
downloaded — but they never have to sit on disk. Each shard tar is read straight off the HTTP response;
chunk mp4s are written one at a time into a capped spool, audited / mined by worker threads, and deleted.
Download and processing overlap, and disk use stays at  spool cap + jobs x (miner temp, ~0.3 GB).

Per chunk
  1. ffprobe: geometry (rotation-aware orientation), fps, codecs, channels
  2. stereo audit on the decoded audio (gopro_mine.stereo_audit): mono / duplicated mono / effectively
     mono / narrow / stereo
  3. true stereo only -> gopro_mine.py ingest + analyze --no-report (hand-held phone settings)
  4. append one row to chunk_stats.csv, A/B/B2 events to events.csv, delete everything else

Outputs (in --work; all that survives)
  chunk_stats.csv   one row per chunk processed (also the resume ledger)
  events.csv        kept events: chunk_id, shard, start/end, category, rank, ILD/AV stats ...
  shards_done.txt   shards fully processed (skipped on restart)
  A clip can be re-cut later: its shard + chunk_id + start/end are in events.csv.

Usage
  huggingface-cli login            # gated repo; access approved on HF first
  python multivent_seld_filter.py run    --repo hltcoe/microvent --work out/microvent      # dev set first
  python multivent_seld_filter.py run    --work out/mvr --shards 0-99 --jobs 4 --spool-gb 10
  python multivent_seld_filter.py report --work out/mvr
  (--source local --root <mirror> reads tars from disk instead of HF; used for testing)

Disk budget with a 26 GB quota: --spool-gb 10, --jobs 4 (~1-2 GB miner temp), --min-free-gb 4 margin.
The downloader also pauses whenever free space on --work drops below --min-free-gb.
"""
import argparse
import csv
import importlib.util
import io
import json
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_EXTS = ("mp4", "mov", "mkv", "webm")
KEY_VIDEO = ("video_id", "source_video_id", "vid")
STAT_COLS = ["chunk_id", "video_id", "shard", "chunk_start_sec", "duration_s", "width", "height", "orient",
             "fps", "vcodec", "acodec", "channels", "sample_rate", "verdict", "side_to_mid_db", "lr_corr", "rms_db_L", "rms_db_R",
             "side_mid_p10", "side_mid_p50", "side_mid_p90", "mined", "n_events", "n_A", "n_B", "n_B2", "n_C",
             "n_R", "best_rank", "best_av_corr", "music_frac", "chunk_tags", "skip_reason", "status", "elapsed_s"]
EVENT_FIELDS = ["id", "category", "rank", "start", "end", "dur", "salience_db", "coherence", "wind_idx",
                "side_mid_db", "ild_med", "ild_range", "ild_trend", "crosses", "tdoa_med_us", "yaw_deg",
                "vis_valid", "vis_trend", "av_corr", "tags"]
EVENT_COLS = ["chunk_id", "shard", "orient"] + EVENT_FIELDS


# ----------------------------------------------------------------------------- helpers
def chunk_of(member_name):
    return os.path.basename(member_name).split(".", 1)[0]


def video_of(chunk_id):
    return re.sub(r"[_-]?\d{4}$", "", chunk_id)


def fnum(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def r3(v):
    f = fnum(v)
    return "" if f is None else round(f, 3)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        err = (r.stderr or r.stdout or "").strip()
        last = err.splitlines()[-1] if err else f"exit code {r.returncode}"  # the exception line, not the header
        e = RuntimeError(f"{os.path.basename(cmd[1]) if len(cmd) > 1 else cmd[0]} "
                         f"{cmd[2] if len(cmd) > 2 else ''}: {last}")
        e.full = f"$ {' '.join(cmd)}\n{err}"
        raise e
    return r.stdout


_ERR_LOCK = threading.Lock()


def log_error(work, cid, text):
    """Full tracebacks go to errors.log (small); the stats row only keeps the last line."""
    with _ERR_LOCK, open(os.path.join(work, "errors.log"), "a") as f:
        f.write(f"==== {time.strftime('%Y-%m-%d %H:%M:%S')} {cid}\n{text}\n")


# ----------------------------------------------------------------------------- chunk-level music gate (PANNs)
_PANNS, _PANNS_LOCK = {}, threading.Lock()


def panns_model(device="auto"):
    """One shared PANNs CNN14 for all worker threads (first call downloads ~330 MB to ~/panns_data)."""
    with _PANNS_LOCK:
        if "m" not in _PANNS:
            from panns_inference import AudioTagging, labels
            if device == "auto":
                try:
                    import torch
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except Exception:
                    device = "cpu"
            _PANNS.update(m=AudioTagging(checkpoint_path=None, device=device), labels=list(labels), device=device)
    return _PANNS["m"], _PANNS["labels"]


def chunk_tags(a, x, sr):
    """Tag 10 s windows of the chunk. Returns (fraction of windows with P(Music) >= music_thr, top-3 mean tags)."""
    from scipy.signal import resample_poly
    model, labels = panns_model(a.device)
    g = math.gcd(32000, sr)
    y = resample_poly(x.mean(1), 32000 // g, sr // g).astype(np.float32)
    W = 320000
    wins = np.stack([y[i * W:(i + 1) * W] for i in range(len(y) // W)]) if len(y) >= W else y[None, :]
    with _PANNS_LOCK:  # one model on one GPU: serialize calls from worker threads
        probs = np.concatenate([model.inference(wins[i:i + 8])[0] for i in range(0, len(wins), 8)])
    music = float((probs[:, labels.index("Music")] >= a.music_thr).mean())
    mean = probs.mean(0)
    top = np.argsort(mean)[::-1][:3]
    return music, "; ".join(f"{labels[i]} {mean[i]:.2f}" for i in top)


def load_miner(path):
    spec = importlib.util.spec_from_file_location("gopro_mine", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_ranges(s):
    if not s:
        return None
    out = set()
    for part in s.split(","):
        a, _, b = part.strip().partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def shard_num(name):
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else -1


# ----------------------------------------------------------------------------- shard sources
def list_shards(a):
    if a.source == "local":
        d = os.path.join(a.root, "videos")
        items = [(f[:-4], os.path.getsize(os.path.join(d, f))) for f in sorted(os.listdir(d))
                 if re.match(r"shard_\d+\.tar$", f)]
    else:
        from huggingface_hub import HfApi
        api = HfApi()
        files = [f for f in api.list_repo_tree(a.repo, repo_type="dataset", revision=a.revision, recursive=True)
                 if re.search(r"(^|/)videos?/shard_\d+\.tar$", f.path)]
        if not files:
            top = [f.path for f in api.list_repo_tree(a.repo, repo_type="dataset", revision=a.revision)]
            raise SystemExit(f"[run] no video(s)/shard_*.tar found in {a.repo}; top level is: {top}")
        a.shard_paths = {os.path.basename(f.path)[:-4]: f.path for f in files}
        print(f"[run] video shards found under {os.path.dirname(files[0].path)}/")
        items = sorted((os.path.basename(f.path)[:-4], getattr(f, "size", 0) or 0) for f in files)
        a.shard_sizes = dict(items)  # lets RangeStream tell a dropped connection from the real end of file
    want = parse_ranges(a.shards)
    return [(s, n) for s, n in items if want is None or shard_num(s) in want]


def open_stream(a, shard):
    """Returns (file-like, close_fn). HF: a single streamed GET of the shard tar, never written to disk."""
    if a.source == "local":
        f = open(os.path.join(a.root, "videos", f"{shard}.tar"), "rb")
        return f, f.close
    from huggingface_hub import get_token, hf_hub_url
    url = hf_hub_url(a.repo, getattr(a, "shard_paths", {}).get(shard, f"videos/{shard}.tar"),
                     repo_type="dataset", revision=a.revision)
    tok = get_token()
    rs = RangeStream(url, {"authorization": f"Bearer {tok}"} if tok else {},
                     size=getattr(a, "shard_sizes", {}).get(shard, 0), retries=a.reconnects)
    f = io.BufferedReader(rs, 1 << 20)
    return f, f.close


class RangeStream(io.RawIOBase):
    """Sequential HTTP reader that survives dropped connections: it reconnects with `Range: bytes=<pos>-`
    at the exact byte it stopped at, so nothing is downloaded twice. Drops are expected — while the spool
    is full the connection sits idle and the CDN closes it. Each reconnect goes back through /resolve,
    which also refreshes an expired signed CDN URL. Gives up after `retries` consecutive failures."""

    def __init__(self, url, headers, size=0, retries=10):
        super().__init__()
        self.url, self.headers, self.size, self.retries = url, headers, int(size or 0), retries
        self.pos, self.resp, self.reconnects = 0, None, 0
        self._connect()

    def _connect(self):
        import requests
        h = dict(self.headers)
        if self.pos:
            h["Range"] = f"bytes={self.pos}-"
        r = requests.get(self.url, headers=h, stream=True, timeout=(30, 120), allow_redirects=True)
        if r.status_code in (401, 403, 404):  # permanent: retrying cannot fix access or a wrong path
            msg = r.text.strip().replace("\n", " ")[:300]
            r.close()
            raise PermissionError(f"HTTP {r.status_code} for {self.url}: {msg or '(no message)'}")
        r.raise_for_status()
        if self.pos and r.status_code != 206:
            r.close()
            raise RuntimeError(f"server ignored the Range header (HTTP {r.status_code}); cannot resume")
        if not self.size and not self.pos:
            self.size = int(fnum(r.headers.get("content-length")) or 0)
        self.resp = r

    def readable(self):
        return True

    def readinto(self, b):
        if self.size and self.pos >= self.size:
            return 0
        for attempt in range(self.retries + 1):
            try:
                if self.resp is None:
                    self._connect()
                n = self.resp.raw.readinto(b)
                if n == 0 and self.size and self.pos < self.size:
                    raise ConnectionError(f"stream ended early at byte {self.pos} of {self.size}")
                self.pos += n
                return n
            except PermissionError:
                raise
            except Exception as e:
                if attempt == self.retries:
                    raise
                self.reconnects += 1
                wait = min(60, 2 * 2 ** attempt)
                print(f"[dl] connection dropped at {self.pos / 1e9:.2f} GB ({type(e).__name__}); "
                      f"resuming from that byte in {wait}s", flush=True)
                try:
                    self.resp.close()
                except Exception:
                    pass
                self.resp = None
                time.sleep(wait)

    def close(self):
        if self.resp is not None:
            self.resp.close()
        super().close()


# ----------------------------------------------------------------------------- bounded spool + ledger
class Spool:
    """Byte budget for chunk mp4s on disk; the downloader blocks when full (backpressure)."""

    def __init__(self, path, cap_bytes, min_free_bytes):
        self.path, self.cap, self.min_free = path, cap_bytes, min_free_bytes
        self.used, self.peak, self.cv = 0, 0, threading.Condition()

    def _free(self):
        return shutil.disk_usage(self.path).free

    def reserve(self, n, stop):
        with self.cv:
            while self.used > 0 and not stop.is_set() and (
                    self.used + n > self.cap or self._free() - n < self.min_free):
                self.cv.wait(1.0)
            self.used += n
            self.peak = max(self.peak, self.used)

    def release(self, n):
        with self.cv:
            self.used -= n
            self.cv.notify_all()


class Ledger:
    def __init__(self, work):
        self.lock = threading.Lock()
        self.stats_p = os.path.join(work, "chunk_stats.csv")
        self.events_p = os.path.join(work, "events.csv")
        self.shards_p = os.path.join(work, "shards_done.txt")
        # only successful chunks count as done; errored ones are retried on the next run
        self.done = ({r["chunk_id"] for r in csv.DictReader(open(self.stats_p)) if r.get("status") == "ok"}
                     if os.path.exists(self.stats_p) else set())
        self.shards_done = set(open(self.shards_p).read().split()) if os.path.exists(self.shards_p) else set()
        self.queued, self.pending = set(), {}  # shard -> [outstanding, closed]
        self.n_chunks, self.shard_errors = Counter(), Counter()

    @staticmethod
    def _append(path, cols, rows):
        if not rows:
            return
        new = not os.path.exists(path)
        if not new:  # append under the file's own header so an older file never gets misaligned columns
            with open(path, newline="") as f:
                cols = next(csv.reader(f), cols) or cols
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerows(rows)

    def skip(self, cid):
        with self.lock:
            return cid in self.done or cid in self.queued

    def enqueue(self, cid, shard):
        with self.lock:
            self.queued.add(cid)
            self.pending.setdefault(shard, [0, False])[0] += 1

    def record(self, stat, events):
        with self.lock:
            self._append(self.events_p, EVENT_COLS, events)  # events first: a stats row implies its events exist
            self._append(self.stats_p, STAT_COLS, [stat])
            self.done.add(stat["chunk_id"])
            self.queued.discard(stat["chunk_id"])
            self.n_chunks[stat["shard"]] += 1
            if stat.get("status") != "ok":
                self.shard_errors[stat["shard"]] += 1
            p = self.pending[stat["shard"]]
            p[0] -= 1
            self._maybe_close(stat["shard"])

    def close_shard(self, shard):
        with self.lock:
            self.pending.setdefault(shard, [0, False])[1] = True
            self._maybe_close(shard)

    def _maybe_close(self, shard):
        p = self.pending.get(shard)
        if p and p[1] and p[0] == 0:
            del self.pending[shard]
            if self.shard_errors[shard]:
                print(f"[done] {shard}: {self.n_chunks[shard]} chunks this run, {self.shard_errors[shard]} errors "
                      f"-> NOT marked done; the next run retries only the errored chunks", flush=True)
                return
            with open(self.shards_p, "a") as f:
                f.write(shard + "\n")
            self.shards_done.add(shard)
            print(f"[done] {shard}: {self.n_chunks[shard]} chunks this run", flush=True)


# ----------------------------------------------------------------------------- downloader
def stream_shard(a, shard, ledger, spool, q, stop, spool_dir):
    f, close = open_stream(a, shard)
    cur, group = None, {}
    t0, nbytes = time.time(), 0

    def flush():
        if cur and group.get("mp4"):
            ledger.enqueue(cur, shard)
            q.put(dict(cid=cur, shard=shard, mp4=group["mp4"], size=group["size"], meta=group.get("meta", {})))

    try:
        tf = tarfile.open(fileobj=f, mode="r|")
        for m in tf:
            if stop.is_set():
                raise RuntimeError("stopped")
            if not m.isfile():
                continue
            nbytes += m.size
            cid = chunk_of(m.name)
            if cid != cur:
                flush()
                cur, group = cid, {}
            if ledger.skip(cid):
                continue  # already processed in an earlier run: bytes stream past, nothing is written
            ext = m.name.rsplit(".", 1)[-1].lower()
            if ext == "json":
                try:
                    group["meta"] = json.loads(tf.extractfile(m).read() or b"{}")
                except Exception:
                    group["meta"] = {}
            elif ext in VIDEO_EXTS and "mp4" not in group:
                spool.reserve(m.size, stop)
                path = os.path.join(spool_dir, f"{cid}.{ext}")
                try:
                    with open(path + ".part", "wb") as fo:
                        shutil.copyfileobj(tf.extractfile(m), fo, 1 << 20)
                    os.replace(path + ".part", path)
                except BaseException:
                    spool.release(m.size)
                    for p in (path, path + ".part"):
                        if os.path.exists(p):
                            os.remove(p)
                    raise
                group.update(mp4=path, size=m.size)
        flush()
        cur, group = None, {}
        dt = time.time() - t0
        print(f"[dl] {shard}: {nbytes / 1e9:.2f} GB in {dt:.0f} s ({nbytes / 1e6 / max(dt, 1e-3):.0f} MB/s)", flush=True)
    finally:
        flush()  # a fully written mp4 whose group was cut short by an error still gets processed
        close()


def downloader(a, shards, ledger, spool, q, stop, spool_dir):
    try:
        for shard, size in shards:
            if stop.is_set():
                break
            if shard in ledger.shards_done:
                continue
            for attempt in range(a.retries + 1):
                try:
                    stream_shard(a, shard, ledger, spool, q, stop, spool_dir)
                    ledger.close_shard(shard)
                    break
                except PermissionError as e:
                    print(f"[dl] {e}\n[dl] stopping: check gated-repo access at "
                          f"https://huggingface.co/datasets/{a.repo} and that your token can read gated repos",
                          flush=True)
                    stop.set()
                    return
                except Exception as e:
                    if stop.is_set():
                        return
                    wait = min(120, 10 * 2 ** attempt)
                    print(f"[dl] {shard} attempt {attempt + 1} failed ({e}); retry in {wait}s "
                          f"(already-queued chunks are skipped)", flush=True)
                    time.sleep(wait)
            else:
                print(f"[dl] giving up on {shard} for this run (not marked done)", flush=True)
    finally:
        for _ in range(a.jobs):
            q.put(None)


# ----------------------------------------------------------------------------- workers
def probe(path):
    out = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path])
    return json.loads(out or "{}")


def decode_audio(path, ch, sr, max_s):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-t", str(max_s), "-i", path, "-map", "0:a:0", "-ac", str(ch),
                          "-ar", str(sr), "-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, ch)


def process(a, mm, job, tmp_root):
    cid, mp4, meta = job["cid"], job["mp4"], job["meta"] or {}
    stat = dict(chunk_id=cid, shard=job["shard"], status="ok", mined=False,
                video_id=next((meta[k] for k in KEY_VIDEO if meta.get(k)), None) or video_of(cid),
                chunk_start_sec=meta.get("chunk_start_sec", ""))
    pr = probe(mp4)
    st = pr.get("streams", [])
    v = next((s for s in st if s.get("codec_type") == "video"), None)
    au = next((s for s in st if s.get("codec_type") == "audio"), None)
    stat["duration_s"] = r3(pr.get("format", {}).get("duration"))
    orient = ""
    if v:
        w, h = int(v.get("width", 0)), int(v.get("height", 0))
        rot = v.get("tags", {}).get("rotate") or next(
            (sd.get("rotation") for sd in v.get("side_data_list", []) if "rotation" in sd), 0)
        if abs(int(float(rot or 0))) % 180 == 90:
            w, h = h, w
        orient = "landscape" if w > h * 1.05 else "portrait" if h > w * 1.05 else "square"
        num, _, den = (v.get("avg_frame_rate") or "0/1").partition("/")
        stat.update(width=w, height=h, orient=orient, vcodec=v.get("codec_name", ""),
                    fps=r3(float(num) / float(den or 1)) if fnum(den) else "")
    if not au:
        stat["verdict"] = "no audio stream"
        return stat, []
    ch, sr = int(au.get("channels", 0) or 0), int(au.get("sample_rate", 0) or 48000)
    stat.update(acodec=au.get("codec_name", ""), channels=ch, sample_rate=sr)
    x = decode_audio(mp4, 2 if ch >= 2 else 1, sr, a.max_audit_s)
    if len(x) < sr:
        stat["verdict"] = "audio too short"
        return stat, []
    with np.errstate(invalid="ignore", divide="ignore"):  # a dead/silent channel makes corrcoef divide by 0
        res = mm.stereo_audit(x, sr)
    per_s = res.pop("_per_s_side_mid", None)
    rl, rr = fnum(res.get("rms_db_L")), fnum(res.get("rms_db_R"))
    if rl is not None and rr is not None:
        stat.update(rms_db_L=r3(rl), rms_db_R=r3(rr))
        if max(rl, rr) < a.silent_db:
            res["verdict"] = "silent"
        elif res["verdict"].startswith("stereo") and abs(rl - rr) > a.max_imbalance_db:
            res["verdict"] = "unbalanced (one channel near-dead)"  # stereo_audit would otherwise call this stereo
    stat.update(verdict=res["verdict"], side_to_mid_db=r3(res.get("side_to_mid_db")), lr_corr=r3(res.get("lr_corr")))
    if per_s is not None and len(per_s):
        stat.update(zip(("side_mid_p10", "side_mid_p50", "side_mid_p90"), (r3(p) for p in np.percentile(per_s, [10, 50, 90]))))
    ok = res["verdict"] == "stereo" or (a.allow_narrow and res["verdict"].startswith("stereo"))
    if not ok or (a.landscape_only and orient == "portrait") or a.audit_only:
        return stat, []
    sem = []
    if a.semantic:
        mf, tags = chunk_tags(a, x, sr)
        stat.update(music_frac=r3(mf), chunk_tags=tags)
        if mf >= a.max_music_frac:
            stat["skip_reason"] = "music"  # music for most of the chunk: not mined at all
            return stat, []
        sem = ["--tagger", "panns", "--yolo", a.yolo, "--require-match", "--music-thr", str(a.music_thr)]

    wd = tempfile.mkdtemp(prefix=cid + "_", dir=tmp_root)
    try:
        run([sys.executable, a.miner, "ingest", mp4, "-o", wd])
        run([sys.executable, a.miner, "analyze", wd, "--hfov", str(a.hfov), "--ignore-bottom", str(a.ignore_bottom),
             "--no-report", *sem, *a.miner_args])
        cands = list(csv.DictReader(open(os.path.join(wd, "candidates.csv"))))
    except Exception as e:  # keep the audit stats; only the mining step failed
        stat["status"] = f"error (mining): {e}"[:300]
        log_error(a.work, cid, getattr(e, "full", repr(e)))
        return stat, []
    finally:
        shutil.rmtree(wd, ignore_errors=True)
    codes = Counter(c["category"].split(":")[0] for c in cands)
    avs = [fnum(c.get("av_corr")) for c in cands if c["category"].startswith("A")]
    stat.update(mined=True, n_events=len(cands), **{f"n_{k}": codes.get(k, 0) for k in ("A", "B", "B2", "C", "R")},
                best_rank=max((fnum(c["rank"]) or -1e9 for c in cands), default=""),
                best_av_corr=r3(max((x for x in avs if x is not None), default=None)))
    keep = set(a.keep_cats.split(","))
    events = [dict(chunk_id=cid, shard=job["shard"], orient=orient, **{k: c.get(k, "") for k in EVENT_FIELDS})
              for c in cands if c["category"].split(":")[0] in keep]
    return stat, events


def worker(a, mm, ledger, spool, q, tmp_root, counter):
    while True:
        job = q.get()
        if job is None:
            return
        t0 = time.time()
        try:
            stat, events = process(a, mm, job, tmp_root)
        except Exception as e:
            stat, events = dict(chunk_id=job["cid"], shard=job["shard"], status=f"error: {e}"[:300]), []
            log_error(a.work, job["cid"], getattr(e, "full", traceback.format_exc()))
        finally:
            if os.path.exists(job["mp4"]):
                os.remove(job["mp4"])
            spool.release(job["size"])
        stat["elapsed_s"] = round(time.time() - t0, 1)
        ledger.record(stat, events)
        with counter["lock"]:
            counter["n"] += 1
            counter[stat.get("verdict", "error")] += 1
            counter["errors"] += stat.get("status") != "ok"
            if counter["n"] % a.log_every == 0:
                el = time.time() - counter["t0"]
                print(f"[work] {counter['n']} chunks in {el / 60:.1f} min ({counter['n'] / el * 3600:.0f}/h), "
                      f"stereo {counter['stereo']}, errors {counter['errors']}, spool {spool.used / 1e9:.1f} GB "
                      f"(peak {spool.peak / 1e9:.1f}), free {shutil.disk_usage(spool.path).free / 1e9:.1f} GB",
                      flush=True)


# ----------------------------------------------------------------------------- commands
def cmd_run(a):
    missing = [t for t in ("ffmpeg", "ffprobe") if not shutil.which(t)]
    if missing:
        raise SystemExit(f"[run] not on PATH: {', '.join(missing)} — e.g. `conda install -c conda-forge ffmpeg` "
                         f"or `module load ffmpeg`, then rerun")
    if a.semantic and not a.audit_only:  # fail now, and download both models once before workers start
        try:
            panns_model(a.device)
            from ultralytics import YOLO
            YOLO(a.yolo)
        except ImportError as e:
            raise SystemExit(f"[run] --semantic needs PANNs and YOLO ({e}): pip install panns_inference ultralytics "
                             f"torch   (or run with --no-semantic)")
        print(f"[run] semantic checks on: PANNs on {_PANNS['device']}, YOLO weights {a.yolo}")
    os.makedirs(a.work, exist_ok=True)
    spool_dir, tmp_root = os.path.join(a.work, "_spool"), os.path.join(a.work, "_tmp")
    for d in (spool_dir, tmp_root):  # leftovers from a crash are incomplete by definition
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    mm = load_miner(a.miner)
    ledger = Ledger(a.work)
    shards = list_shards(a)
    todo = [(s, n) for s, n in shards if s not in ledger.shards_done]
    big = max((n for _, n in todo), default=0)
    print(f"[run] {len(shards)} shards selected, {len(todo)} to do "
          f"(~{sum(n for _, n in todo) / 1e9:.0f} GB to stream, largest {big / 1e9:.1f} GB); "
          f"{len(ledger.done)} chunks already in ledger")
    print(f"[run] spool cap {a.spool_gb} GB, min free {a.min_free_gb} GB, {a.jobs} workers, "
          f"free now {shutil.disk_usage(a.work).free / 1e9:.1f} GB")
    spool = Spool(spool_dir, a.spool_gb * 1e9, a.min_free_gb * 1e9)
    q, stop = queue.Queue(), threading.Event()
    counter = Counter(n=0)
    counter["lock"], counter["t0"] = threading.Lock(), time.time()
    dl = threading.Thread(target=downloader, args=(a, todo, ledger, spool, q, stop, spool_dir), daemon=True)
    ws = [threading.Thread(target=worker, args=(a, mm, ledger, spool, q, tmp_root, counter), daemon=True)
          for _ in range(a.jobs)]
    def _term(*_):  # SLURM sends SIGTERM at the time limit: shut down like Ctrl-C
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    dl.start()
    for w in ws:
        w.start()
    try:
        while any(w.is_alive() for w in ws):
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[run] stopping: finishing chunks in progress (Ctrl-C again to abort)", flush=True)
        stop.set()
        while not q.empty():  # drop queued-but-unstarted chunks; they are not in the ledger
            job = q.get_nowait()
            if job:
                if os.path.exists(job["mp4"]):
                    os.remove(job["mp4"])
                spool.release(job["size"])
        for _ in range(a.jobs):
            q.put(None)
        for w in ws:
            w.join()
    shutil.rmtree(spool_dir, ignore_errors=True)
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"[run] processed {counter['n']} chunks this run; spool peak {spool.peak / 1e9:.2f} GB")
    cmd_report(a)


def cmd_report(a):
    sp = os.path.join(a.work, "chunk_stats.csv")
    if not os.path.exists(sp):
        print("[report] no chunk_stats.csv yet")
        return
    S = list({r["chunk_id"]: r for r in csv.DictReader(open(sp))}.values())  # latest row per chunk (retries)
    E = list(csv.DictReader(open(os.path.join(a.work, "events.csv")))) if os.path.exists(
        os.path.join(a.work, "events.csv")) else []
    hrs = lambda rows: sum(fnum(r.get("duration_s")) or 0 for r in rows) / 3600
    nd = len(open(os.path.join(a.work, "shards_done.txt")).read().split()) if os.path.exists(
        os.path.join(a.work, "shards_done.txt")) else 0
    print(f"\n[report] {len(S)} chunks ({hrs(S):.1f} h) from {len({r['shard'] for r in S})} shards, {nd} shards complete")
    errs = [r for r in S if r["status"] != "ok"]
    if errs:
        print(f"  errors: {len(errs)}  e.g. {errs[0]['status'][:120]}")
    print("  audio verdicts:")
    for k, v in Counter(r.get("verdict") or "(error)" for r in S).most_common():
        rows = [r for r in S if (r.get("verdict") or "(error)") == k]
        print(f"    {v:6d}  {100 * v / len(S):5.1f}%  {hrs(rows):7.1f} h  {k}")
    st = [r for r in S if r.get("verdict") == "stereo"]
    if st:
        print("  stereo by orientation: " + ", ".join(f"{k or '?'} {v}" for k, v in Counter(r["orient"] for r in st).items()))
        sk = Counter(r.get("skip_reason") for r in st if r.get("skip_reason"))
        if sk:
            print("  stereo chunks not mined: " + ", ".join(f"{k} {v} ({hrs([r for r in st if r.get('skip_reason') == k]):.1f} h)"
                                                       for k, v in sk.items()))
    mined = [r for r in S if r.get("mined") == "True"]
    if mined:
        tot = Counter()
        for r in mined:
            for k in ("A", "B", "B2", "C", "R"):
                tot[k] += int(r.get(f"n_{k}") or 0)
        print(f"  mined {len(mined)} chunks ({hrs(mined):.1f} h): " + ", ".join(f"{k} {tot[k]}" for k in ("A", "B", "B2", "C", "R"))
              + f"  ->  {tot['A'] / max(hrs(mined), 1e-9):.1f} A-events per stereo hour")
        print(f"  chunks with >=1 A event: {sum(int(r.get('n_A') or 0) > 0 for r in mined)}")
        el = [fnum(r.get("elapsed_s")) for r in mined if fnum(r.get("elapsed_s"))]
        if el:
            print(f"  mining time per chunk: median {np.median(el):.0f} s")
    A = sorted((e for e in E if e["category"].startswith("A")), key=lambda e: -(fnum(e["rank"]) or 0))
    if A:
        print("  top A events (chunk_id  shard  start-end  rank  av_corr  ild_range):")
        for e in A[:15]:
            print(f"    {e['chunk_id']}  {e['shard']}  {e['start']}-{e['end']}s  {e['rank']}  {e['av_corr']}  {e['ild_range']}")


CAT_ORDER = {"A": 0, "B": 1, "B2": 2, "C": 3, "R": 4}


def cmd_recut(a):
    """Re-stream only the shards holding selected events and cut preview clips for a spot check."""
    import html as _html
    ep = os.path.join(a.work, "events.csv")
    if not os.path.exists(ep):
        raise SystemExit(f"[recut] no {ep}")
    cats = set(a.cats.split(","))
    ev = {(e["chunk_id"], e["id"]): e for e in csv.DictReader(open(ep))
          if e["category"].split(":")[0] in cats}.values()
    ev = sorted(ev, key=lambda e: (CAT_ORDER.get(e["category"].split(":")[0], 9), -(fnum(e["rank"]) or 0)))
    if a.top:
        ev = ev[:a.top]
    if not ev:
        raise SystemExit(f"[recut] no events in categories {sorted(cats)}")
    need = {}  # shard -> chunk -> [events]
    for e in ev:
        need.setdefault(e["shard"], {}).setdefault(e["chunk_id"], []).append(e)
    out = a.out or os.path.join(a.work, "spotcheck")
    clips_dir, tmp = os.path.join(out, "clips"), os.path.join(out, "_tmp")
    os.makedirs(clips_dir, exist_ok=True)
    os.makedirs(tmp, exist_ok=True)
    a.shards = ",".join(str(shard_num(s)) for s in need)
    list_shards(a)  # fills a.shard_paths / a.shard_sizes for HF streaming
    print(f"[recut] {len(ev)} events in {sum(len(c) for c in need.values())} chunks across {len(need)} shards -> {out}")
    rows = []
    for shard in sorted(need):
        todo = dict(need[shard])
        f, close = open_stream(a, shard)
        try:
            with tarfile.open(fileobj=f, mode="r|") as tf:
                for m in tf:
                    cid = chunk_of(m.name)
                    ext = m.name.rsplit(".", 1)[-1].lower()
                    if not (m.isfile() and cid in todo and ext in VIDEO_EXTS):
                        continue
                    src = os.path.join(tmp, f"{cid}.{ext}")
                    with open(src, "wb") as fo:
                        shutil.copyfileobj(tf.extractfile(m), fo, 1 << 20)
                    for e in todo.pop(cid):
                        rows.append(_cut(a, e, src, clips_dir))
                    os.remove(src)
                    if not todo:
                        break  # everything this shard owed is cut: stop downloading it
        finally:
            close()
        if todo:
            print(f"[recut] {shard}: chunks not found in tar: {sorted(todo)}")
    shutil.rmtree(tmp, ignore_errors=True)

    cols = ["clip", "verdict", "notes", "chunk_id", "shard", "orient", "category", "rank", "start", "end",
            "ild_range", "ild_trend", "av_corr", "yaw_deg", "coherence", "wind_idx", "tags"]
    sc = os.path.join(out, "spotcheck.csv")
    with open(sc, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    cards = []
    for r in rows:
        tr = fnum(r.get("ild_trend")) or 0
        direction = "left → right" if tr > 0 else "right → left" if tr < 0 else "—"
        meta = (f"<b>{_html.escape(r['category'])}</b> · rank {r['rank']} · {r['orient'] or '?'}<br>"
                f"event {r['start']}–{r['end']} s (red frame) · sound moves <b>{direction}</b> · ILD range "
                f"{r['ild_range']} dB · AV corr {r['av_corr'] or '—'} · yaw {r['yaw_deg'] or '—'}°<br>"
                f"<code>{_html.escape(r['chunk_id'])}</code> · {r['shard']}"
                + (f"<br>{_html.escape(r['tags'])}" if r.get("tags") else ""))
        cards.append(f'<section><video src="clips/{r["clip"]}" controls preload="metadata"></video>'
                     f'<p>{meta}</p></section>' if r["clip"] else f"<section><p>cut failed: {meta}</p></section>")
    page = f"""<!doctype html><meta charset="utf-8"><title>SELD spot check</title>
<style>body{{font:14px system-ui;max-width:1400px;margin:2em auto;padding:0 1em}}
main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:1.2em}}
section{{border:1px solid #ddd;border-radius:8px;padding:.6em}}video{{width:100%;max-height:420px;background:#000}}
p{{margin:.4em 0 0;line-height:1.45}}</style>
<h1>SELD spot check — {len(rows)} events</h1>
<p>Use <b>headphones</b>. Each clip is padded by {a.pad:g} s; the red frame marks the detected event. ILD trend &gt; 0 means
the sound moves left → right. Record a verdict per clip in <code>spotcheck.csv</code>
(e.g. real / off-screen-real / handling / wind / speech / music / unsure).</p><main>{''.join(cards)}</main>"""
    open(os.path.join(out, "index.html"), "w").write(page)
    ok = sum(bool(r["clip"]) for r in rows)
    print(f"[recut] {ok}/{len(rows)} clips -> {out}/index.html, verdict sheet {sc}")


def _cut(a, e, src, clips_dir):
    s0, s1 = fnum(e["start"]) or 0.0, fnum(e["end"]) or 0.0
    s = max(0.0, s0 - a.pad)
    dur = (s1 - s0) + 2 * a.pad
    code = e["category"].split(":")[0]
    name = f"{code}_{e['chunk_id']}_{e['id']}.mp4"
    on0, on1 = s0 - s, s1 - s  # event window inside the clip
    vf = (f"scale=-2:'trunc(min(720,ih)/2)*2',"
          f"drawbox=x=0:y=0:w=iw:h=ih:color=red@0.9:t=8:enable='between(t,{on0:.2f},{on1:.2f})'")
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{s:.3f}", "-i", src, "-t", f"{dur:.3f}", "-map", "0:v:0",
           "-map", "0:a:0", "-vf", vf, "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", os.path.join(clips_dir, name)]
    try:
        run(cmd)
    except Exception as err:
        print(f"[recut] cut failed for {name}: {err}")
        name = ""
    return dict(e, clip=name, verdict="", notes="")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--work", default="out/multivent-seld")
    p.add_argument("--repo", default="hltcoe/multivent-raw", help="or hltcoe/microvent (dev set)")
    p.add_argument("--revision", default="main")
    p.add_argument("--source", choices=["hf", "local"], default="hf")
    p.add_argument("--root", default="", help="local mirror (with --source local)")
    p.add_argument("--shards", default="", help="e.g. 0-99,150 (default: all)")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--spool-gb", type=float, default=10, help="max chunk mp4 bytes on disk at once")
    p.add_argument("--min-free-gb", type=float, default=4, help="pause downloading below this free space")
    p.add_argument("--retries", type=int, default=4, help="full restarts of a shard after a non-network failure")
    p.add_argument("--reconnects", type=int, default=10,
                   help="consecutive mid-stream reconnects (Range resume) before a shard attempt fails")
    p.add_argument("--max-audit-s", type=float, default=300, help="seconds of audio used for the stereo audit")
    p.add_argument("--silent-db", type=float, default=-70, help="both channels below this RMS dBFS -> 'silent'")
    p.add_argument("--max-imbalance-db", type=float, default=20,
                   help="L/R RMS gap above this -> 'unbalanced (one channel near-dead)', not mined")
    p.add_argument("--allow-narrow", action="store_true", help="also mine 'stereo but very narrow'")
    p.add_argument("--landscape-only", action="store_true")
    p.add_argument("--audit-only", action="store_true", help="stereo census only, skip the miner (fast first pass)")
    p.add_argument("--keep-cats", default="A,B,B2", help="event categories written to events.csv")
    p.add_argument("--semantic", action=argparse.BooleanOptionalAction, default=True,
                   help="music gate per chunk + A only when a YOLO-tracked object that can make the tagged sound "
                        "moves with it (speech needs a visible person). --no-semantic = old behaviour")
    p.add_argument("--yolo", default="yolo11n.pt", help="ultralytics weights (downloaded on first use)")
    p.add_argument("--device", default="auto", help="PANNs device for the music gate: auto / cuda / cpu")
    p.add_argument("--music-thr", type=float, default=0.5, help="P(Music) at/above this counts as music")
    p.add_argument("--max-music-frac", type=float, default=0.5,
                   help="skip the chunk if this fraction of its 10 s windows is music")
    p.add_argument("--miner", default=os.path.join(HERE, "gopro_mine.py"))
    p.add_argument("--hfov", type=float, default=70, help="phone main camera, landscape 16:9 ~65-75 deg")
    p.add_argument("--ignore-bottom", type=float, default=0.0)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("miner_args", nargs=argparse.REMAINDER, help="after --, extra args for gopro_mine.py analyze")
    p = sub.add_parser("report")
    p.add_argument("--work", default="out/multivent-seld")
    p = sub.add_parser("recut", help="cut preview clips of selected events for a spot check")
    p.add_argument("--work", default="out/multivent-seld")
    p.add_argument("--out", default="", help="default: <work>/spotcheck")
    p.add_argument("--cats", default="A,B,B2", help="event categories to cut")
    p.add_argument("--top", type=int, default=0, help="best N events by category then rank (0 = all)")
    p.add_argument("--pad", type=float, default=2.0, help="seconds of context before and after each event")
    p.add_argument("--repo", default="hltcoe/multivent-raw")
    p.add_argument("--revision", default="main")
    p.add_argument("--source", choices=["hf", "local"], default="hf")
    p.add_argument("--root", default="")
    p.add_argument("--reconnects", type=int, default=10)
    a = ap.parse_args()
    if getattr(a, "miner_args", None) and a.miner_args[:1] == ["--"]:
        a.miner_args = a.miner_args[1:]
    {"run": cmd_run, "report": cmd_report, "recut": cmd_recut}[a.cmd](a)


if __name__ == "__main__":
    main()