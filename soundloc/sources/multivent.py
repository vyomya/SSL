"""MultiVENT-Raw (arXiv:2609.28437) — unedited event footage, mostly phones, 667 WebDataset shards (~6.7 GB each) on
Hugging Face. Labelled with the CENSUS (soundloc.census): stereo audit + music gate + event miner per chunk.

Why streaming: audio is muxed inside each chunk's mp4, so whole shards have to be downloaded — but they never sit on
disk. Each shard tar is read straight off the HTTP response (resuming from the exact byte after a dropped connection);
chunk mp4s go one at a time into a capped spool, worker threads run the census on them and delete them. Download and
processing overlap; disk use stays at  spool cap + jobs x (miner temp, ~0.3 GB).

  huggingface-cli login            # gated repo; access approved on HF first
  python -m soundloc.sources.multivent run --repo hltcoe/microvent --work out/microvent        # dev set first
  python -m soundloc.sources.multivent run --work out/mvr --shards 0-99 --jobs 4 --spool-gb 10
  python -m soundloc.sources.multivent recut --work out/mvr --top 40
  python -m soundloc.census report --work out/mvr
  (--source local --root <mirror> reads tars from disk instead of HF; used for testing)

Disk budget with a 26 GB quota: --spool-gb 10, --jobs 4 (~1-2 GB miner temp), --min-free-gb 4 margin.
"""
import argparse
import io
import json
import os
import queue
import re
import shutil
import signal
import tarfile
import threading
import time
from collections import Counter

from ..census.chunk import add_chunk_args, preflight, run_chunk
from ..census.ledger import Ledger
from ..census.report import add_recut_args, recut, report, select_events
from ..persist import fnum

VIDEO_EXTS = ("mp4", "mov", "mkv", "webm")


def chunk_of(member_name):
    return os.path.basename(member_name).split(".", 1)[0]


def shard_num(name):
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else -1


def parse_ranges(s):
    if not s:
        return None
    out = set()
    for part in s.split(","):
        lo, _, hi = part.strip().partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


# ----------------------------------------------------------------------------- shard sources
def list_shards(a):
    """[(shard name, size in bytes)] selected by --shards."""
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
    """(file-like, close_fn). HF: one streamed GET of the shard tar, never written to disk."""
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
    """Sequential HTTP reader that survives dropped connections: it reconnects with `Range: bytes=<pos>-` at the exact
    byte it stopped at, so nothing is downloaded twice. Drops are expected — while the spool is full the connection
    sits idle and the CDN closes it. Each reconnect goes back through /resolve, which also refreshes an expired signed
    CDN URL. Gives up after `retries` consecutive failures."""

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


def tar_videos(a, shard, want=None):
    """Stream a shard tar: yields (chunk id, tar member, tarfile) for the video file and json of each chunk
    (only chunks in `want`, if given)."""
    f, close = open_stream(a, shard)
    try:
        with tarfile.open(fileobj=f, mode="r|") as tf:
            for m in tf:
                if m.isfile() and (want is None or chunk_of(m.name) in want):
                    yield chunk_of(m.name), m, tf
    finally:
        close()


# ----------------------------------------------------------------------------- bounded spool
class Spool:
    """Byte budget for chunk mp4s on disk; the downloader blocks when full (backpressure)."""

    def __init__(self, path, cap_bytes, min_free_bytes):
        self.path, self.cap, self.min_free = path, cap_bytes, min_free_bytes
        self.used, self.peak, self.cv = 0, 0, threading.Condition()

    def reserve(self, n, stop):
        with self.cv:
            while self.used > 0 and not stop.is_set() and (
                    self.used + n > self.cap or shutil.disk_usage(self.path).free - n < self.min_free):
                self.cv.wait(1.0)
            self.used += n
            self.peak = max(self.peak, self.used)

    def release(self, n):
        with self.cv:
            self.used -= n
            self.cv.notify_all()


# ----------------------------------------------------------------------------- downloader -> workers
def stream_shard(a, shard, ledger, spool, q, stop, spool_dir):
    """Write each chunk's video into the spool and queue it (with its json metadata) for the workers."""
    cur, group = None, {}
    t0, nbytes = time.time(), 0

    def flush():
        if cur and group.get("mp4"):
            ledger.enqueue(cur, shard)
            q.put(dict(cid=cur, shard=shard, mp4=group["mp4"], size=group["size"], meta=group.get("meta", {})))

    members = tar_videos(a, shard)
    try:
        for cid, m, tf in members:
            if stop.is_set():
                raise RuntimeError("stopped")
            nbytes += m.size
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
        members.close()  # closes the HTTP stream
        flush()  # a fully written mp4 whose group was cut short by an error still gets processed


def downloader(a, shards, ledger, spool, q, stop, spool_dir):
    try:
        for shard, _ in shards:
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
                    print(f"[dl] {e}\n[dl] stopping: check gated-repo access at https://huggingface.co/datasets/"
                          f"{a.repo} and that your token can read gated repos", flush=True)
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


def worker(a, ledger, spool, q, tmp_root, counter):
    while True:
        job = q.get()
        if job is None:
            return
        stat = run_chunk(a, ledger, job, tmp_root)
        spool.release(job["size"])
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


def run(a):
    preflight(a)
    os.makedirs(a.work, exist_ok=True)
    spool_dir, tmp_root = os.path.join(a.work, "_spool"), os.path.join(a.work, "_tmp")
    for d in (spool_dir, tmp_root):  # leftovers from a crash are incomplete by definition
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    ledger = Ledger(a.work)
    shards = list_shards(a)
    todo = [(s, n) for s, n in shards if s not in ledger.shards_done]
    print(f"[run] {len(shards)} shards selected, {len(todo)} to do "
          f"(~{sum(n for _, n in todo) / 1e9:.0f} GB to stream, largest {max((n for _, n in todo), default=0) / 1e9:.1f}"
          f" GB); {len(ledger.done)} chunks already in ledger")
    print(f"[run] spool cap {a.spool_gb} GB, min free {a.min_free_gb} GB, {a.jobs} workers, "
          f"free now {shutil.disk_usage(a.work).free / 1e9:.1f} GB")
    spool = Spool(spool_dir, a.spool_gb * 1e9, a.min_free_gb * 1e9)
    q, stop = queue.Queue(), threading.Event()
    counter = Counter(n=0)
    counter["lock"], counter["t0"] = threading.Lock(), time.time()
    dl = threading.Thread(target=downloader, args=(a, todo, ledger, spool, q, stop, spool_dir), daemon=True)
    ws = [threading.Thread(target=worker, args=(a, ledger, spool, q, tmp_root, counter), daemon=True)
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
    report(a.work)


# ----------------------------------------------------------------------------- recut
def fetch_for_recut(a, shard, chunks, tmp):
    """Re-stream one shard and hand each wanted chunk's video to the census recut; stop as soon as all are cut."""
    todo = dict(chunks)
    for cid, m, tf in tar_videos(a, shard, want=todo):
        ext = m.name.rsplit(".", 1)[-1].lower()
        if ext not in VIDEO_EXTS or cid not in todo:
            continue
        src = os.path.join(tmp, f"{cid}.{ext}")
        with open(src, "wb") as fo:
            shutil.copyfileobj(tf.extractfile(m), fo, 1 << 20)
        for e in todo.pop(cid):
            yield e, src, 0.0
        os.remove(src)
        if not todo:
            break  # everything this shard owed is cut: stop downloading it
    if todo:
        print(f"[recut] {shard}: chunks not found in tar: {sorted(todo)}")


def recut_cmd(a):
    if a.source == "hf":
        a.shards = ",".join(str(shard_num(s)) for s in select_events(a) if s.startswith("shard_"))
        list_shards(a)  # fills a.shard_paths / a.shard_sizes for HF streaming
    recut(a, fetch_for_recut, handles=lambda s: s.startswith("shard_"))


# ----------------------------------------------------------------------------- cli
def add_source_args(p):
    p.add_argument("--repo", default="hltcoe/multivent-raw", help="or hltcoe/microvent (dev set)")
    p.add_argument("--revision", default="main")
    p.add_argument("--source", choices=["hf", "local"], default="hf")
    p.add_argument("--root", default="", help="local mirror (with --source local)")
    p.add_argument("--reconnects", type=int, default=10,
                   help="consecutive mid-stream reconnects (Range resume) before a shard attempt fails")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="stream shards and run the census on every chunk")
    p.add_argument("--work", default="out/multivent-seld")
    add_source_args(p)
    p.add_argument("--shards", default="", help="e.g. 0-99,150 (default: all)")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--spool-gb", type=float, default=10, help="max chunk mp4 bytes on disk at once")
    p.add_argument("--min-free-gb", type=float, default=4, help="pause downloading below this free space")
    p.add_argument("--retries", type=int, default=4, help="full restarts of a shard after a non-network failure")
    p.add_argument("--log-every", type=int, default=25)
    add_chunk_args(p)
    p = sub.add_parser("recut", help="re-stream only the shards holding selected events and cut preview clips")
    add_recut_args(p)
    add_source_args(p)
    a = ap.parse_args()
    if getattr(a, "miner_args", None) and a.miner_args[:1] == ["--"]:
        a.miner_args = a.miner_args[1:]
    run(a) if a.cmd == "run" else recut_cmd(a)


if __name__ == "__main__":
    main()
