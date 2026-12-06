"""The census ledger: chunk_stats.csv (one row per chunk), events.csv (kept events), shards_done.txt.

A "shard" is the unit a source fetches (a MultiVENT tar, one YouTube video); a chunk is one file inside it. A shard is
marked done only when all its chunks are recorded without error, so a rerun redoes exactly what is missing."""
import csv
import os
import threading
from collections import Counter

from ..persist import append_csv, open_csv_ledger

STAT_COLS = ["chunk_id", "video_id", "shard", "chunk_start_sec", "duration_s", "width", "height", "orient",
             "fps", "vcodec", "acodec", "channels", "sample_rate", "verdict", "side_to_mid_db", "lr_corr", "rms_db_L",
             "rms_db_R", "side_mid_p10", "side_mid_p50", "side_mid_p90", "mined", "n_events", "n_A", "n_B", "n_B2",
             "n_C", "n_R", "best_rank", "best_av_corr", "music_frac", "chunk_tags", "skip_reason", "status",
             "elapsed_s"]
EVENT_FIELDS = ["id", "category", "rank", "start", "end", "dur", "salience_db", "coherence", "wind_idx",
                "side_mid_db", "ild_med", "ild_range", "ild_trend", "crosses", "tdoa_med_us", "yaw_deg",
                "vis_valid", "vis_trend", "av_corr", "tags", "av_corr_yolo", "yolo_class", "yolo_frames",
                "match_classes", "music_p"]
EVENT_COLS = ["chunk_id", "shard", "orient"] + EVENT_FIELDS


def paths(work):
    return (os.path.join(work, "chunk_stats.csv"), os.path.join(work, "events.csv"),
            os.path.join(work, "shards_done.txt"))


class Ledger:
    def __init__(self, work):
        self.lock = threading.Lock()
        self.stats_p, self.events_p, self.shards_p = paths(work)
        open_csv_ledger(self.stats_p, STAT_COLS)
        open_csv_ledger(self.events_p, EVENT_COLS)
        # only successful chunks count as done; errored ones are retried on the next run
        self.done = ({r["chunk_id"] for r in csv.DictReader(open(self.stats_p)) if r.get("status") == "ok"}
                     if os.path.exists(self.stats_p) else set())
        self.shards_done = set(open(self.shards_p).read().split()) if os.path.exists(self.shards_p) else set()
        self.queued, self.pending = set(), {}  # shard -> [outstanding, closed]
        self.n_chunks, self.shard_errors = Counter(), Counter()

    def skip(self, cid):
        with self.lock:
            return cid in self.done or cid in self.queued

    def enqueue(self, cid, shard):
        with self.lock:
            self.queued.add(cid)
            self.pending.setdefault(shard, [0, False])[0] += 1

    def record(self, stat, events):
        with self.lock:
            append_csv(self.events_p, EVENT_COLS, events)  # events first: a stats row implies its events exist
            append_csv(self.stats_p, STAT_COLS, [stat])
            self.done.add(stat["chunk_id"])
            self.queued.discard(stat["chunk_id"])
            self.n_chunks[stat["shard"]] += 1
            if stat.get("status") != "ok":
                self.shard_errors[stat["shard"]] += 1
            self.pending[stat["shard"]][0] -= 1
            self._maybe_close(stat["shard"])

    def close_shard(self, shard):
        """No more chunks will be enqueued for this shard; it is marked done once they are all recorded."""
        with self.lock:
            self.pending.setdefault(shard, [0, False])[1] = True
            self._maybe_close(shard)

    def _maybe_close(self, shard):
        p = self.pending.get(shard)
        if not (p and p[1] and p[0] == 0):
            return
        del self.pending[shard]
        if self.shard_errors[shard]:
            print(f"[done] {shard}: {self.n_chunks[shard]} chunks this run, {self.shard_errors[shard]} errors "
                  f"-> NOT marked done; the next run retries only the errored chunks", flush=True)
            return
        with open(self.shards_p, "a") as f:
            f.write(shard + "\n")
        self.shards_done.add(shard)
        print(f"[done] {shard}: {self.n_chunks[shard]} chunks this run", flush=True)
