"""Crash-safe writes: atomic JSON, and append-only CSV ledgers that survive a hard kill and schema growth."""
import csv
import json
import os
from pathlib import Path

import numpy as np


def fnum(v):
    """float(v), or None if it is not a finite number (CSV cells are strings, often empty)."""
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def csv_cell(v):
    """Floats rounded to 3 decimals, nan/inf as an empty cell, everything else as is."""
    if isinstance(v, float):
        return round(v, 3) if np.isfinite(v) else ""
    return v


def r3(v):
    """v rounded to 3 decimals for a CSV cell, or '' if it is not a finite number."""
    f = fnum(v)
    return "" if f is None else round(f, 3)


def write_json_atomic(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def append_csv(path, cols, rows):
    """Append rows; a new file gets `cols` as header, an existing file keeps its own header (so an older file never
    gets misaligned columns)."""
    if not rows:
        return
    new = not os.path.exists(path)
    if not new:
        with open(path, newline="") as f:
            cols = next(csv.reader(f), cols) or cols
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def latest_by(rows, key):
    """Last row per key (a retried row replaces the earlier one)."""
    return list({r[key]: r for r in rows}.values())


def repair_tail(path):
    """A hard kill (SIGKILL) mid-append can leave a half-written last line. Drop it, so the next append starts on a
    fresh line instead of gluing two rows together. Returns the number of bytes removed."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return 0
    with open(path, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return 0
        f.seek(0)
        data = f.read()
        cut = data.rfind(b"\n") + 1
        f.truncate(cut)
        return len(data) - cut


def upgrade_header(path, cols):
    """If a file from an older version lacks some of today's columns, rewrite it once with the full header (old rows
    keep their values; the new columns stay blank), so new rows don't lose those fields."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        old = r.fieldnames or []
        if all(c in old for c in cols):
            return
        rows = list(r)
    merged = list(cols) + [c for c in old if c not in cols]
    tmp = path + ".upgrade"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, merged, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    print(f"[run] {os.path.basename(path)}: added columns {[c for c in cols if c not in old]}", flush=True)


def open_csv_ledger(path, cols):
    """Make a CSV ledger safe to append to after a crash or a schema change."""
    n = repair_tail(path)
    if n:
        print(f"[run] {os.path.basename(path)}: dropped a half-written last line ({n} bytes) left by a hard kill; "
              f"that row is simply redone", flush=True)
    upgrade_header(path, cols)
