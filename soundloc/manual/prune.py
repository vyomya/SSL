"""Delete the clips that have no manual label, to free the space their video, mix and stems take.

  python -m soundloc.manual.prune --work WORK            # dry run: only lists what would go
  python -m soundloc.manual.prune --work WORK --delete   # really delete (no undo)

A clip is kept if WORK/manual/<clip>.json holds at least one label. Otherwise WORK/clips/<clip>/ goes, with its
manual/<clip>.json if there is one. That includes clips marked "No clear source" or "Skip clip" on the page, which are
saved with an empty label list; --keep-marked keeps those. A clip whose JSON cannot be read is never deleted, and
nothing is deleted if no clip at all is labelled (probably the wrong folder). WORK/source.mkv is not touched.
Running prepare again on the same work folder makes the deleted clips again.
"""
import argparse
import json
import os
import shutil
import sys


def verdict(path):
    """(kind, detail) of one manual/<clip>.json; kind: labelled, marked, unlabelled or unreadable."""
    try:
        with open(path) as f:
            js = json.load(f)
        labels, status = js.get("labels") or [], js.get("status") or ""
        if not isinstance(labels, list):
            raise ValueError("labels is not a list")
    except FileNotFoundError:
        return "unlabelled", "never saved"
    except (OSError, ValueError, AttributeError) as e:
        return "unreadable", str(e)
    if labels:
        return "labelled", f"{len(labels)} label(s)"
    return ("marked", status) if status in ("no_source", "skip") else ("unlabelled", "saved with no labels")


def folder_bytes(d):
    return sum(os.lstat(os.path.join(r, f)).st_size for r, _, fs in os.walk(d) for f in fs)


def prune(work, delete=False, keep_marked=False):
    clips, manual = os.path.join(work, "clips"), os.path.join(work, "manual")
    for d in (clips, manual):
        if not os.path.isdir(d):
            sys.exit(f"[prune] no folder {d}: --work must be the folder given to prepare and serve")
    keep, drop = [], []
    for cid in sorted(os.listdir(clips)):
        d = os.path.join(clips, cid)
        if os.path.islink(d) or not os.path.isfile(os.path.join(d, "clip.json")):
            continue  # not a clip folder made by prepare
        kind, detail = verdict(os.path.join(manual, cid + ".json"))
        gone = kind == "unlabelled" or (kind == "marked" and not keep_marked)
        (drop if gone else keep).append((cid, kind, detail))
        if kind == "unreadable":
            print(f"  keep    {cid}: its JSON in manual/ cannot be read ({detail})")
    if not any(kind == "labelled" for _, kind, _ in keep):
        sys.exit(f"[prune] no labelled clip in {work}: nothing deleted. Is this the right folder?")
    total = 0
    for cid, _, detail in drop:
        d, js = os.path.join(clips, cid), os.path.join(manual, cid + ".json")
        size = folder_bytes(d)
        if delete:
            shutil.rmtree(d)
            if os.path.exists(js):
                os.remove(js)
        total += size
        print(f"  {'deleted' if delete else 'would delete'} {cid}: {detail}, {size / 1e6:.1f} MB")
    print(f"[prune] {'deleted' if delete else 'would delete'} {len(drop)} clips ({total / 1e6:.1f} MB), "
          f"{'kept' if delete else 'would keep'} {len(keep)}")
    if drop and not delete:
        print("[prune] dry run, nothing was deleted. Add --delete to delete them.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m soundloc.manual.prune", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="the work folder given to prepare and serve")
    ap.add_argument("--delete", action="store_true", help="really delete (default: only list)")
    ap.add_argument("--keep-marked", action="store_true", help='keep clips marked "No clear source" or "Skip clip"')
    a = ap.parse_args(argv)
    prune(a.work, a.delete, a.keep_marked)


if __name__ == "__main__":
    main()
