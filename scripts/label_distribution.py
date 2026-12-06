"""What labels does a manifest give? Data quality, which motion (camera / object) carries the label, side balance.

  python scripts/label_distribution.py                       # LoFTR manifest
  python scripts/label_distribution.py --cue superglue
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soundloc.config import PROCESSED_DIR, SHORTLIST_DIR  # noqa: E402
from soundloc.windows import CUES, MATCHERS, motion_presence  # noqa: E402


def label_distribution(manifest_path, processed_dir, motion_key):
    manifest = json.load(open(manifest_path))
    sides, quality = Counter(), Counter()
    has_camera = has_object = neither = 0
    for entry in manifest:
        path = Path(processed_dir) / entry["video_id"] / entry["clip_id"] / "result.json"
        try:
            vm = json.load(open(path)).get(motion_key)
        except (FileNotFoundError, json.JSONDecodeError):
            quality["missing/corrupted"] += 1
            continue
        if vm is None:
            quality["no motion estimate"] += 1
            continue
        if not isinstance(vm, dict) or "camera_world_side" not in vm:
            quality["old format"] += 1
            continue
        hc, ho = motion_presence(vm)
        has_camera += hc
        has_object += ho
        neither += not hc and not ho
        side = vm["camera_world_side"] if hc else (vm["object_world_side"] if ho else "ambiguous")
        if side == "ambiguous":
            print(f"⚠️  Ambiguous entry: {path}")
        sides[side] += 1
    total = len(manifest)
    valid = total - sum(quality.values())
    print(f"\nTotal manifest entries: {total}\n\nData quality:")
    for k in ("missing/corrupted", "no motion estimate", "old format"):
        print(f"  {k + ':':20s} {quality[k]:6d} ({100 * quality[k] / max(total, 1):.1f}%)")
    print(f"  {'valid:':20s} {valid:6d}")
    if valid == 0:
        print("\n⚠️  No valid entries.")
        return
    print("\nMotion source breakdown (of valid):")
    for name, n in (("camera motion", has_camera), ("object motion", has_object), ("neither", neither)):
        print(f"  {name:14s} {n:6d} ({100 * n / valid:.1f}%)")
    print("\nSide distribution (of valid):")
    for side, n in sides.most_common():
        print(f"  {side:>10}: {n:>6} ({100 * n / valid:.1f}%)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cue", choices=list(CUES), default="loftr")
    ap.add_argument("--manifest", help="default: SHORTLIST_DIR/<the cue's manifest>")
    a = ap.parse_args()
    label_distribution(a.manifest or SHORTLIST_DIR / MATCHERS[a.cue][1], PROCESSED_DIR, CUES[a.cue])


if __name__ == "__main__":
    main()
