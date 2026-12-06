"""How much of a collection is really stereo? (IID labels need genuine stereo: dual-mono gives nothing.)

  python scripts/audit_stereo.py files [AUDIO_DIR]               channel count + sample rate of every audio file
  python scripts/audit_stereo.py manifest [INDEX_JSON] [-n 50]    stereo verdict + |IID| of a random sample of
                                                                  shortlisted windows (the 5 s each entry points at)
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soundloc.config import AUDIO_DIR, SHORTLIST_DIR  # noqa: E402
from soundloc.iid import SILENCE_RMS, read_segment  # noqa: E402
from soundloc.stereo import stereo_audit  # noqa: E402


def audit_files(audio_dir):
    files = [f for ext in ("wav", "mp3", "flac") for f in Path(audio_dir).glob(f"*.{ext}")]
    print(f"Total audio files found: {len(files)}")
    if not files:
        return
    channels, rates, errors = Counter(), Counter(), []
    for i, f in enumerate(files):
        if i % 500 == 0:
            print(f"  Processing {i}/{len(files)}...", flush=True)
        try:
            info = sf.info(str(f))
            channels[info.channels] += 1
            rates[info.samplerate] += 1
        except Exception as e:
            errors.append((f.name, str(e)))
    pct = lambda n: f"{100 * n / len(files):.1f}%"
    print(f"\n{'=' * 40}\nChannel distribution:")
    for ch, n in sorted(channels.items()):
        print(f"  {({1: 'Mono', 2: 'Stereo'}.get(ch, f'{ch}-channel'))} ({ch}ch): {n:>6} files  ({pct(n)})")
    print("\nSample rate distribution:")
    for sr, n in sorted(rates.items()):
        print(f"  {sr} Hz: {n:>6} files  ({pct(n)})")
    for name, err in errors[:10]:
        print(f"  failed: {name}: {err}")
    stereo = channels.get(2, 0)
    print(f"\n{'=' * 40}\nStereo files: {stereo} ({pct(stereo)})   Mono files: {channels.get(1, 0)}")
    if stereo == 0:
        print("⚠️  All files are MONO — IID supervision is not possible.")
    elif stereo < len(files) * 0.5:
        print(f"⚠️  Less than 50% stereo — IID supervision will only apply to {stereo} files.")
    else:
        print("✅  Majority stereo — IID supervision is viable (a channel count does not rule out dual-mono: "
              "run `manifest` too).")


def audit_manifest(manifest_path, n_samples):
    manifest = json.load(open(manifest_path))
    sample = random.sample(manifest, min(n_samples, len(manifest)))
    verdicts, iids, errors = Counter(), [], 0
    for entry in sample:
        try:
            x, sr = read_segment(entry["audio_path"], entry["start_sec"], 5)
            res = stereo_audit(x, sr)
            verdicts[res["verdict"]] += 1
            if x.shape[1] < 2:
                continue
            l_rms, r_rms = np.sqrt(np.mean(x[:, 0] ** 2)), np.sqrt(np.mean(x[:, 1] ** 2))
            iid = 20 * np.log10(r_rms / l_rms) if min(l_rms, r_rms) > SILENCE_RMS else 0.0
            if min(l_rms, r_rms) > SILENCE_RMS:
                iids.append(abs(iid))
            print(f"  {Path(entry['audio_path']).stem[:30]:30s} | corr={res.get('lr_corr', np.nan):.4f} | "
                  f"IID={iid:.3f} dB | {res['verdict']}")
        except Exception as e:
            errors += 1
            print(f"  ❌ Error: {entry['audio_path']}: {e}")
    print(f"\n{'=' * 60}\nSampled: {len(sample)} windows")
    for v, n in verdicts.most_common():
        print(f"  {v:45s} {n:4d}  ({100 * n / len(sample):.1f}%)")
    print(f"  errors: {errors}")
    if iids:
        iids = np.array(iids)
        print("\n|IID| over 5 s windows (dB): " + ", ".join(
            f"{name} {v:.3f}" for name, v in zip(("min", "p25", "p50", "p75", "p90", "max"),
                                                 [iids.min(), *np.percentile(iids, [25, 50, 75, 90]), iids.max()])))
        for thr in (1.0, 0.5, 0.1):
            print(f"  windows with |IID| > {thr} dB: {(iids > thr).sum()} ({100 * (iids > thr).mean():.1f}%)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("files")
    p.add_argument("audio_dir", nargs="?", default=AUDIO_DIR)
    p = sub.add_parser("manifest")
    p.add_argument("manifest", nargs="?", default=SHORTLIST_DIR / "index.json")
    p.add_argument("-n", type=int, default=50)
    a = ap.parse_args()
    audit_files(a.audio_dir) if a.cmd == "files" else audit_manifest(a.manifest, a.n)


if __name__ == "__main__":
    main()
