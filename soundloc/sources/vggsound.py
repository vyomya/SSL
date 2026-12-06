"""VGGSound — 10 s YouTube clips listed in data/vggsound.csv, labelled with the WINDOW LABELLER.

  download   CSV rows -> <DATA>/video/<ytid>_<start>_<end>.mp4 + <DATA>/audio/<same>.wav (yt-dlp sections + ffmpeg)
  label      every video in <DATA>/video with a matching wav -> 5 s windows (stride 2 s) -> LoFTR + SuperGlue motion,
             raw IID -> <DATA>/processed/<video>/<clip>/result.json, and the shortlisted windows in
             <DATA>/shortlisted/index_loftr.json (LoFTR) and index.json (SuperGlue) for training.
             Windows with a complete result.json are not recomputed; --recompute-motion re-reads their saved
             matches (no re-matching) after a change to the motion analysis.

  python -m soundloc.sources.vggsound download --limit 100
  python -m soundloc.sources.vggsound label
"""
import argparse
import csv
import json

from .. import media
from ..config import AUDIO_DIR, PROCESSED_DIR, SHORTLIST_DIR, VGGSOUND_CSV, VIDEO_DIR
from ..iid import compute_audio_stats_segment
from ..matching import extract_frames_from_segment
from ..motion import analyze_motion
from ..persist import write_json_atomic
from ..windows import (CLIP_SEC, CUES, FRAME_INTERVAL_SEC, MATCHERS, STRIDE, clip_name, is_complete,
                       manifest_entry, match_window, passes_shortlist_rule, window_starts)

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
CLIP_LEN_S = 10


# ----------------------------------------------------------------------------- download
def download(limit=0, cookies_from_browser="", ytdlp_args=""):
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    with open(VGGSOUND_CSV) as f:
        rows = [r for r in csv.reader(f) if r and not r[0].startswith("#")]
    for i, row in enumerate(rows[:limit or None]):
        ytid, start = row[0], int(row[1])
        stem = f"{ytid}_{start}_{start + CLIP_LEN_S}"
        video, wav = VIDEO_DIR / f"{stem}.mp4", AUDIO_DIR / f"{stem}.wav"
        if video.exists() and wav.exists():
            continue
        print(f"[{i + 1}/{len(rows)}] {stem}", flush=True)
        try:
            media.ytdlp(["--format", "bestvideo+bestaudio/best", "--merge-output-format", "mp4",
                         "--download-sections", f"*{start}-{start + CLIP_LEN_S}", "-o", str(video),
                         media.youtube_url(ytid)], cookies_from_browser, ytdlp_args)
            media.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-vn", "-acodec", "pcm_s16le", wav])
        except media.CommandError as e:  # unavailable / private videos are common in VGGSound
            print(f"  skipped: {e}", flush=True)


# ----------------------------------------------------------------------------- label
def label_window(video_path, audio_path, start, clip_dir):
    clip_dir.mkdir(parents=True, exist_ok=True)
    extract_frames_from_segment(video_path, clip_dir / "frames", FRAME_INTERVAL_SEC, start_sec=start,
                                duration_sec=CLIP_SEC)
    motion = match_window(clip_dir, ("loftr", "superglue"))
    return {"sample": clip_dir.name, "video_path": str(video_path), "audio_path": str(audio_path),
            "start_sec": start, "end_sec": start + CLIP_SEC, **motion,
            "audio_spatial": compute_audio_stats_segment(audio_path, start_sec=start, duration_sec=CLIP_SEC)}


def label_video(video_path, audio_path, recompute_motion=False):
    """Label every window of one video; returns {cue: [manifest entries of its shortlisted windows]}."""
    stem = video_path.stem
    shortlisted = {cue: [] for cue in CUES}
    for start in window_starts(media.duration(video_path), CLIP_SEC, STRIDE):
        end = start + CLIP_SEC
        clip = clip_name(start, end)
        clip_dir = PROCESSED_DIR / stem / clip
        result_path = clip_dir / "result.json"
        try:
            result = json.load(open(result_path)) if result_path.exists() else None
            if is_complete(result):
                print(f"  ✅ Already processed: {clip}")
                if recompute_motion and (clip_dir / "matches").exists():
                    for cue, key in CUES.items():
                        result[key] = analyze_motion(clip_dir / "matches", MATCHERS[cue][2])
                    write_json_atomic(result_path, result)
            else:
                print(f"  🚀 Processing{' (incomplete result.json)' if result else ''}: {clip}")
                result = label_window(video_path, audio_path, start, clip_dir)
                write_json_atomic(result_path, result)
            for cue, key in CUES.items():
                if passes_shortlist_rule(result.get(key), result["audio_spatial"]):
                    shortlisted[cue].append(manifest_entry(stem, clip, video_path, audio_path, start, end))
                    print(f"  ⭐ Shortlisted ({cue}): {stem}_{clip}")
        except Exception as e:
            print(f"  ❌ Failed {clip}: {e}")
    return shortlisted


def label(recompute_motion=False):
    SHORTLIST_DIR.mkdir(parents=True, exist_ok=True)
    shortlisted = {cue: [] for cue in CUES}
    videos = sorted(v for v in VIDEO_DIR.iterdir() if v.suffix in VIDEO_EXTS)
    for i, video_path in enumerate(videos):
        audio_path = AUDIO_DIR / f"{video_path.stem}.wav"
        if not audio_path.exists():
            print(f"\n⚠️  No matching audio for {video_path.stem}, skipping")
            continue
        print(f"\n{'=' * 60}\n📹 [{i + 1}/{len(videos)}] {video_path.stem}")
        for cue, entries in label_video(video_path, audio_path, recompute_motion).items():
            shortlisted[cue].extend(entries)
    for cue, entries in shortlisted.items():
        path = SHORTLIST_DIR / MATCHERS[cue][1]
        write_json_atomic(path, entries)
        print(f"✅ {path.name:<17} {len(entries):>6} clips → {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download", help="fetch the CSV's clips with yt-dlp")
    p.add_argument("--limit", type=int, default=0, help="only the first N CSV rows (0 = all)")
    p.add_argument("--cookies-from-browser", default="")
    p.add_argument("--ytdlp-args", default="")
    p = sub.add_parser("label", help="window-label every downloaded clip and write the manifests")
    p.add_argument("--recompute-motion", action="store_true",
                   help="rebuild motion of finished windows from their saved matches (no re-matching)")
    a = ap.parse_args()
    if a.cmd == "download":
        download(a.limit, a.cookies_from_browser, a.ytdlp_args)
    else:
        label(a.recompute_motion)


if __name__ == "__main__":
    main()
