"""The window labeller: cut a video into overlapping 5 s windows, label each from vision (camera / object motion
from frame matches) and audio (IID side), and shortlist the windows where they agree.

One window's result.json:
  sample, video_path, audio_path, start_sec, end_sec,
  visual_motion_loftr   LoFTR (or ORB) motion summary        -> manifest index_loftr.json
  visual_motion         SuperGlue motion summary             -> manifest index.json
  audio_spatial         IID stats used by the shortlist rule
The manifests are what train.py reads.
"""
from .config import SUPERGLUE_SCRIPT
from .matching import generate_frame_pairs, run_loftr, run_orb, run_superglue
from .motion import analyze_motion

CLIP_SEC = 5
STRIDE = 2
FRAME_INTERVAL_SEC = 1
MOTION_THRESHOLD_PX = 1.0   # net point flow below this is "not moving"

# matcher -> (result key, manifest name, motion analysis kind). Run order = dict order.
MATCHERS = {
    "orb": ("visual_motion_loftr", "index_loftr.json", "loftr"),
    "loftr": ("visual_motion_loftr", "index_loftr.json", "loftr"),
    "superglue": ("visual_motion", "index.json", "superglue"),
}
CUES = {"loftr": "visual_motion_loftr", "superglue": "visual_motion"}   # cue -> result key


def window_starts(duration, clip_sec=CLIP_SEC, stride=STRIDE):
    return list(range(0, int(duration - clip_sec) + 1, stride))


def clip_name(start, end):
    return f"clip_{start:04d}_{end:04d}"


def is_complete(result):
    """A result.json written by the current labeller (has the world-space motion fields)."""
    vm = result.get("visual_motion_loftr") if result else None
    return isinstance(vm, dict) and all(k in vm for k in (
        "camera_world_side", "camera_net_flow", "object_world_side", "object_net_flow"))


def match_window(clip_dir, matchers, force_cpu=False):
    """frames/ -> pairs.txt -> matches/ -> {result key: motion summary} for the requested matchers."""
    frames, pairs, matches = clip_dir / "frames", clip_dir / "pairs.txt", clip_dir / "matches"
    generate_frame_pairs(frames, pairs)
    out = {}
    for m in (m for m in MATCHERS if m in matchers):
        if m == "orb":
            run_orb(frames, pairs, matches)
        elif m == "loftr":
            run_loftr(frames, pairs, matches, force_cpu=force_cpu)
        else:
            run_superglue(frames, pairs, matches, SUPERGLUE_SCRIPT, force_cpu)
        key, _, kind = MATCHERS[m]
        out[key] = analyze_motion(matches, kind)
    return out


def manifest_entry(video_id, clip_id, video_path, audio_path, start, end):
    return {"video_id": video_id, "clip_id": clip_id, "video_path": str(video_path), "audio_path": str(audio_path),
            "start_sec": start, "end_sec": end}


# ----------------------------------------------------------------------------- the shortlist rule
def motion_presence(vm, threshold=MOTION_THRESHOLD_PX):
    """(camera moved, object moved): a side was found and its net flow exceeds the threshold."""
    cf, of = vm.get("camera_net_flow"), vm.get("object_net_flow")
    has_camera = vm.get("camera_world_side") is not None and cf is not None and abs(cf) > threshold
    has_object = vm.get("object_world_side") is not None and of is not None and abs(of) > threshold
    return has_camera, has_object


def shortlist_decision(motion, audio):
    """(keep the window?, why). Keep only if the audio side is clear and agrees with what moved in the image."""
    if motion is None:
        return False, "no motion estimate (too few matches)"
    if audio is None:
        return False, "no audio stats"
    # audio gates (cheapest rejection first)
    if audio.get("ego_suppressed") and audio.get("num_active_windows", 0) < 2:
        return False, "no external sound above bike/background (< 2 s)"
    if audio.get("dominant_side") == "ambiguous":
        return False, "audio ambiguous (|mean IID| < 1 dB or < 2 active s)"
    consistency = audio.get("iid_consistency", 0.0)
    if consistency < 0.6:
        return False, f"IID side inconsistent ({consistency:.2f} < 0.6)"
    a = audio["dominant_side"]
    # match quality gates
    if motion.get("mean_confidence", 0.0) < 0.5:
        return False, "low match confidence"
    if motion.get("total_matches", 0) < 50:
        return False, f"too few matches ({motion.get('total_matches', 0)} < 50)"
    # what moved, and does its side agree with the audio?
    hc, ho = motion_presence(motion)
    cs, os_ = motion.get("camera_world_side"), motion.get("object_world_side")
    cf, of = motion.get("camera_net_flow"), motion.get("object_net_flow")
    ir, ni, no = motion.get("inlier_ratio", 0.0), motion.get("num_inliers", 0), motion.get("num_outliers", 0)
    if not hc and not ho:
        return False, "no motion > 1 px"
    if hc and not ho:
        if ir < 0.5 or ni < 50:
            return False, "camera-only: weak background fit"
        return cs == a, f"camera-only: camera {cs} {'==' if cs == a else '!='} audio {a}"
    if ho and not hc:
        if no < 30:
            return False, "object-only: < 30 foreground matches"
        return os_ == a, f"object-only: object {os_} {'==' if os_ == a else '!='} audio {a}"
    if cs == os_ == a:                         # all three agree: strongest signal
        return True, f"camera, object and audio all {a}"
    if cs == a and os_ != a:                   # trust the camera if the background dominates
        return ir > 0.75, f"camera==audio, object differs: inlier {ir:.2f} {'>' if ir > 0.75 else '<='} 0.75"
    if os_ == a and cs != a:                   # trust the object if it is large and moves more
        foreground = no / max(ni + no, 1)
        return (foreground > 0.3 and abs(of) > abs(cf),
                "object==audio, camera differs: foreground share / strength check")
    return False, f"neither camera ({cs}) nor object ({os_}) matches audio ({a})"


def passes_shortlist_rule(motion, audio):
    return shortlist_decision(motion, audio)[0]
