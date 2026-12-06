"""Vision side of the window labeller, step 1: frames of a window -> consecutive pairs -> keypoint matches.

Matchers (all write one .npz per frame pair into the window's matches/ folder):
  superglue   SuperPoint + SuperGlue via the third_party script        -> *_matches.npz (index array, -1 = unmatched)
  loftr       kornia LoFTR                                              -> *_matches_loftr.npz
  orb         OpenCV ORB, written in LoFTR format (quick CPU look only) -> *_matches_loftr.npz
"""
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

RESIZE = (320, 240)          # matcher input size (width, height)
LOFTR_MIN_CONFIDENCE = 0.5
MATCH_FILES = {"superglue": "*_matches.npz", "loftr": "*_matches_loftr.npz"}


# ----------------------------------------------------------------------------- frames
def extract_frames_from_segment(video_path, output_dir, interval_sec=1, start_sec=0, duration_sec=5):
    """Frames of one time segment of the original video (decoded with ffmpeg, no clip file saved)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    from . import media
    v = media.first_stream(media.probe(video_path), "video")
    width, height = int(v["width"]), int(v["height"])
    num, den = map(int, v["r_frame_rate"].split("/"))
    step = max(1, int(num / den * interval_sec))
    proc = subprocess.Popen(["ffmpeg", "-y", "-ss", str(start_sec), "-t", str(duration_sec), "-i", str(video_path),
                             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_size = width * height * 3
    idx = saved = 0
    while True:
        raw = proc.stdout.read(frame_size)
        if len(raw) < frame_size:
            break
        if idx % step == 0:
            cv2.imwrite(str(output_dir / f"{saved:05d}.jpg"), np.frombuffer(raw, np.uint8).reshape(height, width, 3))
            saved += 1
        idx += 1
    proc.stdout.close()
    proc.wait()
    return saved


def extract_all_frames(video, out_dir, interval):
    """One decode pass for a whole video (much faster than one ffmpeg call per window when windows overlap).
    Frame k is at t = k*interval s; 640 px is plenty since matchers resize to 320x240."""
    from . import media
    out_dir.mkdir(parents=True, exist_ok=True)
    if not any(out_dir.glob("*.jpg")):
        media.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-vf", f"fps=1/{interval},scale=640:-2",
                   "-q:v", "3", "-start_number", "0", out_dir / "%05d.jpg"])
    return sorted(out_dir.glob("*.jpg"))


def copy_window_frames(all_frames, frames_dir, start, clip_sec, interval):
    frames_dir.mkdir(parents=True, exist_ok=True)
    k0, n = int(round(start / interval)), int(round(clip_sec / interval))
    for i, src in enumerate(all_frames[k0:k0 + n]):
        dst = frames_dir / f"{i:05d}.jpg"
        if not dst.exists():
            shutil.copyfile(src, dst)
    return len(list(frames_dir.glob("*.jpg")))


def generate_frame_pairs(frames_dir, pairs_file):
    frames = sorted(frames_dir.glob("*.jpg"))
    if len(frames) < 2:
        raise RuntimeError("Not enough frames for matching")
    with open(pairs_file, "w") as f:
        for a, b in zip(frames, frames[1:]):
            f.write(f"{a.name} {b.name}\n")


def read_pairs(pairs_file):
    with open(pairs_file) as f:
        return [line.split() for line in f if line.strip()]


# ----------------------------------------------------------------------------- matchers
def run_superglue(frames_dir, pairs_file, output_dir, superglue_script, force_cpu=False):
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(superglue_script), "--input_dir", str(frames_dir), "--input_pairs", str(pairs_file),
           "--output_dir", str(output_dir), "--resize", str(RESIZE[0]), str(RESIZE[1]), "--superglue", "outdoor"]
    if force_cpu:
        cmd.append("--force_cpu")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


_LOFTR = {}


def run_loftr(frames_dir, pairs_file, output_dir, weights="outdoor", confidence_threshold=LOFTR_MIN_CONFIDENCE,
              force_cpu=False):
    import torch
    from kornia.feature import LoFTR
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
    key = (weights, str(device))
    if key not in _LOFTR:
        _LOFTR[key] = LoFTR(pretrained=weights).to(device).eval()

    def gray(name):
        img = cv2.imread(str(frames_dir / name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"Cannot read image: {frames_dir / name}")
        return (torch.from_numpy(cv2.resize(img, RESIZE)).float() / 255.0)[None, None].to(device)

    with torch.inference_mode():
        for n0, n1 in read_pairs(pairs_file):
            r = _LOFTR[key]({"image0": gray(n0), "image1": gray(n1)})
            conf = r["confidence"].cpu().numpy()
            keep = conf >= confidence_threshold
            _save_loftr_format(output_dir, n0, n1, r["keypoints0"].cpu().numpy()[keep],
                               r["keypoints1"].cpu().numpy()[keep], conf[keep])


def run_orb(frames_dir, pairs_file, output_dir):
    """Quick CPU matcher in LoFTR format. For a fast look only: training labels should come from LoFTR/SuperGlue."""
    output_dir.mkdir(parents=True, exist_ok=True)
    orb = cv2.ORB_create(2000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    for n0, n1 in read_pairs(pairs_file):
        ims = [cv2.resize(cv2.imread(str(frames_dir / n), cv2.IMREAD_GRAYSCALE), RESIZE) for n in (n0, n1)]
        (k0, d0), (k1, d1) = [orb.detectAndCompute(im, None) for im in ims]
        p0 = p1 = np.zeros((0, 2), np.float32)
        conf = np.zeros(0, np.float32)
        if d0 is not None and d1 is not None:
            m = [x for x in bf.match(d0, d1) if x.distance <= 64]
            p0 = np.float32([k0[x.queryIdx].pt for x in m]).reshape(-1, 2)
            p1 = np.float32([k1[x.trainIdx].pt for x in m]).reshape(-1, 2)
            conf = np.float32([1 - x.distance / 128 for x in m])
        _save_loftr_format(output_dir, n0, n1, p0, p1, conf)


def _save_loftr_format(output_dir, n0, n1, k0, k1, conf):
    np.savez(str(output_dir / f"{Path(n0).stem}_{Path(n1).stem}_matches_loftr.npz"),
             keypoints0=k0.astype(np.float32), keypoints1=k1.astype(np.float32), confidence=conf.astype(np.float32),
             matcher=np.array("loftr"))


# ----------------------------------------------------------------------------- reading matches back
def load_matches(matches_dir, kind):
    """(mkpts0, mkpts1, confidence) per frame pair, in pair order. kind: 'superglue' or 'loftr' (ORB included)."""
    for p in sorted(Path(matches_dir).glob(MATCH_FILES[kind])):
        d = np.load(p, allow_pickle=True)
        if kind == "loftr":
            if "matcher" not in d or str(d["matcher"]) != "loftr":
                continue
            keep = d["confidence"] >= LOFTR_MIN_CONFIDENCE
            yield d["keypoints0"][keep], d["keypoints1"][keep], d["confidence"][keep]
        else:
            m = d["matches"]
            valid = m != -1
            conf = d["match_confidence"] if "match_confidence" in d else np.ones(len(m), np.float32)
            yield d["keypoints0"][valid], d["keypoints1"][m[valid]], conf[valid]
