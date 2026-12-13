"""Splitting a clip's mix into stems, and putting each stem back into stereo.

The text-queried models (SAM-Audio, AudioSep) return one mono sound per prompt. Our labeller reads direction from the
stereo L/R difference, so a mono stem is useless to it as is: each stem is turned into a soft time-frequency mask
(|stem| / |mono mix|, clipped to [0, 1]) and that mask is applied to the left and to the right channel of the mix.
The stem then keeps exactly the mix's interaural level and time differences in the bins it owns.

Prompts per clip: the sound each YOLO class on screen can make (CLASS_PROMPTS), the clip's PANNs tags (--tagger
panns), and --prompts given by hand. The models run in their own env via sep_worker.py (--sep-python)."""
import json
import os
import re
import subprocess
import sys

import numpy as np
from scipy.signal import istft, resample_poly, stft

CLASS_PROMPTS = {"car": "car engine and tires on the road", "truck": "truck engine", "bus": "bus engine",
                 "motorcycle": "motorcycle engine", "bicycle": "bicycle bell", "train": "train",
                 "person": "person talking", "dog": "dog barking", "cat": "cat meowing", "horse": "horse hooves",
                 "bird": "bird chirping", "cow": "cow mooing", "sheep": "sheep bleating",
                 "airplane": "airplane engine", "boat": "boat engine"}
NFFT = 2048
EPS = 1e-8


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "stem"


def clip_prompts(classes, tags=(), extra=(), max_tags=3, tag_min_p=0.2):
    """[{"name", "text", "why"}] for one clip, deduplicated by name. classes: YOLO classes seen (most frequent first)."""
    out, seen = [], set()

    def add(text, why):
        name = slug(text)
        if name not in seen:
            seen.add(name)
            out.append(dict(name=name, text=text, why=why))
    for t in extra:
        add(t, "--prompts")
    for c in classes:
        if c in CLASS_PROMPTS:
            add(CLASS_PROMPTS[c], f"yolo:{c}")
    for label, p in list(tags)[:max_tags]:
        if p >= tag_min_p:
            add(label.lower(), f"panns:{p:.2f}")
    return out


def run_worker(items, backend, sep_python, model=None, device="cuda", options=None, job_path="sep_job.json"):
    """Run sep_worker.py over all items in one process (the model loads once)."""
    job = dict(backend=backend, model=model, device=device, options=options or {}, items=items)
    with open(job_path, "w") as f:
        json.dump(job, f, indent=2)
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sep_worker.py")
    cmd = [sep_python or sys.executable, worker, job_path]
    print(f"[sep] {backend}: {len(items)} clips, $ {' '.join(cmd)}", flush=True)
    env = dict(os.environ)
    if sep_python:  # the separator env's own lib/ (its FFmpeg, CUDA libs), as `conda activate` would add
        lib = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(sep_python))), "lib")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [lib, env.get("LD_LIBRARY_PATH")]))
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"separation worker failed (exit {r.returncode}); see its output above")


def to_rate(x, sr, target):
    if sr == target:
        return x
    g = np.gcd(int(sr), int(target))
    return resample_poly(x, target // g, sr // g, axis=0).astype(np.float32)


def restereo(mix, sr, stem, stem_sr):
    """mix: (n, 2) at sr; stem: (m, c) at stem_sr. Returns the stem as (n, 2) at sr, and the mask's mean (the share of
    the mix's time-frequency energy it took). A stereo stem (Demucs) is only resampled and length-matched."""
    s = to_rate(stem, stem_sr, sr)
    s = s[:len(mix)] if len(s) >= len(mix) else np.pad(s, ((0, len(mix) - len(s)), (0, 0)))
    if s.shape[1] >= 2:
        return s[:, :2].astype(np.float32), float("nan")
    _, _, zm = stft(mix.mean(1), sr, nperseg=NFFT, noverlap=NFFT * 3 // 4)
    _, _, zs = stft(s[:, 0], sr, nperseg=NFFT, noverlap=NFFT * 3 // 4)
    mask = np.clip(np.abs(zs) / (np.abs(zm) + EPS), 0, 1)
    out = []
    for ch in range(2):
        _, _, z = stft(mix[:, ch], sr, nperseg=NFFT, noverlap=NFFT * 3 // 4)
        _, y = istft(z * mask, sr, nperseg=NFFT, noverlap=NFFT * 3 // 4)
        out.append(y[:len(mix)])
    y = np.stack(out, 1)
    y = np.pad(y, ((0, len(mix) - len(y)), (0, 0))) if len(y) < len(mix) else y
    p = np.abs(zm) ** 2
    return y.astype(np.float32), float(np.sum(mask * p) / (p.sum() + EPS))
