"""Manifest entry -> training sample.

Audio: 5 s from the original file, split into two halves t and t' (2.5 s each), each turned into a 4-channel
256x256 image (log-magnitude + phase per stereo channel, normalised per channel).
Labels: from the window's result.json, for both motion cues (prefix sp_ / loftr_); IID features from audio_spatial.
"""
import json
from collections import defaultdict
from pathlib import Path

import torch
import torchaudio
from torch.utils.data import Dataset, Subset

from ..iid import as_stereo, load_audio_segment
from ..windows import CUES, motion_presence

N_CLASSES = 32
MAX_FLOW_PX = 50.0             # flow magnitude is clamped here before binning
IGNORE = -100                  # CrossEntropyLoss ignore_index: no usable motion label
SIDE_CODE = {"left": 0, "ambiguous": 1, "center": 1, "right": 2}
CUE_PREFIX = {"superglue": "sp_", "loftr": "loftr_"}


def motion_labels(vm, n_classes=N_CLASSES):
    """Direction class (left half / right half of the bins, position = flow magnitude) and magnitude class.
    Camera motion is the primary signal (inlier-backed); object motion when the camera is still or the background
    fit is weak — the same priority as the shortlist rule."""
    none = {"rotation_direction": IGNORE, "translation_direction": IGNORE, "rotation_class": 0, "translation_class": 0}
    if not vm:
        return none
    has_camera, has_object = motion_presence(vm)
    if has_camera and (not has_object or (vm.get("inlier_ratio") or 0.0) >= 0.75):
        side, flow = vm["camera_world_side"], vm.get("camera_net_flow") or 0.0
    elif has_object:
        side, flow = vm["object_world_side"], vm.get("object_net_flow") or 0.0
    else:
        return none
    half = n_classes // 2
    base = half if side == "right" else 0
    direction = (base + int(min(abs(flow) / MAX_FLOW_PX, 1.0) * (half - 1))) % n_classes
    magnitude = min(int(abs(flow) / (MAX_FLOW_PX / n_classes)), n_classes - 1)
    return {"rotation_direction": direction, "translation_direction": direction,
            "rotation_class": magnitude, "translation_class": magnitude}


def iid_features(audio):
    audio = audio or {}
    mean = audio.get("mean_iid_db", 0.0) or 0.0
    return {"iid_energy": float(audio.get("temporal_iid_energy", 0.0) or 0.0),
            "mean_iid_db": float(mean),
            "abs_mean_iid_db": float(audio.get("abs_mean_iid_db", abs(mean))),
            "iid_consistency": float(audio.get("iid_consistency", 0.0) or 0.0),
            "dominant_side": SIDE_CODE.get(audio.get("dominant_side", "ambiguous"), 1)}


def spectrogram(waveform, n_fft=512, hop=256, size=(256, 256)):
    chans = []
    for ch in range(2):
        stft = torch.stft(waveform[ch], n_fft=n_fft, hop_length=hop, return_complex=True,
                          window=torch.hann_window(n_fft))
        for arr in (torch.log1p(torch.abs(stft)), torch.angle(stft)):
            chans.append(torch.nn.functional.interpolate(arr[None, None], size=size, mode="bilinear",
                                                         align_corners=False).squeeze())
    spec = torch.stack(chans, dim=0)
    for i in range(spec.shape[0]):
        std = spec[i].std()
        if std > 0:
            spec[i] = (spec[i] - spec[i].mean()) / std
    return spec


class AudioVideoDataset(Dataset):
    def __init__(self, manifest_path, processed_dir, sample_rate=48000, clip_duration=2.5):
        self.processed_dir = Path(processed_dir)
        self.sample_rate = sample_rate
        self.clip_duration = clip_duration
        self.clip_length = int(sample_rate * clip_duration)
        with open(manifest_path) as f:
            self.manifest = json.load(f)

    def __len__(self):
        return len(self.manifest)

    def _result(self, entry):
        path = self.processed_dir / entry["video_id"] / entry["clip_id"] / "result.json"
        if not path.exists():
            raise FileNotFoundError(f"result.json not found: {path}")
        with open(path) as f:
            return json.load(f)

    def _pad_or_trim(self, w):
        if w.shape[1] < self.clip_length:
            return torch.nn.functional.pad(w, (0, self.clip_length - w.shape[1]))
        return w[:, :self.clip_length]

    def __getitem__(self, idx):
        entry = self.manifest[idx]
        result = self._result(entry)
        waveform, sr = load_audio_segment(entry["audio_path"], entry["start_sec"], self.clip_duration * 2)
        if sr != self.sample_rate:
            waveform = as_stereo(torchaudio.functional.resample(waveform, sr, self.sample_rate))
        mid = waveform.shape[1] // 2
        item = {"spectrogram_t": spectrogram(self._pad_or_trim(waveform[:, :mid])),
                "spectrogram_t_prime": spectrogram(self._pad_or_trim(waveform[:, mid:mid * 2]))}
        for cue, key in CUES.items():
            item.update({CUE_PREFIX[cue] + k: v for k, v in motion_labels(result.get(key, {})).items()})
        item.update(iid_features(result.get("audio_spatial")))
        item.update(video_id=entry["video_id"], clip_id=entry["clip_id"])
        return item


def split_by_video(dataset, val_videos):
    """Train / val subsets with no video in both."""
    by_video = defaultdict(list)
    for i, entry in enumerate(dataset.manifest):
        by_video[entry["video_id"]].append(i)
    train_v, val_v = set(by_video) - val_videos, set(by_video) & val_videos
    train_i = [i for v in train_v for i in by_video[v]]
    val_i = [i for v in val_v for i in by_video[v]]
    print(f"  Train: {len(train_v)} videos, {len(train_i)} clips")
    print(f"  Val:   {len(val_v)}   videos, {len(val_i)}   clips")
    print(f"  Overlap check: {len(train_v & val_v)} shared videos (must be 0)")
    return Subset(dataset, train_i), Subset(dataset, val_i)
