"""Paths. Everything large lives under SSL_DATA_ROOT (scratch on the cluster); the repo only holds code + the CSV."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("SSL_DATA_ROOT", "/fs/nexus-scratch/vyomwal5/vgg"))

# VGGSound layout (window labeller in / out)
VIDEO_DIR = DATA_ROOT / "video"
AUDIO_DIR = DATA_ROOT / "audio"
PROCESSED_DIR = DATA_ROOT / "processed"        # <video>/<clip>/result.json (+ frames, matches)
SHORTLIST_DIR = DATA_ROOT / "shortlisted"      # index.json (SuperGlue), index_loftr.json (LoFTR): train.py input
CHECKPOINT_DIR = DATA_ROOT / "checkpoints"
VGGSOUND_CSV = REPO_ROOT / "data" / "vggsound.csv"

SUPERGLUE_SCRIPT = REPO_ROOT / "third_party" / "SuperGluePretrainedNetwork" / "match_pairs.py"
