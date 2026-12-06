"""python -m soundloc.train [--epochs 100] [--batch-size 16] [--resume]

Reads SSL_DATA_ROOT/shortlisted/index.json (sp) and index_loftr.json (loftr), splits 20 % of the videos off for
validation (same videos for both cues, seed 42), trains both models, writes SSL_DATA_ROOT/checkpoints/."""
import argparse
import random

import torch
from torch.utils.data import DataLoader

from ..config import CHECKPOINT_DIR, PROCESSED_DIR, SHORTLIST_DIR
from ..windows import MATCHERS
from .dataset import N_CLASSES, AudioVideoDataset, split_by_video
from .loop import CUE_NAMES, train_models
from .model import SpatialSoundLocalizationModel

CUES = {"sp": ("superglue", "sp_"), "loftr": ("loftr", "loftr_")}  # model name -> (matcher, label prefix)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lambda1", type=float, default=0.9, help="rotation vs translation weight")
    ap.add_argument("--lambda2", type=float, default=1.0, help="dominant-side weight")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help=f"start from {CHECKPOINT_DIR}/best_<cue>_model.pth")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    full = {cue: AudioVideoDataset(SHORTLIST_DIR / MATCHERS[m][1], PROCESSED_DIR) for cue, (m, _) in CUES.items()}
    videos = sorted({e["video_id"] for ds in full.values() for e in ds.manifest})
    random.Random(42).shuffle(videos)
    val_videos = set(videos[:max(1, int(0.2 * len(videos)))])
    train_loaders, val_loaders, models = {}, {}, {}
    for cue, ds in full.items():
        tr, va = split_by_video(ds, val_videos)
        train_loaders[cue] = DataLoader(tr, batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
                                        pin_memory=True, generator=torch.Generator().manual_seed(42))
        val_loaders[cue] = DataLoader(va, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                                      pin_memory=True)
        models[cue] = SpatialSoundLocalizationModel(n_classes=N_CLASSES, in_channels=4)
        ckpt = CHECKPOINT_DIR / f"best_{cue}_model.pth"
        if a.resume and ckpt.exists():
            state = torch.load(ckpt, map_location="cpu")
            models[cue].load_state_dict(state["model_state_dict"])
            print(f"Loaded {cue} checkpoint from {ckpt} (val_acc: {state.get('val_acc', 0):.2f}%)")

    print(f"\nParameters per model: {sum(p.numel() for p in models['sp'].parameters()):,}")
    print(f"Device: {device}")
    for cue, (m, _) in CUES.items():
        print(f"  model_{cue:<5} ← {MATCHERS[m][0]:<20} ({CUE_NAMES[cue]})")
    print(f"Checkpoints → {CHECKPOINT_DIR}\n")
    train_models(models, train_loaders, val_loaders, {cue: p for cue, (_, p) in CUES.items()}, num_epochs=a.epochs,
                 lambda1=a.lambda1, lambda2=a.lambda2, device=device, save_dir=CHECKPOINT_DIR)


if __name__ == "__main__":
    main()
