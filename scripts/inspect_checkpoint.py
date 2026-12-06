"""Print what a training checkpoint holds.   python scripts/inspect_checkpoint.py [path]  (default: best_sp_model.pth)"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soundloc.config import CHECKPOINT_DIR  # noqa: E402

path = Path(sys.argv[1]) if len(sys.argv) > 1 else CHECKPOINT_DIR / "best_sp_model.pth"
ckpt = torch.load(path, map_location="cpu")
print(f"{path}\n  epoch {ckpt['epoch']}, motion cue {ckpt['motion_cue']}")
print(f"  train acc {ckpt['train_acc']:.2f}%, val acc {ckpt['val_acc']:.2f}%")
print(f"  lambda1 {ckpt['lambda1']}, lambda2 {ckpt['lambda2']}")
print(f"  {sum(v.numel() for v in ckpt['model_state_dict'].values()):,} parameters")
