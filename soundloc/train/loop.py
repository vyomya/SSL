"""Loss, one epoch, and the training loop over both motion cues (sp = SuperGlue, loftr = LoFTR)."""
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from .dataset import IGNORE

CUE_NAMES = {"sp": "SuperPoint/SuperGlue", "loftr": "LoFTR"}
LOSS_KEYS = ("rotation", "translation", "dominant_side", "total")


def combined_loss(outputs, targets, lambda1=0.9, lambda2=1.0):
    ce = nn.CrossEntropyLoss(ignore_index=IGNORE)
    rot = ce(outputs["relative_rotation"], targets["rotation_direction"])
    trans = ce(outputs["relative_translation"], targets["translation_direction"])
    side = ce(outputs["dominant_side"], targets["dominant_side"])
    total = lambda1 * rot + (1 - lambda1) * trans + lambda2 * side
    return total, {"rotation": rot.item(), "translation": trans.item(), "dominant_side": side.item(),
                   "total": total.item()}


def _targets(batch, prefix, device):
    t = {k: batch[prefix + k].to(device) for k in
         ("rotation_direction", "translation_direction", "rotation_class", "translation_class")}
    t["dominant_side"] = batch["dominant_side"].to(device)
    return t


def run_epoch(model, loader, optimizer, prefix, device, lambda1, lambda2, train=True):
    """One pass of one model over its loader. Returns mean losses and rotation-direction accuracy."""
    model.train() if train else model.eval()
    losses = {k: 0.0 for k in LOSS_KEYS}
    correct = total = n_batches = 0
    for batch in loader:
        iid = [batch[k].to(device).float() for k in ("iid_energy", "mean_iid_db", "abs_mean_iid_db",
                                                      "iid_consistency")]
        targets = _targets(batch, prefix, device)
        with torch.enable_grad() if train else torch.no_grad():
            out = model(batch["spectrogram_t"].to(device), batch["spectrogram_t_prime"].to(device), *iid)
            loss, parts = combined_loss(out, targets, lambda1, lambda2)
        if train:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        for k in LOSS_KEYS:
            losses[k] += parts[k]
        n_batches += 1
        pred = out["relative_rotation"].argmax(1)
        valid = targets["rotation_direction"] != IGNORE
        total += valid.sum().item()
        correct += (pred[valid] == targets["rotation_direction"][valid]).sum().item()
    return {"losses": {k: v / max(n_batches, 1) for k, v in losses.items()}, "acc": 100.0 * correct / max(total, 1)}


def _checkpoint(path, epoch, cue, model, optimizer, val_acc, train_acc, lambda1, lambda2):
    torch.save({"epoch": epoch, "motion_cue": cue, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "val_acc": val_acc, "train_acc": train_acc,
                "lambda1": lambda1, "lambda2": lambda2}, path)


def train_models(models, train_loaders, val_loaders, prefixes, num_epochs=100, lambda1=0.9, lambda2=1.0,
                 device="cuda", save_dir="."):
    """models / loaders / prefixes: dicts keyed by cue name ('sp', 'loftr'). Saves best_<cue>_model.pth whenever the
    validation accuracy improves and final_<cue>_model.pth at the end."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    models = {cue: m.to(device) for cue, m in models.items()}
    opts = {cue: optim.Adam(m.parameters(), lr=1e-4, weight_decay=1e-4) for cue, m in models.items()}
    scheds = {cue: optim.lr_scheduler.CosineAnnealingLR(o, T_max=num_epochs) for cue, o in opts.items()}
    best = {cue: 0.0 for cue in models}
    last = {cue: (0.0, 0.0) for cue in models}  # (train acc, val acc)

    for epoch in range(num_epochs):
        print(f'\n{"=" * 70}\nEpoch [{epoch + 1}/{num_epochs}]\n{"=" * 70}')
        t0 = time.time()
        train = {cue: run_epoch(m, train_loaders[cue], opts[cue], prefixes[cue], device, lambda1, lambda2, True)
                 for cue, m in models.items()}
        val = {cue: run_epoch(m, val_loaders[cue], opts[cue], prefixes[cue], device, lambda1, lambda2, False)
               for cue, m in models.items()}
        print(f"Epoch time: {time.time() - t0:.2f} seconds")
        for cue in models:
            tr, va = train[cue], val[cue]
            last[cue] = (tr["acc"], va["acc"])
            print(f"\n  [{CUE_NAMES.get(cue, cue)}]")
            for name, s in (("Train", tr), ("Val  ", va)):
                l = s["losses"]
                print(f"  {name}  Acc: {s['acc']:.2f}% | Total: {l['total']:.4f} | Rot: {l['rotation']:.4f} | "
                      f"Trans: {l['translation']:.4f} | Side: {l['dominant_side']:.4f}")
            if va["acc"] > best[cue]:
                best[cue] = va["acc"]
                _checkpoint(save_dir / f"best_{cue}_model.pth", epoch, cue, models[cue], opts[cue], va["acc"],
                            tr["acc"], lambda1, lambda2)
                print("###Updated")
            print(f"  *** Best {CUE_NAMES.get(cue, cue)} model saved (val_acc: {best[cue]:.2f}%) ***")
        for s in scheds.values():
            s.step()

    print(f'\n{"=" * 70}')
    for cue, m in models.items():
        path = save_dir / f"final_{cue}_model.pth"
        _checkpoint(path, num_epochs - 1, cue, m, opts[cue], last[cue][1], last[cue][0], lambda1, lambda2)
        print(f"[{CUE_NAMES.get(cue, cue)}] final → {path}")
        print(f"[{CUE_NAMES.get(cue, cue)}] best  → {save_dir}/best_{cue}_model.pth  (val_acc: {best[cue]:.2f}%)")
    return models
