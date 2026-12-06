"""Training on the window labeller's manifests.

Two models with the same architecture are trained side by side, one per motion cue:
  sp      labels from SuperGlue motion   (shortlisted/index.json,       result key visual_motion)
  loftr   labels from LoFTR motion       (shortlisted/index_loftr.json, result key visual_motion_loftr)

  dataset.py   manifest entry -> two consecutive 2.5 s stereo spectrograms + motion labels + IID features
  model.py     ResNet-18 audio encoder + heads
  loop.py      loss, epochs, checkpoints
  python -m soundloc.train [--epochs 100] [--resume]
"""
