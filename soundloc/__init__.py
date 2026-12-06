"""soundloc — data collection and training for audio-visual sound source localization.

Layout (see README.md for the full map):
  core        config, media (ffmpeg/ffprobe/yt-dlp), persist (crash-safe json/csv), stereo (stereo audit),
              iid (per-window inter-channel level difference), matching + motion (frame matchers -> camera /
              object motion), windows (the window labeller and its shortlist rule), semantic (PANNs + YOLO)
  miner/      the event miner: finds panning sound events in one video and checks them against vision
  census/     runs the event miner over many chunks with a resumable ledger (shared by MultiVENT + YouTube)
  sources/    one module per data source: vggsound, gopro, multivent, youtube
  train/      dataset, model and training loop
"""
