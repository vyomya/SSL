"""The event miner: find sound events in one video whose stereo image moves, and check them against vision.

Stages (python -m soundloc.miner {ingest,analyze,export,run} ...)
  ingest   ffmpeg only: probe streams, decode audio losslessly (FLAC), extract the GoPro GPMF gyro track if any,
           make a small low-fps proxy video                                                    -> ingest.py
  analyze  1) mono/stereo audit of the audio track                                             -> soundloc.stereo
           2) event detection: energy excess over a rolling (vehicle/road/wind) background, weighted by
              inter-channel coherence (wind and handling noise are incoherent between mics)      -> audio.py
           3) spatial cues per event: per-band ILD and GCC-PHAT TDOA trajectories              -> audio.py
           4) head yaw from the video (and the gyro, axis auto-calibrated)                     -> video.py
           5) ego-motion-compensated residual visual motion -> x trajectory of moving things   -> video.py
           6) optional: AudioSet tags (PANNs) + tracked object of a class that can make the sound (YOLO)
                                                                                               -> soundloc.semantic
           7) audio-visual agreement, ranking and categories A / B / B2 / C / R                -> classify.py
           8) candidates.csv, summary.json, timeline, contact sheets, index.html               -> report.py
  export   cut shortlisted clips from the ORIGINAL file(s): preview mp4 + 24-bit wav           -> report.py

Conventions
  ILD_dB = 10*log10(P_right / P_left)   positive = source on the RIGHT
  x_norm in [-1, 1]                      -1 = left image edge, +1 = right image edge
  yaw                                    positive = head turning RIGHT
  If the camera was mounted upside-down (auto-rotated image), audio L/R may be swapped relative to the image: use
  --swap-lr (the report warns when the AV correlation is systematically negative).
"""
