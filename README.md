# SSL — audio-visual sound source localization

Code to collect stereo audio + video from several sources, label it with free (vision- and signal-derived)
supervision, and train a model that localizes sound from stereo audio alone.

```
soundloc/
  sources/        one module per data source  ← start here
    vggsound.py     VGGSound clips          → window labeller → training manifests
    gopro.py        helmet GoPro ride       → event miner (+ window inspection report)
    multivent.py    MultiVENT-Raw shards    → census
    youtube.py      any YouTube links       → census
  windows.py      the WINDOW LABELLER and its shortlist rule
  miner/          the EVENT MINER
  census/         runs the event miner over many chunks with a resumable ledger
  train/          dataset, model, training loop
  config.py  media.py  persist.py  stereo.py  iid.py  matching.py  motion.py  semantic.py  inspect.py  plotting.py
scripts/          audit_stereo.py  label_distribution.py  inspect_checkpoint.py
```

## Two ways to label footage

| | window labeller (`windows.py`) | event miner (`miner/`) |
|---|---|---|
| unit | every 5 s window, stride 2 s | sound events found in the audio |
| audio | IID per second → dominant side (raw, or ignoring the vehicle's own noise) | ILD + TDOA trajectories of coherent, above-background sound |
| vision | LoFTR / SuperGlue matches → RANSAC → camera motion (background) and object motion (foreground) | ORB ego-motion on a low-fps proxy → residual motion of independently moving things; optional YOLO track of a class that can make the sound (PANNs tags) |
| decision | `shortlist_decision`: audio side agrees with what moved | categories A / B / B2 / C / R |
| output | `result.json` per window + `index*.json` manifests → **training** | `candidates.csv`, clips, reports → **mining / spot checks** |

## The sources

Every source module starts with a docstring saying what it collects, how it is labelled and what it writes;
`python -m soundloc.sources.<name> -h` prints it.

**VGGSound** — 10 s YouTube clips from `data/vggsound.csv`.
```bash
python -m soundloc.sources.vggsound download --limit 100     # → $SSL_DATA_ROOT/video, audio
python -m soundloc.sources.vggsound label                    # → processed/, shortlisted/index.json, index_loftr.json
python -m soundloc.sources.vggsound label --recompute-motion # after changing motion.py: re-read saved matches
```

**GoPro** — helmet-mounted Hero 7 on a motorbike (stereo mics, GPMF gyro). The bike's own engine and wind move with
the camera and carry no direction; both tools ignore them.
```bash
python -m soundloc.sources.gopro mine GX010123.MP4 GX020123.MP4 -o out/ride1                 # chapters are joined
python -m soundloc.sources.gopro mine ride.mp4 -o out/ride1 --tagger panns --yolo yolo11n.pt --require-match
python -m soundloc.sources.gopro inspect ride.mp4 -o inspect_ride --matcher both              # window labeller report
```

**MultiVENT-Raw** — unedited event footage streamed shard by shard from Hugging Face; only statistics are kept.
```bash
huggingface-cli login
python -m soundloc.sources.multivent run --work out/mvr --shards 0-99 --jobs 4 --spool-gb 10
python -m soundloc.sources.multivent recut --work out/mvr --top 40        # spot-check clips of the best events
```

**YouTube** — any videos, playlists, channels or `ytsearchN:` searches. Audio-only stereo screen first; only stereo
videos are downloaded and mined.
```bash
python -m soundloc.sources.youtube run --work out/yt --url "ytsearch50:binaural walk 4k" --screen-only
python -m soundloc.sources.youtube run --work out/yt --urls-file candidates.txt --hfov 80
python -m soundloc.sources.youtube recut --work out/yt --top 20
```

Census folders (MultiVENT, YouTube) share the tools in `soundloc.census`:
```bash
python -m soundloc.census report --work out/mvr
python -m soundloc.census merge mvr_full/task_* --out mvr_full/all        # SLURM array tasks → one folder
```

The event miner can also be run directly: `python -m soundloc.miner {ingest,analyze,export,run} … --profile
{gopro,handheld}`.

## Training

```bash
python -m soundloc.train --epochs 100            # reads shortlisted/index.json (sp) + index_loftr.json (loftr)
python -m soundloc.train --resume                # start from checkpoints/best_<cue>_model.pth
python scripts/inspect_checkpoint.py checkpoints/best_sp_model.pth
python scripts/label_distribution.py --cue superglue
python scripts/audit_stereo.py manifest -n 50    # is the shortlisted audio really stereo?
```

## Setup

```bash
git clone --recurse-submodules https://github.com/vyomya/SSL      # SuperGlue lives in third_party/
pip install -r requirements.txt
export SSL_DATA_ROOT=/fs/nexus-scratch/$USER/vgg                    # all large data lives here (see soundloc/config.py)
```
Optional: `pip install panns_inference ultralytics` for the semantic checks (`--tagger panns --yolo …`, census
`--semantic`). Run commands from the repo root.
