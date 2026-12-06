# Cleanup refactor — what moved where, and what changed

Old top-level scripts became one package, `soundloc/`, with one module per data source (`soundloc/sources/`) on top of
a shared core. Shared logic exists once; one-off code is gone. Outputs are unchanged (verification at the end).

## Old file → new home

| old | new | notes |
|---|---|---|
| `config.py` | `soundloc/config.py` | same paths, same `SSL_DATA_ROOT` |
| `pipeline.py` | `soundloc/sources/vggsound.py` (`label`) + `soundloc/windows.py` | window loop in the source; matching → motion → shortlist rule in `windows.py` |
| `utils.py` frames, pairs, SuperGlue, LoFTR | `soundloc/matching.py` | + the ORB matcher that lived in `inspect_video.py`; one `load_matches()` reads match files back for every user |
| `utils.py` RANSAC motion | `soundloc/motion.py` | one `split_background()` shared by motion analysis and the foreground track; SuperGlue and LoFTR analysis are one function |
| `utils.py` IID (raw + ego-suppressed), `load_audio_segment` | `soundloc/iid.py` | both IID variants share `summarize_iid()` (dead zone, consistency, energy) |
| `train.py` | `soundloc/train/` — `dataset.py`, `model.py`, `loop.py`, `__main__.py` | motion → label uses the same `motion_presence()` as the shortlist rule |
| `gopro_mine.py` | `soundloc/miner/` (`ingest`, `audio`, `video`, `classify`, `analyze`, `report`, `__main__`) + `soundloc/sources/gopro.py` (`mine`) | the latest project version (with `--exclude-speech`), split by stage; GoPro camera settings are a `--profile` |
| `multivent_mine.py` | `soundloc/census/` (ledger, per-chunk processing, report / merge / recut) + `soundloc/sources/multivent.py` | the latest project version; everything not MultiVENT-specific moved to `census/` so YouTube reuses it |
| *(new)* YouTube source | `soundloc/sources/youtube.py` | the `youtube` subcommand from the project copy of `multivent_seld_filter.py`, now its own source |
| `scripts/inspect_video.py` | `soundloc/inspect.py`, run as `python -m soundloc.sources.gopro inspect` | its copy of the shortlist rule (`why()`) is gone: `windows.shortlist_decision()` returns the decision *and* the reason |
| `scripts/download_vggsound.py` | `soundloc/sources/vggsound.py` (`download`) | shares the yt-dlp wrapper with the YouTube source |
| `scripts/audit_channels.py` + `scripts/audit_stereo_quality.py` | `scripts/audit_stereo.py files` / `manifest` | one script, the shared stereo audit |
| `scripts/label_distribution.py` | `scripts/label_distribution.py` | `--cue`, shared motion helpers |
| `scripts/inspect_checkpoint.py` | `scripts/inspect_checkpoint.py` | path argument instead of a hard-coded file |
| `scripts/legacy/swap_direction.py` | removed | one-off fix of an old result format |
| `scripts/audit_results.py` | removed | one-off audit of the old → new `result.json` migration (also had a hard-coded path) |
| `scripts/compare_dirs.py` | removed | one-off check of audio vs video folders; `vggsound label` already reports videos without audio |
| `pipeline.py` "CASE 1" old-format migration | removed | one-off migration; see behaviour changes |

New shared modules: `media.py` (every ffmpeg / ffprobe / yt-dlp call, one error type that keeps the full stderr),
`persist.py` (atomic JSON, crash-safe CSV ledgers, CSV number formatting), `stereo.py` (the one stereo audit; there
were four), `semantic.py` (PANNs + YOLO + the sound → visible-object map; the miner and the census each had their
own PANNs loader and the speech label list was written twice), `plotting.py`.

## Old command → new command

| old | new |
|---|---|
| `python scripts/download_vggsound.py` (first 100 rows, hard-coded) | `python -m soundloc.sources.vggsound download --limit 100` |
| `python pipeline.py` | `python -m soundloc.sources.vggsound label` |
| `RECOMPUTE_MOTION = True` in `pipeline.py` | `… label --recompute-motion` |
| `python train.py` | `python -m soundloc.train` (`--epochs`, `--batch-size`, `--resume`, …) |
| `python gopro_mine.py run ride.mp4 -o out` | `python -m soundloc.sources.gopro mine ride.mp4 -o out` |
| `python gopro_mine.py analyze W --hfov 70 --ignore-bottom 0` | `python -m soundloc.miner analyze W --profile handheld` |
| `python scripts/inspect_video.py ride.mp4 -o X` | `python -m soundloc.sources.gopro inspect ride.mp4 -o X` |
| `python multivent_mine.py run …` | `python -m soundloc.sources.multivent run …` |
| `python multivent_mine.py youtube …` | `python -m soundloc.sources.youtube run …` |
| `python multivent_mine.py recut …` | `python -m soundloc.sources.{multivent,youtube} recut …` |
| `python multivent_mine.py report / merge …` | `python -m soundloc.census report / merge …` |

For the SLURM scripts: the census no longer takes `--miner <path>`; it runs `python -m soundloc.miner` itself.

## Behaviour changes (all deliberate)

1. **`train.py` could not run.** Its entry point used `full_dataset_sp` / `full_dataset_loftr`, which were never
   defined (NameError). The datasets are now built from the two manifests.
2. **Training losses were printed as sums.** `n_batches` was never incremented, so the "average" divided by 1. Now
   they are per-batch means. Training itself is unaffected.
3. **Two IID features reached the model as zeros.** The dataset computed `abs_mean_iid_db` and `iid_consistency` but
   did not return them. They are returned now. They only feed `localization_head`, which is still not in the loss,
   so training is unchanged for now. (Adding the localization loss needs a target first — see the `inspect` report's
   foreground-x column.)
4. **Old-format `result.json` migration removed.** A window whose `result.json` lacks the world-space motion fields is
   relabelled from scratch (as an incomplete result already was).
5. **`vggsound download`** skips clips already downloaded, keeps going when a video is unavailable, and `--limit`
   replaces the hard-coded stop at row 100.
6. **One stereo audit everywhere.** `inspect` and `audit_stereo.py manifest` now use the miner's audit
   (side/mid −30 dB, L/R correlation 0.98) instead of their own thresholds. This only changes the wording in those
   reports, not any decision.
7. **H.264 fallback everywhere.** Clip export picks libx264, else libopenh264, else MPEG-4 (previously only
   `inspect_video.py` did; the miner and recut failed on conda-forge ffmpeg builds without libx264).
8. **Census subprocess errors** now read `soundloc.miner analyze: <last stderr line>` instead of
   `gopro_mine.py analyze: …`; the full output still goes to `errors.log`.
9. **recut is per source.** A merged folder holding both MultiVENT and YouTube shards is recut once per source.

## Verified

Old code (this branch's parent + the latest project miner / census / YouTube) and new code were run on the same
inputs: a synthetic scene (camera pan + moving object + matching stereo pan), a synthetic stereo walk, and a dual-mono
stream, with real SuperGlue weights and a fixed stand-in LoFTR checkpoint.

| path | compared | result |
|---|---|---|
| VGGSound label: fresh, rerun, already-processed, `--recompute-motion` | every `result.json`, both manifests | identical |
| GoPro inspect, `--matcher both` and `orb`, `--resume` | `windows.csv`, every `result.json`, manifests | identical |
| event miner, GoPro and hand-held settings | `candidates.csv`, `summary.json`, clips | identical (summary gains `profile`) |
| MultiVENT census (local mirror), merge, recut | `chunk_stats.csv`, `events.csv`, `shards_done.txt`, `spotcheck.csv` | identical (except run time) |
| YouTube (offline yt-dlp stand-in), resume, recut, `--keep-video` recut | logs, `yt_videos.csv`, stats, events, spot-check | identical; clip alignment checked by eye |
| training dataset | 165 tensors / values from 11 items | bit-identical |
| model | parameter names and seeded init | identical (old checkpoints load) |
| `python -m soundloc.train` | 2 epochs end to end | runs, saves checkpoints |
