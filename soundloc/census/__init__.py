"""The census: run the stereo audit and the event miner over many short chunks of footage, keep only statistics.

Built for sources too large to keep on disk. A source (sources/multivent.py, sources/youtube.py) produces chunk
files one at a time; for each chunk the census
  1. probes it (orientation, codecs, channels)                                      chunk.process_chunk
  2. audits the stereo image; only true stereo goes on                              soundloc.stereo
  3. drops chunks that are mostly music (PANNs, --semantic)                         soundloc.semantic
  4. runs the event miner with hand-held camera settings in a subprocess            soundloc.miner
  5. appends one row to chunk_stats.csv and the A/B/B2 events to events.csv, and the chunk file is deleted
The two CSVs are crash-safe and double as the resume ledger (ledger.py). `report`, `merge` and `recut` work on any
census folder (report.py): python -m soundloc.census {report,merge} ...
"""
