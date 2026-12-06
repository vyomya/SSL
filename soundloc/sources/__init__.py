"""One module per data source. Each says what it collects, how it labels it, and what it writes.

  vggsound    10 s YouTube clips from the VGGSound CSV          -> window labeller -> training manifests
  gopro       a helmet-camera ride (GoPro Hero 7)                -> event miner (+ window inspection report)
  multivent   MultiVENT-Raw shards streamed from Hugging Face    -> census: stereo audit + event miner per chunk
  youtube     any YouTube links / playlists / searches           -> census: audio-only stereo screen, then mining
"""
