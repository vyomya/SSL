"""MANUAL CHECK of the DOA labeller: label a few clips by hand (this sound came from that object) and measure how
often soundloc.label agrees, in three steps.

  1. prepare (prepare.py)  one video (YouTube link or file) -> clips of audio + video; YOLO + ByteTrack once per clip
                           (tracks.json, the same tracks both sides use); the mix split into stems, one per text
                           prompt (separate.py: SAM-Audio, AudioSep or Demucs, run in their own env by sep_worker.py),
                           each stem put back into stereo by applying its time-frequency mask to L and R, so the
                           stem keeps the mix's left/right cues
  2. serve   (server.py)   a small web page (ui.html): play a clip with every box drawn, listen to the mix or any stem
                           in sync with the video, pick the stem you mean, click the box that makes it (or a spot, if
                           the source has no box), mark where it starts and ends; one JSON per clip in manual/
  3. compare (compare.py)  the DOA labeller's steps (audio.follow -> match.score_tracks -> match.pick) on the mix and
                           on the chosen stem, with the same tracks; per manual label: same object?, same side?,
                           azimuth error, time overlap of its trim with the manual span, and the ILD's sign vs the
                           manual azimuth; compare.csv + summary.md

Directions follow the DCASE SELD convention used by soundloc.label: azimuth 0 = straight ahead, + = left.
"""
