"""DOA LABELLER: turn found clips into supervised (audio, video, direction) examples, in four steps.

  1. sound   (audio.py)  find the loudest spike, then follow that same sound backwards and forwards while it stays
                         above the background, however quiet it gets: that span is the trim
  2. vision  (vision.py) track every object YOLO can see in the clip
  3. match   (match.py)  pick the tracked object that made the sound: a class that can make it (AudioSet tags ->
                         COCO classes), on the same side as the sound, getting bigger as it gets louder, on screen
                         for much of the trim
  4. label   (export.py) the matched object's direction from the camera (pinhole model, horizontal FOV) is taken as
                         the sound's direction of arrival; the trim's audio, video and per-100 ms DOA are saved
                         separately

Directions follow the DCASE SELD convention: azimuth 0 = straight ahead, positive = left, elevation positive = up.
"""