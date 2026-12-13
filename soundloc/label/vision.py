"""Step 2, vision: every object YOLO can see, tracked through the clip, and where each one is as seen from the camera.

Direction from a box uses a pinhole camera with the given horizontal FOV (vertical FOV follows from the frame's
aspect ratio). A wide action-camera lens is closer to fisheye, so angles near the frame edge come out too small; set
--hfov for the channel. A person's sound (voice, laugh) is placed at the head, 12 % down the box; other objects at
the box centre."""
import math
from collections import Counter

import numpy as np

from ..semantic import YOLO_KEEP, load_yolo

HEAD_FRAC = 0.12


def track_objects(weights, video, every=1, conf=0.25):
    """{track_id: dict(cls, t (s), box (n, 4) xyxy px)}, frame width, frame height. A fresh tracker per clip."""
    import cv2
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    model = load_yolo(weights)
    tracks, w, h = {}, 0, 0
    for i, r in enumerate(model.track(video, stream=True, persist=False, vid_stride=every, conf=conf,
                                      tracker="bytetrack.yaml", verbose=False)):
        h, w = r.orig_shape
        if r.boxes.id is None:
            continue
        for b, c, tid in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                             r.boxes.id.cpu().numpy().astype(int)):
            name = r.names[c]
            if name not in YOLO_KEEP:
                continue
            tr = tracks.setdefault(int(tid), dict(cls=Counter(), t=[], box=[]))
            tr["cls"][name] += 1
            tr["t"].append(i * every / fps)
            tr["box"].append(b)
    return {k: dict(cls=v["cls"].most_common(1)[0][0], t=np.array(v["t"]), box=np.array(v["box"]))
            for k, v in tracks.items()}, w, h


def direction(box, cls, w, h, hfov_deg):
    """(azimuth, elevation) in degrees of the sound source in a box: DCASE convention, + = left / up."""
    x0, y0, x1, y1 = box
    u = (x0 + x1) / 2
    v = y0 + HEAD_FRAC * (y1 - y0) if cls == "person" else (y0 + y1) / 2
    th = math.tan(math.radians(hfov_deg) / 2)
    tv = th * h / w
    az = -math.degrees(math.atan((2 * u / w - 1) * th))
    el = math.degrees(math.atan((1 - 2 * v / h) * tv))
    return az, el


def on_hops(track, centres, w, h, hfov_deg, tol=None):
    """Sample a track at the audio hop centres: per hop the nearest box within half a hop (else none).
    Returns visible (bool), azimuth, elevation, box height as a fraction of the frame, boxes (nan where not seen)."""
    n = len(centres)
    if tol is None:
        tol = (centres[1] - centres[0]) / 2 if n > 1 else 0.05
    vis, az, el, size, box = np.zeros(n, bool), np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), \
        np.full((n, 4), np.nan)
    if len(track["t"]) == 0:
        return vis, az, el, size, box
    for i, c in enumerate(centres):
        j = int(np.argmin(np.abs(track["t"] - c)))
        if abs(track["t"][j] - c) <= tol:
            b = track["box"][j]
            vis[i], box[i] = True, b
            az[i], el[i] = direction(b, track["cls"], w, h, hfov_deg)
            size[i] = (b[3] - b[1]) / h
    return vis, az, el, size, box