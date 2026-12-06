"""Vision side of the window labeller, step 2: matches -> camera motion and object motion.

Per frame pair a RANSAC homography splits the matches:
  inliers   background -> camera motion; points flow OPPOSITE to the camera's world direction
            (points flow right => camera turned left)
  outliers  foreground -> object motion; points flow the SAME way as the object
"""
import cv2
import numpy as np

from .matching import RESIZE, load_matches

MIN_MATCHES = 8          # fewer and no homography is fitted
MIN_SIDE_POINTS = 10     # background / foreground needs this many points to get a direction


def split_background(k0, k1):
    """Inlier mask of the background homography, or None."""
    if len(k0) < MIN_MATCHES:
        return None
    H, mask = cv2.findHomography(k0, k1, method=cv2.RANSAC, ransacReprojThreshold=3.0, confidence=0.999,
                                 maxIters=2000)
    if H is None or mask is None:
        return None
    return mask.ravel().astype(bool)


def pair_motion(k0, k1, conf, matcher):
    inl = split_background(k0, k1)
    if inl is None:
        return None
    out = ~inl
    r = {"matcher": matcher, "total_matches": len(k0), "num_inliers": int(inl.sum()), "num_outliers": int(out.sum()),
         "inlier_ratio": float(inl.mean()), "mean_confidence": float(conf.mean()),
         "camera_world_side": None, "camera_net_flow": None,   # net flow: + = points moved right
         "object_world_side": None, "object_net_flow": None}
    if inl.sum() >= MIN_SIDE_POINTS:
        flow = float(np.average(k1[inl, 0] - k0[inl, 0], weights=conf[inl]))
        r.update(camera_net_flow=flow, camera_world_side="left" if flow > 0 else "right")
    if out.sum() >= MIN_SIDE_POINTS:
        flow = float(np.average(k1[out, 0] - k0[out, 0], weights=conf[out]))
        r.update(object_net_flow=flow, object_world_side="right" if flow > 0 else "left")
    return r


def aggregate_pairs(per_pair, matcher):
    per_pair = [r for r in per_pair if r is not None]
    if not per_pair:
        return None
    tot = sum(r["total_matches"] for r in per_pair)
    inl = sum(r["num_inliers"] for r in per_pair)

    def mean_flow(k):
        v = [r[k] for r in per_pair if r[k] is not None]
        return float(np.mean(v)) if v else None

    cam, obj = mean_flow("camera_net_flow"), mean_flow("object_net_flow")
    return {"matcher": matcher, "num_pairs": len(per_pair), "total_matches": tot, "num_inliers": inl,
            "num_outliers": sum(r["num_outliers"] for r in per_pair), "inlier_ratio": inl / max(tot, 1),
            "mean_confidence": float(np.average([r["mean_confidence"] for r in per_pair],
                                                weights=[r["total_matches"] for r in per_pair])),
            "camera_net_flow": cam, "camera_world_side": None if cam is None else ("left" if cam > 0 else "right"),
            "object_net_flow": obj, "object_world_side": None if obj is None else ("right" if obj > 0 else "left")}


def analyze_motion(matches_dir, kind):
    """Window motion summary from all frame pairs. kind: 'superglue' or 'loftr'."""
    per_pair = [pair_motion(k0, k1, c, kind) for k0, k1, c in load_matches(matches_dir, kind) if len(k0)]
    return aggregate_pairs(per_pair, kind)


def foreground_track(matches_dir, kind):
    """Per pair: mean foreground x in [-1, 1] (-1 = left edge) and (background, foreground) points for drawing."""
    xs, pts = [], []
    for k0, k1, _ in load_matches(matches_dir, kind):
        inl = split_background(k0, k1)
        if inl is None:
            xs.append(np.nan); pts.append(None)
            continue
        out = ~inl
        xs.append(float(k1[out, 0].mean() / RESIZE[0] * 2 - 1) if out.sum() >= MIN_SIDE_POINTS else np.nan)
        pts.append((k1[inl], k1[out]))
    return xs, pts
