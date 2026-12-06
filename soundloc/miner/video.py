"""Vision half of the miner, on the low-fps proxy: camera ego-motion (ORB + RANSAC affine), residual motion of things
that move independently, and head yaw (from the video, or the gyro when it agrees with the video)."""
import math
import os

import numpy as np

from .common import EPS, rolling_pct

N_COLUMNS = 32  # residual motion is measured in this many vertical strips


def video_pass(proxy, args):
    import cv2
    cap = cv2.VideoCapture(proxy)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    orb = cv2.ORB_create(1500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    prev = prev_kp = prev_des = None
    rows, cols = [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.GaussianBlur(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        H, W = g.shape
        roi = np.ones_like(g, np.uint8)
        if args.ignore_bottom > 0:
            roi[int(H * (1 - args.ignore_bottom)):] = 0
        if args.ignore_top > 0:
            roi[:int(H * args.ignore_top)] = 0
        kp, des = orb.detectAndCompute(g, roi)
        tx = ty = rot = 0.0
        scale, inl, colv = 1.0, 0.0, np.zeros(N_COLUMNS)
        if prev is not None and des is not None and prev_des is not None and len(kp) > 20:
            m = bf.match(prev_des, des)
            if len(m) > 20:
                p0 = np.float32([prev_kp[i.queryIdx].pt for i in m])
                p1 = np.float32([kp[i.trainIdx].pt for i in m])
                M, mask = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                if M is not None:
                    tx, ty = float(M[0, 2]), float(M[1, 2])
                    scale = float(math.hypot(M[0, 0], M[1, 0]))
                    rot = float(math.degrees(math.atan2(M[1, 0], M[0, 0])))
                    inl = float(mask.mean())
                    # residual motion on the de-rotated / translated frame
                    wp = cv2.warpAffine(prev, M, (W, H))
                    val = cv2.warpAffine(np.ones_like(prev) * 255, M, (W, H))
                    val = cv2.erode(val, np.ones((9, 9), np.uint8)) > 0
                    d = (cv2.absdiff(g, wp) > args.diff_thr) & val & (roi > 0)
                    colv = d.reshape(H, N_COLUMNS, -1).mean(axis=(0, 2)) if W % N_COLUMNS == 0 else np.array(
                        [d[:, int(i * W / N_COLUMNS):int((i + 1) * W / N_COLUMNS)].mean() for i in range(N_COLUMNS)])
        rows.append((tx, ty, rot, scale, inl))
        cols.append(colv)
        prev, prev_kp, prev_des = g, kp, des
    cap.release()
    rows = np.array(rows) if rows else np.zeros((0, 5))
    cols = np.array(cols) if cols else np.zeros((0, N_COLUMNS))
    n = len(rows)
    t = (np.arange(n) + 0.5) / fps
    W = int(cv2.VideoCapture(proxy).get(cv2.CAP_PROP_FRAME_WIDTH))
    yaw_rate = -rows[:, 0] * (args.hfov / max(W, 1)) * fps  # deg/s, + = turning right
    exc = np.clip(cols - (rolling_pct(cols, int(10 * fps) | 1, 30) if n else cols), 0, None)
    centers = (np.arange(N_COLUMNS) + 0.5) / N_COLUMNS * 2 - 1
    mass = exc.sum(1)
    x = np.where(mass > args.vis_min_mass, (exc * centers).sum(1) / (mass + EPS), np.nan)
    return dict(t=t, fps=fps, tx=rows[:, 0] if n else rows, inlier=rows[:, 4] if n else rows,
                yaw_rate=yaw_rate, motion_mass=mass, x=x, width=W)


def gyro_yaw(workdir, V):
    """Gyro yaw rate on the video timeline: the gyro axis that best correlates with the video yaw (sign-fixed)."""
    p = os.path.join(workdir, "gyro.npz")
    if not os.path.exists(p) or len(V["t"]) < 20:
        return None
    z = np.load(p)
    gt, g = z["t"], np.degrees(z["gyro"])
    gi = np.stack([np.interp(V["t"], gt, g[:, a]) for a in range(3)], 1)
    vy = V["yaw_rate"]
    ok = np.isfinite(vy) & (V["inlier"] > 0.3)
    cs = [np.corrcoef(gi[ok, a], vy[ok])[0, 1] if ok.sum() > 20 else 0 for a in range(3)]
    a = int(np.nanargmax(np.abs(cs)))
    return dict(axis=a, corr=float(cs[a]), yaw_rate=gi[:, a] * np.sign(cs[a]), reliable=bool(abs(cs[a]) > 0.3))
