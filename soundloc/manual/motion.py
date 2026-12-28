"""Which object moves at the moments a quiet sound is heard? For grass rustling under a dog, steps, a gate.

No loud spike is needed. For each tracked object, how much it moves inside its box, the camera's own movement taken
off, is compared over the clip with the sound's level in eight frequency bands (the sound may come up to 0.24 s late).
Any two curves agree a little by luck, so the same sound is also shifted in time against the object about 100 ways:
only an object that fits the true timing better than 95 % of those counts. What moves with the camera (wind, handling
noise, the camera person's steps) is left out when the camera's movement explains the sound better than the object."""
from collections import Counter

import numpy as np
from scipy.signal import stft

HZ = 12.5                         # curves per second: every other frame of 25
BANDS = np.geomspace(250, 16000, 9)
LAGS = (0, 1, 2, 3)               # frames of 1 / HZ the sound may come after the movement
MIN_SEEN = 25                     # frames (2 s) an object must be on screen
MIN_R, MAX_P, LEAD = 0.4, 0.05, 0.1
SHARE_DB, BURST_DB = 10, 6         # only_one: how far below the mix a real sound may be; how far a burst must stand out
VEHICLES = {"car", "truck", "bus", "motorcycle", "train", "airplane", "boat", "bicycle"}
BREAK = 1.5                       # s an object may be lost and still be the same one
ANIMALS = {"dog", "cat", "sheep", "cow", "horse", "bear"}  # YOLO mixes these up on a moving dog


def flows(grey):
    """Per step of 1 / HZ: the camera-corrected flow size (small image, px), the camera's movement, and the scale."""
    import cv2
    k = 320 / grey[0].shape[1]
    small = [cv2.resize(g, (320, max(2, round(g.shape[0] * k))), interpolation=cv2.INTER_AREA) for g in grey[::2]]
    yy, xx = np.mgrid[0:small[0].shape[0], 0:320].astype(np.float32)
    pts = np.stack([xx[::12, ::12].ravel(), yy[::12, ::12].ravel()], 1)
    size, cam = [np.zeros(small[0].shape, np.float32)], [0.0]
    for a, b in zip(small, small[1:]):
        f = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 13, 2, 5, 1.1, 0)
        s = f[::12, ::12].reshape(-1, 2)
        m, _ = cv2.estimateAffinePartial2D(pts, pts + s, ransacReprojThreshold=0.7)
        if m is None:
            m = np.array([[1, 0, np.median(s[:, 0])], [0, 1, np.median(s[:, 1])]])
        gx, gy = m[0, 0] * xx + m[0, 1] * yy + m[0, 2] - xx, m[1, 0] * xx + m[1, 1] * yy + m[1, 2] - yy
        size.append(np.hypot(f[..., 0] - gx, f[..., 1] - gy))
        cam.append(float(np.hypot(gx, gy).mean()))
    return size, np.array(cam), k


def moving(size, k, track):
    """How much a track moves per step, in box heights per second (nan where it is not on screen)."""
    out = np.full(len(size), np.nan)
    if not len(track["t"]):
        return out
    for i, s in enumerate(size):
        j = int(np.argmin(np.abs(track["t"] - i / HZ)))
        if abs(track["t"][j] - i / HZ) > 0.1:
            continue
        x0, y0, x1, y1 = (track["box"][j] * k).round().astype(int)
        p = s[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        if p.size >= 30:
            out[i] = np.percentile(p, 75) * HZ / max(1, y1 - y0)
    return out


def levels(x, sr, n):
    """(bands, n) dB over each band's own background, 0 to 25."""
    f, t, z = stft(x.mean(1), sr, nperseg=2048, noverlap=1536)
    p, at = np.abs(z) ** 2, np.minimum((t * HZ).round().astype(int), n - 1)
    out = np.zeros((len(BANDS) - 1, n))
    for b, (lo, hi) in enumerate(zip(BANDS, BANDS[1:])):
        e = p[(f >= lo) & (f < hi)].sum(0) + 1e-13
        v = np.bincount(at, e, n) / np.maximum(np.bincount(at, minlength=n), 1)
        v = 10 * np.log10(np.convolve(np.pad(v, 1, mode="edge"), [0.25, 0.5, 0.25], "valid"))
        out[b] = np.clip(v - np.percentile(v, 30), 0, 25)
    return out


def _z(a):
    a = a - a.mean(-1, keepdims=True)
    s = np.sqrt((a ** 2).sum(-1, keepdims=True))
    return np.where(s > 1e-6, a / np.maximum(s, 1e-6), 0)


def fit(curve, lev):
    """(best correlation, band, lag, p): over bands and lags, against the same sound shifted in time."""
    seen = np.flatnonzero(np.isfinite(curve))
    if len(seen) < MIN_SEEN:
        return None
    n, m = lev.shape[1], _z(np.sqrt(np.maximum(curve[seen], 0)))
    r = np.stack([_z(lev[:, (seen + s) % n]) @ m for s in range(n)], 1)     # (bands, every circular shift)
    true = r[:, list(LAGS)]
    b, g = np.unravel_index(np.argmax(true), true.shape)
    away = int(HZ)                                                          # shifts of at least 1 s
    null = [r[:, [(s + q) % n for q in LAGS]].max() for s in range(away, n - away)]
    return float(true[b, g]), int(b), int(LAGS[g]), float((1 + np.sum(np.array(null) >= true[b, g])) / (1 + len(null)))


def join(tracks):
    """[dict(ids, cls, t, box, own)]: pieces of one object put together. The tracker often loses a running animal and
    finds it again under a new number, or as a sheep instead of a dog; left apart, the pieces compete with each other."""
    from .faces import _iou
    out = []
    for tid, tr in sorted(((k, v) for k, v in tracks.items() if len(v["t"])), key=lambda r: r[1]["t"][0]):
        kind = "animal" if tr["cls"] in ANIMALS else tr["cls"]
        best = None
        for o in out:
            if o["kind"] != kind:
                continue
            if not _apart(o, tr):
                best = o
                break
            gap = tr["t"][0] - o["t"][-1]
            a, b = o["box"][-1], tr["box"][0]
            far = np.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]) / 2
            size = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
            if 0 < gap <= BREAK and far <= (1 + gap) * size and max(a[3] - a[1], b[3] - b[1]) <= 2.5 * min(a[3] - a[1], b[3] - b[1]):
                best = o
        if best is None:
            out.append(dict(kind=kind, ids=[tid], cls=Counter({tr["cls"]: len(tr["t"])}), t=tr["t"], box=tr["box"],
                            own=np.full(len(tr["t"]), tid)))
            continue
        t = np.concatenate([best["t"], tr["t"]])
        at = np.argsort(t, kind="stable")
        best.update(ids=best["ids"] + [tid], t=t[at], box=np.concatenate([best["box"], tr["box"]])[at],
                    own=np.concatenate([best["own"], np.full(len(tr["t"]), tid)])[at])
        best["cls"][tr["cls"]] += len(tr["t"])
    return out


def match(grey, sounds, sr, tracks):
    """sounds: [(name, (n, 2) audio)], the clip's mix first, then separated sounds, each heard in all bands; luck is
    judged over all of them together. Returns (labels: dict(track_id, cls, t0, t1, r, p, sound, band_hz), one per burst;
    why: what was measured for each object, and the reason when there is no label)."""
    from .faces import spans
    if len(grey) < 2 * MIN_SEEN or not tracks:
        return [], dict(reason="clip too short or no objects", objects=[])
    size, cam, k = flows(grey)
    n = len(size)
    lev = np.concatenate([levels(x, sr, n) for _, x in sounds])
    where = lambda b: (sounds[b // (len(BANDS) - 1)][0], b % (len(BANDS) - 1))
    objs = join(tracks)
    for o in objs:
        o["curve"] = moving(size, k, o)
        o["fit"] = fit(o["curve"], lev)
    why = dict(objects=[dict(ids=[int(q) for q in o["ids"]], cls=o["cls"].most_common(1)[0][0],
                             seen_s=round(float(np.isfinite(o["curve"]).sum() / HZ), 1),
                             **(dict(r=round(o["fit"][0], 2), p=round(o["fit"][3], 3), sound=where(o["fit"][1])[0])
                                if o["fit"] else {})) for o in objs])
    ok = sorted((o for o in objs if o["fit"] and o["fit"][0] >= MIN_R and o["fit"][3] <= MAX_P), key=lambda o: -o["fit"][0])
    if not ok:
        return [], dict(why, reason="no object fits the sound better than luck")
    o = ok[0]
    r, b, lag, p = o["fit"]
    rest = []
    for q in objs:  # a rival only counts while both are in view
        both = np.where(np.isfinite(o["curve"]), q["curve"], np.nan)
        f = fit(both, lev[b:b + 1]) if q is not o else None
        rest += [f[0]] if f else []
    camera = fit(np.where(np.isfinite(o["curve"]), cam, np.nan), lev[b:b + 1])
    if r - max(rest, default=0) < LEAD:
        return [], dict(why, reason="two objects fit the sound about equally")
    if camera and camera[3] <= MAX_P and camera[0] >= r:
        return [], dict(why, reason="the camera's movement fits the sound better")
    mv, sound = np.nan_to_num(o["curve"]), np.roll(lev[b], -lag)
    if lag:
        sound[-lag:] = 0
    seen = np.isfinite(o["curve"])
    on = seen & (sound >= max(1.5, min(3.0, float(np.median(sound[seen]))))) & (mv > np.nanmedian(o["curve"]))
    name, band = where(b)
    out = []
    for i, j in spans(on, 4, 3):
        own = o["own"][(o["t"] >= i / HZ - 0.1) & (o["t"] <= j / HZ + 0.1)]
        if len(own):
            tid = int(Counter(own.tolist()).most_common(1)[0][0])
            out.append(dict(track_id=tid, cls=tracks[tid]["cls"], t0=round(i / HZ, 2), t1=round(min(j + lag, n) / HZ, 2),
                            r=round(r, 3), p=round(p, 3), sound=name, band_hz=[int(BANDS[band]), int(BANDS[band + 1])]))
    return out, dict(why, reason="" if out else "the sound never stands out while the object moves")


def in_view(o, n):
    """Per step of 1 / HZ: is this joined object on screen?"""
    at = np.arange(n) / HZ
    j = np.clip(np.searchsorted(o["t"], at), 1, max(1, len(o["t"]) - 1))
    near = np.minimum(np.abs(o["t"][np.minimum(j, len(o["t"]) - 1)] - at), np.abs(o["t"][j - 1] - at))
    return near <= 0.12


def loudness(x, sr, n):
    """dB per step of 1 / HZ, 250 Hz to 16 kHz."""
    f, t, z = stft(x.mean(1), sr, nperseg=2048, noverlap=1536)
    p = (np.abs(z[(f >= BANDS[0]) & (f < BANDS[-1])]) ** 2).sum(0)
    at = np.minimum((t * HZ).round().astype(int), n - 1)
    return 10 * np.log10(np.bincount(at, p, n) / np.maximum(np.bincount(at, minlength=n), 1) + 1e-13)


def only_one(mix, sounds, sr, tracks, seconds, named):
    """An animal sound with one animal in view needs no movement to match: labels while both last.
    named: sounds separated by an animal prompt (panting, barking, paws). Otherwise the leftover sound, where only
    bursts well above its own background count, and only with no vehicle in view."""
    from .faces import spans
    n = int(seconds * HZ)
    objs = join(tracks)
    pets = [o for o in objs if o["kind"] == "animal" and len(o["t"]) > 1]
    if not pets or n < 5:
        return []
    see = np.stack([in_view(o, n) for o in pets])
    alone = see.sum(0) == 1
    if not named:
        for o in objs:
            if o["kind"] in VEHICLES and len(o["t"]) > 1:
                alone &= ~in_view(o, n)
    whole, out = loudness(mix, sr, n), []
    for name, x in sounds:
        lv = loudness(x, sr, n)
        real = lv >= whole - SHARE_DB       # a sound that is not there comes back as a faint leak of the rest
        on = real & (lv >= lv.max() - 20) if named else real & (lv >= np.percentile(lv, 30) + BURST_DB)
        for i, j in spans(on & alone & (lv > -80), 5, 4):
            o = pets[int(np.argmax(see[:, i:j].sum(1)))]
            own = o["own"][(o["t"] >= i / HZ - 0.1) & (o["t"] <= j / HZ + 0.1)]
            if len(own):
                tid = int(Counter(own.tolist()).most_common(1)[0][0])
                out.append(dict(track_id=tid, cls=tracks[tid]["cls"], t0=round(i / HZ, 2), t1=round(j / HZ, 2), sound=name))
    return out


def _apart(a, b):
    """False when two tracks are the same thing found twice (boxes on each other wherever both exist)."""
    from .faces import _iou
    both = [(i, int(np.argmin(np.abs(b["t"] - t)))) for i, t in enumerate(a["t"][::5] if len(a["t"]) else [])]
    v = [_iou(a["box"][5 * i], b["box"][j]) for i, j in both if abs(b["t"][j] - a["t"][5 * i]) < 0.05] if len(b["t"]) else []
    return not v or np.median(v) < 0.5
