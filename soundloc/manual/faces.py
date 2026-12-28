"""Who on screen is talking, and which voice is it?

Faces are found with YuNet (OpenCV) and followed; Light-ASD (github.com/Junhua-Liao/Light-ASD) scores each face, 25
times a second, on whether it is talking. Each face is judged by itself, so two people can talk at once, and chatter
from people nobody can see does not rule anyone out. In our check the score followed the lips far more than the sound:
someone who mouths or chews while a voice off screen talks can still pass.
Voices: Resemblyzer turns 3.2 s of speech into a voice print. Prints that are alike, over all clips of a video, are one
voice. How often a voice is heard while a visible face is talking tells the people on screen from the one filming."""
import os
import sys

import numpy as np

FPS = 25                 # what Light-ASD was trained on
MIN_FACE = 24            # px: smaller faces have no readable lips
GAP, MIN_LEN = 10, 13    # frames: detections missed in a row that are bridged; shortest face track
CUT = 0.5                # histogram correlation between frames below this = the video cuts to another shot
WIN, STEP = 3.2, 0.8     # s, voice prints
SAME_VOICE = 0.7         # cosine similarity (average linkage) from which two groups of prints are one voice


def read_video(path, detector):
    """Grey frames at 25 per second, faces per frame [(x0, y0, x1, y1)], and the frames where a new shot starts."""
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    grey, faces, cuts, det, last, i = [], [], set(), None, None, 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        t = i / fps
        i += 1
        if len(grey) > t * FPS + 1e-6:
            continue
        if det is None:
            det = cv2.FaceDetectorYN.create(detector, "", (im.shape[1], im.shape[0]), 0.7, 0.3, 200)
        found = det.detect(im)[1]
        boxes = [] if found is None else [(f[0], f[1], f[0] + f[2], f[1] + f[3]) for f in found.astype(float)
                                          if min(f[2], f[3]) >= MIN_FACE]
        h = cv2.calcHist([cv2.resize(im, (160, 90))], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        if last is not None and cv2.compareHist(last, h, cv2.HISTCMP_CORREL) < CUT:
            cuts.add(len(grey))
        last = h
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        while len(grey) <= t * FPS + 1e-6:  # a slow video repeats frames
            grey.append(g)
            faces.append(boxes)
    cap.release()
    return grey, faces, cuts


def _iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def follow_faces(faces, cuts):
    """[(first frame, boxes (n, 4))]: each face followed by box overlap, gaps filled in, never across a cut."""
    live, out = [], []
    for k, boxes in enumerate(faces):
        if k in cuts:
            out, live = out + live, []
        pairs = sorted(((_iou(t[-1][1], b), i, j) for i, t in enumerate(live) for j, b in enumerate(boxes)), reverse=True)
        ti, bj = set(), set()
        for v, i, j in pairs:
            if v >= 0.3 and i not in ti and j not in bj:
                live[i].append((k, boxes[j]))
                ti.add(i)
                bj.add(j)
        live += [[(k, b)] for j, b in enumerate(boxes) if j not in bj]
        out += [t for t in live if k - t[-1][0] > GAP]
        live = [t for t in live if k - t[-1][0] <= GAP]
    res = []
    for t in out + live:
        f = np.array([k for k, _ in t])
        if f[-1] - f[0] + 1 < MIN_LEN:
            continue
        b, every = np.array([b for _, b in t], float), np.arange(f[0], f[-1] + 1)
        res.append((int(f[0]), np.stack([np.interp(every, f, b[:, c]) for c in range(4)], 1)))
    return res


def crops(grey, first, boxes):
    """The 112 x 112 mouth-and-face crops Light-ASD expects (its own Columbia_test.crop_video, in one step)."""
    import cv2
    from scipy.signal import medfilt
    n = min(13, len(boxes) - (len(boxes) + 1) % 2)
    s = medfilt(np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) / 2, n)
    x, y = medfilt((boxes[:, 0] + boxes[:, 2]) / 2, n), medfilt((boxes[:, 1] + boxes[:, 3]) / 2, n)
    out = []
    for i in range(len(boxes)):
        side = 2 * s[i] * 1.4                          # their crop: 1.4 x the box, from its top edge down
        x0, y0 = x[i] - side / 2, y[i] - s[i]
        k = 224 / side
        m = np.array([[k, 0, 56 - 56 - k * x0 - 56], [0, k, -k * y0 - 56]])  # then the middle half of 224 px
        out.append(cv2.warpAffine(grey[first + i], m, (112, 112), flags=cv2.INTER_AREA, borderValue=110))
    return np.stack(out)


class Lips:
    def __init__(self, repo, device="auto"):
        import torch
        weights = os.path.join(repo, "weight", "finetuning_TalkSet.model")
        if not os.path.exists(weights):
            sys.exit(f"[faces] {weights} not found: git clone https://github.com/Junhua-Liao/Light-ASD, then --asd <it>")
        sys.path.insert(0, os.path.abspath(repo))
        try:
            from model.Model import ASD_Model
        finally:
            sys.path.pop(0)
        self.dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        w = {k.replace("module.", ""): v for k, v in torch.load(weights, map_location="cpu", weights_only=True).items()}
        self.net, self.fc = ASD_Model(), torch.nn.Linear(128, 2)
        self.net.load_state_dict({k[6:]: v for k, v in w.items() if k.startswith("model.")})
        self.fc.load_state_dict({k[len("lossAV.FC."):]: v for k, v in w.items() if k.startswith("lossAV.FC.")})
        self.net.to(self.dev).eval()
        self.fc.to(self.dev).eval()

    def score(self, face, mono16, first):
        """Talking score per frame, the mean over windows of 2, 4 and 6 s. mono16: the clip's sound, 16 kHz."""
        import python_speech_features as psf
        import torch
        n = len(face)
        a = mono16[int(first / FPS * 16000):int((first + n) / FPS * 16000)]
        a = np.pad(a, (0, max(0, int((n / FPS + 0.05) * 16000) - len(a))))
        m = psf.mfcc(a * 32768, 16000, numcep=13, winlen=0.025, winstep=0.010)[:4 * n]
        m = np.pad(m, ((0, 4 * n - len(m)), (0, 0)), mode="edge")
        runs = []
        with torch.no_grad():
            for d in (2, 4, 6):
                out, edges = [], list(range(0, n, d * FPS)) + [n]
                if len(edges) > 2 and edges[-1] - edges[-2] < FPS:  # no window under 1 s
                    del edges[-2]
                for i, j in zip(edges, edges[1:]):
                    A = torch.from_numpy(m[4 * i:4 * j].astype(np.float32))[None].to(self.dev)
                    V = torch.from_numpy(face[i:j].astype(np.float32))[None].to(self.dev)
                    z = self.net.forward_audio_visual_backend(self.net.forward_audio_frontend(A),
                                                              self.net.forward_visual_frontend(V))
                    out.append(self.fc(z)[:, 1].cpu().numpy())
                runs.append(np.concatenate(out))
        return np.convolve(np.pad(np.mean(runs, 0), 2, mode="edge"), np.ones(5) / 5, "valid")


def spans(on, gap, least):
    """[(i, j)) runs of True, gaps up to `gap` bridged, at least `least` long."""
    k = np.flatnonzero(on)
    if not len(k):
        return []
    parts = np.split(k, np.flatnonzero(np.diff(k) > gap + 1) + 1)
    return [(int(p[0]), int(p[-1]) + 1) for p in parts if p[-1] + 1 - p[0] >= least]


# ---------- voices ----------

class Voices:
    def __init__(self, device="auto"):
        import torch
        from resemblyzer import VoiceEncoder
        from silero_vad import load_silero_vad
        self.enc = VoiceEncoder("cpu" if device == "auto" and not torch.cuda.is_available() else
                                "cuda" if device == "auto" else device, verbose=False)
        self.vad = load_silero_vad()

    def speech(self, mono16):
        """Per sample: is anyone talking (Silero VAD)?"""
        import torch
        from silero_vad import get_speech_timestamps
        talk = np.zeros(len(mono16), bool)
        for s in get_speech_timestamps(torch.from_numpy(mono16.astype(np.float32)), self.vad, sampling_rate=16000):
            talk[s["start"]:s["end"]] = True
        return talk

    def prints(self, mono16, talk):
        """[(t0, voice print)] every 0.8 s, where at least half of the 3.2 s is speech."""
        out, n = [], int(WIN * 16000)
        for i in range(0, max(0, len(mono16) - n) + 1, int(STEP * 16000)):
            w = mono16[i:i + n].astype(np.float32)
            rms = float(np.sqrt(np.mean(w ** 2)))
            if talk[i:i + n].mean() >= 0.5 and rms > 1e-5:
                out.append((i / 16000, self.enc.embed_utterance(np.clip(w * 0.03 / rms, -1, 1))))  # its own -30 dBFS
        return out


def group_voices(emb):
    """Voice number per print."""
    if len(emb) < 2:
        return np.ones(len(emb), int)
    from scipy.cluster.hierarchy import fcluster, linkage
    return fcluster(linkage(np.stack(emb), "average", metric="cosine"), 1 - SAME_VOICE, "distance")
