"""What is making the sound, and can we see it? PANNs (AudioSet tags) + YOLO (COCO boxes), shared by the event miner
(per event) and the census (chunk-level music gate). Both models are optional installs:
  pip install panns_inference torch ultralytics
"""
import math
import threading

import numpy as np

PANNS_SR = 32000

# Top AudioSet tag in this set -> the event is rejected as nuisance.
NUISANCE = {"Wind", "Wind noise (microphone)", "Rustle", "Rustling leaves", "Bicycle", "Bird",
            "Bird vocalization, bird call, bird song", "Chirp, tweet", "Insect", "Cricket",
            "Silence", "Outside, rural or natural", "Noise", "Environmental noise", "Static",
            "Mechanisms", "Clicking", "Tick", "Rain", "Water", "Stream", "Breathing",
            "Pink noise", "White noise", "Hum", "Mains hum", "Microphone"}

# Human-voice labels. A visible person on screen is no evidence that the voice is theirs (usually it is the filmer,
# a crowd, or a camera pan moving every box), so by default these can never confirm an event.
SPEECH_LABELS = ["Speech", "Male speech, man speaking", "Female speech, woman speaking", "Child speech, kid speaking",
                 "Conversation", "Narration, monologue", "Babbling", "Shout", "Bellow", "Yell", "Children shouting",
                 "Screaming", "Laughter", "Crowd", "Hubbub, speech noise, speech babble", "Chatter", "Cheering",
                 "Applause", "Clapping", "Chant", "Whistling", "Walk, footsteps", "Run"]

# AudioSet label -> COCO classes YOLO can see producing that sound. A sound whose labels map to nothing (music, wind,
# an unmapped class) can never be visually confirmed under --require-match. COCO has no helicopter: it maps to airplane.
_SOURCE_GROUPS = [
    ({"car", "truck", "bus", "motorcycle"},
     ["Vehicle", "Motor vehicle (road)", "Car", "Car passing by", "Truck", "Bus", "Motorcycle",
      "Traffic noise, roadway noise", "Engine", "Idling", "Accelerating, revving, vroom",
      "Vehicle horn, car horn, honking", "Toot", "Air brake", "Air horn, truck horn", "Reversing beeps",
      "Skidding", "Tire squeal", "Race car, auto racing", "Light engine (high frequency)",
      "Medium engine (mid frequency)", "Heavy engine (low frequency)", "Engine starting",
      "Emergency vehicle", "Siren", "Police car (siren)", "Ambulance (siren)", "Fire engine, fire truck (siren)"]),
    ({"train"}, ["Train", "Rail transport", "Railroad car, train wagon", "Train wheels squealing", "Train horn",
                 "Train whistle", "Subway, metro, underground"]),
    ({"airplane"}, ["Aircraft", "Aircraft engine", "Fixed-wing aircraft, airplane", "Jet engine",
                    "Propeller, airscrew", "Helicopter"]),
    ({"boat"}, ["Boat, Water vehicle", "Motorboat, speedboat", "Ship", "Sailboat, sailing ship",
                "Rowboat, canoe, kayak"]),
    ({"person"}, SPEECH_LABELS),
    ({"dog"}, ["Dog", "Bark", "Yip", "Howl", "Bow-wow", "Growling", "Whimper (dog)"]),
    ({"cat"}, ["Cat", "Meow", "Purr", "Hiss", "Caterwaul"]),
    ({"horse"}, ["Horse", "Clip-clop", "Neigh, whinny"]),
    ({"cow"}, ["Cattle, bovinae", "Moo", "Cowbell"]),
    ({"sheep"}, ["Sheep", "Bleat"]),
]
VISIBLE_SOURCES = {}
for _cls, _labels in _SOURCE_GROUPS:
    for _label in _labels:
        VISIBLE_SOURCES.setdefault(_label, set()).update(_cls)

YOLO_KEEP = {"person", "bicycle", "car", "motorcycle", "bus", "truck", "train", "dog", "horse",
             "bird", "cat", "cow", "sheep", "airplane", "boat"}


# ----------------------------------------------------------------------------- PANNs
_PANNS, _PANNS_LOCK = {}, threading.Lock()


def panns(device="auto"):
    """(model, labels). One shared CNN14 per process (first call downloads ~330 MB to ~/panns_data)."""
    with _PANNS_LOCK:
        if "model" not in _PANNS:
            from panns_inference import AudioTagging, labels
            if device == "auto":
                try:
                    import torch
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except Exception:
                    device = "cpu"
            _PANNS.update(model=AudioTagging(checkpoint_path=None, device=device), labels=list(labels),
                          device=device)
    return _PANNS["model"], _PANNS["labels"]


def panns_device():
    return _PANNS.get("device", "not loaded")


def _to_panns_rate(mono, sr):
    from scipy.signal import resample_poly
    g = math.gcd(PANNS_SR, sr)
    return resample_poly(mono, PANNS_SR // g, sr // g).astype(np.float32)


def _infer(batch):
    model, _ = panns()
    with _PANNS_LOCK:  # one model, possibly one GPU: serialise calls from worker threads
        return model.inference(batch)[0]


def tag_clip(mono, sr):
    """Top-5 [(label, p)] and the full probability vector for one clip."""
    labels = panns()[1]
    p = _infer(_to_panns_rate(mono, sr)[None, :])[0]
    top = np.argsort(p)[::-1][:5]
    return [(labels[i], float(p[i])) for i in top], p


def music_probability(p):
    labels = panns()[1]
    return float(p[labels.index("Music")]) if "Music" in labels else 0.0


def music_fraction(x, sr, music_thr, window_s=10):
    """Tag 10 s windows of a chunk. Returns (fraction of windows with P(Music) >= music_thr, top-3 mean tags)."""
    labels = panns()[1]
    y = _to_panns_rate(x.mean(1), sr)
    W = PANNS_SR * window_s
    wins = np.stack([y[i * W:(i + 1) * W] for i in range(len(y) // W)]) if len(y) >= W else y[None, :]
    probs = np.concatenate([_infer(wins[i:i + 8]) for i in range(0, len(wins), 8)])
    music = float((probs[:, labels.index("Music")] >= music_thr).mean())
    mean = probs.mean(0)
    top = np.argsort(mean)[::-1][:3]
    return music, "; ".join(f"{labels[i]} {mean[i]:.2f}" for i in top)


def visible_sources(top, min_p, exclude_speech=False):
    """COCO classes that could be the visible source of the tagged sound."""
    out = set()
    for label, p in top:
        if p >= min_p and label in VISIBLE_SOURCES:
            if exclude_speech and VISIBLE_SOURCES[label] == {"person"}:
                continue
            out |= VISIBLE_SOURCES[label]
    return out


def format_tags(top):
    """[(label, p)] -> 'Laughter 0.61; Speech 0.30', the form saved in events.csv / spotcheck.csv."""
    return "; ".join(f"{label} {p:.2f}" for label, p in top)


def parse_tags(text):
    """format_tags back to [(label, p)]."""
    out = []
    for part in (text or "").split(";"):
        label, _, p = part.strip().rpartition(" ")
        if label:
            out.append((label, float(p)))
    return out


def is_speech_event(event):
    """True if an events.csv row was (or may have been) confirmed by a person: the matched object was a person, or -
    for events mined before yolo_class was saved - the top sound tag is a human-voice label."""
    if event.get("yolo_class"):
        return event["yolo_class"] == "person"
    top = parse_tags(event.get("tags"))
    return bool(top) and top[0][0] in SPEECH_LABELS


# ----------------------------------------------------------------------------- YOLO
def load_yolo(weights):
    from ultralytics import YOLO
    return YOLO(weights)


def track_largest(model, proxy, t0, t1, fps, targets=None):
    """Track the largest box per frame in [t0, t1). With `targets`, only those classes count and every frame is used
    (short events need >= 5 points for a rank correlation); otherwise every 2nd frame of any YOLO_KEEP class."""
    import cv2
    keep = YOLO_KEEP if targets is None else targets
    if not keep:
        return dict(t=np.array([]), x=np.array([]), cls="", n=0)
    step = 2 if targets is None else 1
    cap = cv2.VideoCapture(proxy)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
    xs, ts, cls = [], [], {}
    for i in range(int((t1 - t0) * fps)):
        ok, fr = cap.read()
        if not ok:
            break
        if i % step:
            continue
        r = model(fr, verbose=False)[0]
        best, area = None, 0
        for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            name = r.names[c]
            if name in keep and (b[2] - b[0]) * (b[3] - b[1]) > area:
                best, area = (b, name), (b[2] - b[0]) * (b[3] - b[1])
        if best:
            b, name = best
            xs.append(((b[0] + b[2]) / 2) / fr.shape[1] * 2 - 1)
            ts.append(t0 + i / fps)
            cls[name] = cls.get(name, 0) + 1
    cap.release()
    return dict(t=np.array(ts), x=np.array(xs), cls=max(cls, key=cls.get) if cls else "", n=len(xs))