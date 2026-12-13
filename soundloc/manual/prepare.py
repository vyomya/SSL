"""Step 1: one video -> WORK/clips/<clip>/ with everything the labelling page and the comparison need:
  video.mp4      the clip's video, H.264, no sound (the page plays the sound separately, in sync)
  mix.wav        the clip's audio, stereo 48 kHz (as recorded; a mono source is duplicated and flagged)
  tracks.json    every YOLO + ByteTrack track: class, times (s), boxes (xyxy px); frame size and fps
  stems/         <prompt>.wav from the separator, and <prompt>_stereo.wav: the stem with the mix's L/R cues
  clip.json      times in the source, stereo verdict, camera FOV, classes seen, tags, the stems and their prompts
"""
import json
import os
from collections import Counter

import numpy as np

from .. import media
from ..persist import write_json_atomic
from ..stereo import stereo_audit
from . import separate

SR = 48000


def parse_spans(text):
    """'12-22, 40.5-50' -> [(12.0, 22.0), (40.5, 50.0)]"""
    out = []
    for part in filter(None, (p.strip() for p in (text or "").split(","))):
        a, b = part.split("-")
        out.append((float(a), float(b)))
    return out


def fetch(a):
    """The source video: --video as is, or --url downloaded once to WORK/source.mkv (only --section if given)."""
    if a.video:
        return os.path.abspath(a.video), 0.0
    out = os.path.join(a.work, "source.mkv")
    sec = parse_spans(a.section)[0] if a.section else None
    if not os.path.exists(out):
        extra = ["--download-sections", f"*{sec[0]:.2f}-{sec[1]:.2f}", "--force-keyframes-at-cuts"] if sec else []
        h = a.max_height
        media.ytdlp(["--no-playlist", "-f", f"bv*[height<={h}]+ba/b[height<={h}]/b", "--merge-output-format", "mkv",
                     "--remux-video", "mkv", *extra, "-o", os.path.join(a.work, "source.%(ext)s"), a.url],
                    a.cookies_from_browser, a.ytdlp_args)
    return out, (sec[0] if sec else 0.0)


def clip_spans(a, dur):
    if a.clips:
        return [(max(0.0, t0), min(dur, t1)) for t0, t1 in parse_spans(a.clips) if t1 > t0]
    out, t = [], a.start
    while t + a.clip_len <= dur + 1e-6 and (not a.limit or len(out) < a.limit):
        out.append((t, t + a.clip_len))
        t += a.stride
    return out


def cut(src, t0, t1, d):
    span = ["-ss", f"{t0:.3f}", "-i", src, "-t", f"{t1 - t0:.3f}"]
    media.run(["ffmpeg", "-y", "-v", "error", *span, "-map", "0:v:0", "-an", "-vf",
               "scale=trunc(iw/2)*2:trunc(ih/2)*2", *media.h264_args(20), "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", os.path.join(d, "video.mp4")])
    media.run(["ffmpeg", "-y", "-v", "error", *span, "-map", "0:a:0", "-ac", "2", "-ar", str(SR), "-c:a", "pcm_s16le",
               os.path.join(d, "mix.wav")])


def save_tracks(d, weights, every):
    import cv2
    from ..label.vision import track_objects
    video = os.path.join(d, "video.mp4")
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    tracks, w, h = track_objects(weights, video, every)
    js = dict(width=int(w), height=int(h), fps=float(fps), every=every,
              tracks={str(k): dict(cls=v["cls"], t=[round(float(x), 3) for x in v["t"]],
                                   box=[[round(float(c), 1) for c in b] for b in v["box"]])
                      for k, v in tracks.items()})
    write_json_atomic(os.path.join(d, "tracks.json"), js)
    return js


def load_tracks(d):
    """tracks.json -> ({track_id: dict(cls, t, box)} as soundloc.label.vision makes them, width, height)."""
    with open(os.path.join(d, "tracks.json")) as f:
        js = json.load(f)
    return ({int(k): dict(cls=v["cls"], t=np.array(v["t"], float), box=np.array(v["box"], float).reshape(-1, 4))
             for k, v in js["tracks"].items()}, js["width"], js["height"])


def classes_seen(js):
    """YOLO classes by how many box-frames they fill, most first."""
    c = Counter()
    for v in js["tracks"].values():
        c[v["cls"]] += len(v["t"])
    return [k for k, _ in c.most_common()]


def run(a):
    import soundfile as sf
    os.makedirs(a.work, exist_ok=True)
    src, offset = fetch(a)
    dur = media.duration(src)
    spans = clip_spans(a, dur)
    print(f"[prepare] {src} ({dur:.1f} s): {len(spans)} clips -> {a.work}/clips")
    extra = [p.strip() for p in (a.prompts or "").split(",") if p.strip()]
    todo = []
    for i, (t0, t1) in enumerate(spans):
        cid = f"clip{i:03d}_{int(round((t0 + offset) * 10)):06d}"
        d = os.path.join(a.work, "clips", cid)
        os.makedirs(os.path.join(d, "stems"), exist_ok=True)
        meta_path = os.path.join(d, "clip.json")
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) and not a.redo else {}
        if not meta.get("cut"):
            cut(src, t0, t1, d)
            x, _ = sf.read(os.path.join(d, "mix.wav"), dtype="float32", always_2d=True)
            aud = stereo_audit(x, SR)
            meta = dict(id=cid, source=a.url or os.path.abspath(a.video), source_file=src, start_s=t0 + offset,
                        end_s=t1 + offset, hfov=a.hfov, stereo=aud["verdict"],
                        side_to_mid_db=round(aud.get("side_to_mid_db", float("nan")), 2), cut=True)
            write_json_atomic(meta_path, meta)
        if not os.path.exists(os.path.join(d, "tracks.json")) or a.redo:
            js = save_tracks(d, a.yolo, a.every)
        else:
            js = json.load(open(os.path.join(d, "tracks.json")))
        meta["classes"] = classes_seen(js)
        if a.tagger and "tags" not in meta:
            from ..semantic import tag_clip
            x, _ = sf.read(os.path.join(d, "mix.wav"), dtype="float32", always_2d=True)
            meta["tags"] = [[lab, round(p, 3)] for lab, p in tag_clip(x.mean(1), SR)[0]]
        prompts = separate.clip_prompts(meta["classes"], meta.get("tags", []), extra, a.max_tags)
        meta["prompts"] = prompts
        write_json_atomic(meta_path, meta)
        done = os.path.join(d, "stems", "_sep_done.json")
        if a.separator != "none" and (a.redo or not os.path.exists(done)):
            x, _ = sf.read(os.path.join(d, "mix.wav"), dtype="float32", always_2d=True)
            mono = os.path.join(d, "stems", "_mix_mono.wav")
            sf.write(mono, x.mean(1), SR, subtype="FLOAT")
            todo.append(dict(mix=mono, out_dir=os.path.join(d, "stems"),
                             prompts=[dict(name=p["name"], text=p["text"]) for p in prompts]))
        print(f"  {cid}: {t0 + offset:.1f}-{t1 + offset:.1f} s, {meta['stereo']}, {len(js['tracks'])} tracks "
              f"({', '.join(meta['classes'][:5]) or 'none'}), prompts: {', '.join(p['text'] for p in prompts)}")

    if todo:
        opts = dict(predict_spans=a.predict_spans, reranking_candidates=a.rerank, audiosep_repo=a.audiosep_repo)
        separate.run_worker(todo, a.separator, a.sep_python, a.sep_model, a.sep_device, opts,
                            os.path.join(a.work, "sep_job.json"))
    for i, (t0, t1) in enumerate(spans):
        cid = f"clip{i:03d}_{int(round((t0 + offset) * 10)):06d}"
        restereo_clip(os.path.join(a.work, "clips", cid))
    print(f"[prepare] done. Next: python -m soundloc.manual serve --work {a.work}")


def restereo_clip(d):
    """stems/<name>_stereo.wav for every stem the worker wrote, and the stem list in clip.json."""
    import soundfile as sf
    done = os.path.join(d, "stems", "_sep_done.json")
    meta_path = os.path.join(d, "clip.json")
    meta = json.load(open(meta_path))
    if not os.path.exists(done):
        meta["stems"] = []
        write_json_atomic(meta_path, meta)
        return
    sep = json.load(open(done))
    mix, sr = sf.read(os.path.join(d, "mix.wav"), dtype="float32", always_2d=True)
    why = {p["name"]: p.get("why", "") for p in meta.get("prompts", [])}
    stems = []
    for s in sep["stems"]:
        y, ssr = sf.read(s["path"], dtype="float32", always_2d=True)
        st, share = separate.restereo(mix, sr, y, ssr)
        out = os.path.join(d, "stems", s["name"] + "_stereo.wav")
        sf.write(out, np.clip(st, -1, 1), sr, subtype="PCM_16")
        stems.append(dict(name=s["name"], text=s["text"], why=why.get(s["name"], ""), backend=sep["backend"],
                          file=os.path.relpath(out, d), mask_share=None if share != share else round(share, 3)))
    meta["stems"] = stems
    write_json_atomic(meta_path, meta)
