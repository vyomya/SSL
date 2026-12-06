"""ingest: the only stage that reads the original video. Writes audio.flac, proxy.mp4, gyro.npz (GoPro) and meta.json
into a work folder that is small enough to copy to a cluster."""
import json
import os
import struct

import numpy as np

from .. import media


def parse_gpmf(buf):
    """Minimal GoPro GPMF KLV walker. Returns gyro samples (N, 3) in rad/s (camera axes as stored)."""
    gyro = []

    def walk(b, ctx):
        i = 0
        while i + 8 <= len(b):
            key = b[i:i + 4]
            if key == b"\x00\x00\x00\x00":
                break
            typ, size = b[i + 4], b[i + 5]
            rep = struct.unpack(">H", b[i + 6:i + 8])[0]
            n = size * rep
            payload = b[i + 8:i + 8 + n]
            if len(payload) < n:
                break
            if typ == 0:  # nested
                walk(payload, {} if key == b"STRM" else ctx)
            elif key == b"SCAL":
                fmt = {ord("s"): ">h", ord("S"): ">H", ord("l"): ">i", ord("L"): ">I", ord("f"): ">f"}.get(typ)
                if fmt:
                    w = struct.calcsize(fmt)
                    ctx["scal"] = np.array([struct.unpack(fmt, payload[k:k + w])[0] for k in range(0, n, w)], float)
            elif key == b"GYRO" and typ == ord("s"):
                v = np.frombuffer(payload, ">i2").astype(float).reshape(rep, -1)
                sc = ctx.get("scal", np.array([1.0]))
                gyro.append((v / (sc if sc.size == v.shape[1] else sc[0]))[:, :3])
            i += 8 + ((n + 3) & ~3)

    walk(buf, {})
    return np.concatenate(gyro) if gyro else np.zeros((0, 3))


def _gyro_track(inputs, probes, durations, out):
    """GPMF gyro of every chapter on one time axis (payloads are ~1 s; linear timing is accurate to a few ms)."""
    gyro_all, t_all, t0 = [], [], 0.0
    for path, pr, d in zip(inputs, probes, durations):
        gs = [s for s in pr["streams"] if s.get("codec_tag_string") == "gpmd"
              or "GoPro MET" in (s.get("tags", {}).get("handler_name") or "")]
        if gs:
            tmp = os.path.join(out, "_gpmf.bin")
            media.run(["ffmpeg", "-y", "-v", "error", "-i", path, "-map", f"0:{gs[0]['index']}", "-c", "copy",
                       "-f", "rawvideo", tmp])
            g = parse_gpmf(open(tmp, "rb").read())
            os.remove(tmp)
            if len(g):
                gyro_all.append(g)
                t_all.append(t0 + (np.arange(len(g)) + 0.5) * d / len(g))
        t0 += d
    return (np.concatenate(gyro_all), np.concatenate(t_all)) if gyro_all else (None, None)


def ingest(inputs, out, proxy_fps=10, proxy_w=480):
    os.makedirs(out, exist_ok=True)
    probes = [media.probe(p) for p in inputs]
    durations = [float(p["format"]["duration"]) for p in probes]
    meta = {"inputs": [os.path.abspath(p) for p in inputs], "durations": durations, "duration": sum(durations),
            "streams": [{k: s.get(k) for k in (
                "index", "codec_type", "codec_name", "codec_tag_string", "channels", "channel_layout", "sample_rate",
                "width", "height", "avg_frame_rate", "bit_rate")} | {"handler": s.get("tags", {}).get("handler_name")}
                for s in probes[0]["streams"]]}
    if len(inputs) > 1:  # GoPro chapters -> concat demuxer
        lst = os.path.join(out, "concat.txt")
        with open(lst, "w") as f:
            f.writelines(f"file '{p}'\n" for p in meta["inputs"])
        src = ["-f", "concat", "-safe", "0", "-i", lst]
    else:
        src = ["-i", inputs[0]]
    meta["ffmpeg_src"] = src

    print("[ingest] audio -> audio.flac (lossless decode, original channels/rate)")
    media.run(["ffmpeg", "-y", "-v", "error", *src, "-map", "0:a:0", "-c:a", "flac", "-sample_fmt", "s32",
               os.path.join(out, "audio.flac")])
    print(f"[ingest] proxy video -> proxy.mp4 ({proxy_w}px, {proxy_fps} fps)")
    media.run(["ffmpeg", "-y", "-v", "error", *src, "-map", "0:v:0", "-vf", f"fps={proxy_fps},scale={proxy_w}:-2",
               "-c:v", "libx264", "-crf", "26", "-preset", "veryfast", "-an", os.path.join(out, "proxy.mp4")])

    g, t = _gyro_track(meta["inputs"], probes, durations, out)
    if g is not None:
        np.savez(os.path.join(out, "gyro.npz"), t=t, gyro=g)
        meta["gyro_rate_hz"] = len(g) / meta["duration"]
        print(f"[ingest] gyro: {len(g)} samples (~{meta['gyro_rate_hz']:.0f} Hz)")
    else:
        print("[ingest] no GPMF gyro track found (fine: yaw is estimated from video)")
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=2)
    return meta
