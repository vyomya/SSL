"""Every call to an external media tool (ffmpeg, ffprobe, yt-dlp) goes through this module."""
import json
import os
import shlex
import subprocess
import sys

import numpy as np


class CommandError(RuntimeError):
    """A failed external command. str() is '<tool>: <last stderr line>'; .full holds the command and all output."""

    def __init__(self, cmd, output, label=None):
        lines = (output or "").strip().splitlines()
        last = lines[-1] if lines else "failed"  # the exception line, not the header
        super().__init__(f"{label or _label(cmd)}: {last}")
        self.full = f"$ {' '.join(map(str, cmd))}\n{output}"


def _label(cmd):
    if len(cmd) > 2 and cmd[1] == "-m":  # python -m package.module subcommand
        return " ".join(map(str, cmd[2:4]))
    return os.path.basename(str(cmd[0]))


def run(cmd, label=None):
    """Run a command, return its stdout; raise CommandError (with the full stderr kept) if it fails."""
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise CommandError(cmd, r.stderr or r.stdout or f"exit code {r.returncode}", label)
    return r.stdout


def run_module(module, *args):
    """`python -m soundloc.<module> args` from the repo root, in a fresh process."""
    from .config import REPO_ROOT
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")])))
    cmd = [sys.executable, "-m", module, *map(str, args)]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise CommandError(cmd, r.stderr or r.stdout or f"exit code {r.returncode}")
    return r.stdout


# ----------------------------------------------------------------------------- ffprobe / ffmpeg
def probe(path):
    """ffprobe streams + format as a dict."""
    return json.loads(run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format",
                           path]) or "{}")


def first_stream(info, kind):
    return next((s for s in info.get("streams", []) if s.get("codec_type") == kind), None)


def duration(path):
    return float(probe(path)["format"]["duration"])


def decode_audio(path, channels, sample_rate, max_s):
    """First max_s seconds of the first audio stream as float32 (samples, channels)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-t", str(max_s), "-i", str(path), "-map", "0:a:0",
                          "-ac", str(channels), "-ar", str(sample_rate), "-f", "f32le", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, channels)


_H264 = None


def h264_args(crf=23):
    """H.264 encoder options. conda-forge ffmpeg ships without libx264 (GPL) but usually has libopenh264."""
    global _H264
    if _H264 is None:
        enc = run(["ffmpeg", "-hide_banner", "-encoders"])
        _H264 = "libx264" if " libx264 " in enc else "libopenh264" if " libopenh264 " in enc else "mpeg4"
        if _H264 == "mpeg4":
            print("      no H.264 encoder in this ffmpeg: previews use MPEG-4 part 2 (open them in VLC)")
    return {"libx264": ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)],
            "libopenh264": ["-c:v", "libopenh264", "-b:v", "2M"],
            "mpeg4": ["-c:v", "mpeg4", "-q:v", "4"]}[_H264]


# ----------------------------------------------------------------------------- yt-dlp
def youtube_url(video_id):
    return f"https://www.youtube.com/watch?v={video_id}"


def ytdlp(args, cookies_from_browser="", extra=""):
    """yt-dlp from this Python env (python -m yt_dlp), with optional browser cookies / extra raw options."""
    cmd = [sys.executable, "-m", "yt_dlp", "--no-warnings", "--no-progress"]
    if cookies_from_browser:
        cmd += ["--cookies-from-browser", cookies_from_browser]
    return run(cmd + shlex.split(extra or "") + list(args), label="yt-dlp")
