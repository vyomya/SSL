"""Step 2: the labelling page, served from the work folder with the standard library only (no extra install).

  python -m soundloc.manual serve --work WORK --port 8765
Bound to 127.0.0.1: reach it from your laptop through an SSH tunnel (see the CLI help). Labels go to
WORK/manual/<clip>.json, one file per clip, rewritten on every save.
"""
import json
import mimetypes
import os
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

from ..persist import write_json_atomic

UI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui.html")
CLIP_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def _read(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def make_handler(work):
    clips_dir = os.path.join(work, "clips")
    manual_dir = os.path.join(work, "manual")
    os.makedirs(manual_dir, exist_ok=True)

    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path):
            """A file with HTTP Range support (browsers need it to seek in audio and video)."""
            size = os.path.getsize(path)
            ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
            rng = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            start, end = 0, size - 1
            if rng and (rng.group(1) or rng.group(2)):
                if rng.group(1):
                    start = int(rng.group(1))
                    end = int(rng.group(2)) if rng.group(2) else size - 1
                else:
                    start = max(0, size - int(rng.group(2)))
                end = min(end, size - 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    left -= len(chunk)

        def _clip_dir(self, cid):
            if not CLIP_ID.match(cid):
                return None
            d = os.path.join(clips_dir, cid)
            return d if os.path.isdir(d) else None

        def do_GET(self):
            p = unquote(self.path.split("?")[0])
            if p in ("/", "/index.html"):
                return self._file(UI)
            if p == "/api/clips":
                out = []
                for cid in sorted(os.listdir(clips_dir)) if os.path.isdir(clips_dir) else []:
                    m = _read(os.path.join(clips_dir, cid, "clip.json"))
                    if not m:
                        continue
                    lab = _read(os.path.join(manual_dir, cid + ".json"), {})
                    out.append(dict(id=cid, start_s=m.get("start_s"), end_s=m.get("end_s"), stereo=m.get("stereo"),
                                    n_stems=len(m.get("stems", [])), status=lab.get("status", "")))
                return self._json(out)
            m = re.match(r"^/api/clip/([^/]+)$", p)
            if m:
                d = self._clip_dir(m.group(1))
                if not d:
                    return self._json({"error": "no such clip"}, 404)
                return self._json(dict(clip=_read(os.path.join(d, "clip.json"), {}),
                                       tracks=_read(os.path.join(d, "tracks.json"), {}),
                                       manual=_read(os.path.join(manual_dir, m.group(1) + ".json"), None)))
            m = re.match(r"^/files/([^/]+)/(.+)$", p)
            if m:
                d = self._clip_dir(m.group(1))
                if d:
                    f = os.path.realpath(os.path.join(d, m.group(2)))
                    if f.startswith(os.path.realpath(d) + os.sep) and os.path.isfile(f):
                        return self._file(f)
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            m = re.match(r"^/api/label/([^/]+)$", unquote(self.path))
            if not m or not self._clip_dir(m.group(1)):
                return self._json({"error": "no such clip"}, 404)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                return self._json({"error": "bad json"}, 400)
            body.update(clip=m.group(1), saved_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            write_json_atomic(os.path.join(manual_dir, m.group(1) + ".json"), body)
            self._json({"ok": True})

    return H


def serve(work, host="127.0.0.1", port=8765):
    mimetypes.add_type("audio/wav", ".wav")
    mimetypes.add_type("video/mp4", ".mp4")
    srv = ThreadingHTTPServer((host, port), make_handler(os.path.abspath(work)))
    print(f"[serve] {work} on http://{host}:{port}  (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
