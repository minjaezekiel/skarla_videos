# SPDX-License-Identifier: AGPL-3.0-or-later
"""Live preview server: render frames on demand, hot-reload on file change.

Frames are rendered lazily into a cache keyed by (version, index), so scrubbing
is instant after the first pass and a file save invalidates everything at once.
"""
from __future__ import annotations
import io, json, os, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from .loader import load_scene

# Inside the package, not beside it: resolving this one directory up worked
# from a checkout and broke the moment skarla was pip-installed, because
# one up from the package is site-packages.
WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


class State:
    def __init__(self, path, attr=None, scale=1.0):
        self.path, self.attr, self.scale = os.path.abspath(path), attr, scale
        self.lock = threading.Lock()
        self.version = 0
        self.scene = None
        self.error = None
        self.cache: dict[tuple[int, int], bytes] = {}
        self.mtime = 0.0
        self.reload()

    def reload(self):
        with self.lock:
            try:
                self.scene = load_scene(self.path, self.attr)
                self.error = None
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
            self.version += 1
            self.cache.clear()
            self.mtime = os.path.getmtime(self.path) if os.path.exists(self.path) else 0.0
            if not self.error:
                print(f"[skarla] reloaded v{self.version}: {json.dumps(self.scene.info())}")
            else:
                print(f"[skarla] reload FAILED: {self.error}")

    def watch(self, interval=0.4):
        while True:
            time.sleep(interval)
            try:
                m = os.path.getmtime(self.path)
            except OSError:
                continue
            if m != self.mtime:
                self.reload()

    def png(self, i: int) -> bytes:
        key = (self.version, i)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        with self.lock:
            scene, ver = self.scene, self.version
        img = scene.render_frame(i, scale=self.scale)
        buf = io.BytesIO()
        img.save(buf, "PNG", compress_level=1)
        data = buf.getvalue()
        if ver == self.version:
            self.cache[(ver, i)] = data
        return data

    def prerender(self):
        try:
            with self.lock:
                n = self.scene.frame_count if self.scene else 0
                ver = self.version
            for i in range(n):
                if self.version != ver:
                    return
                self.png(i)
        except Exception:
            pass

    def meta(self) -> dict:
        with self.lock:
            if self.error:
                return {"version": self.version, "error": self.error}
            info = self.scene.info()
        info.update({"version": self.version, "error": None, "scale": self.scale,
                     "out_width": int(info["width"] * self.scale),
                     "out_height": int(info["height"] * self.scale),
                     "file": os.path.basename(self.path)})
        return info


def make_handler(state: State):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, body: bytes, ctype="application/json", cache=False):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=31536000" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            p, q = u.path, parse_qs(u.query)
            try:
                if p in ("/", "/index.html"):
                    with open(os.path.join(WEB, "preview.html"), "rb") as f:
                        return self._send(f.read(), "text/html; charset=utf-8")
                if p == "/meta":
                    return self._send(json.dumps(state.meta()).encode())
                if p == "/version":
                    return self._send(json.dumps({"version": state.version,
                                                  "error": state.error}).encode())
                if p.startswith("/frame/"):
                    i = int(os.path.splitext(p.rsplit("/", 1)[1])[0])
                    if state.error:
                        self.send_error(503, state.error); return
                    return self._send(state.png(i), "image/png", cache=True)
                if p == "/probe":
                    from .inspect import probe
                    return self._send(json.dumps(probe(state.scene, samples=12)).encode())
                self.send_error(404, "not found")
            except BrokenPipeError:
                pass
            except Exception as e:
                try: self.send_error(500, f"{type(e).__name__}: {e}")
                except Exception: pass
    return H


def serve(scene_path, port=8787, attr=None, scale=1.0, open_browser=True):
    state = State(scene_path, attr, scale)
    threading.Thread(target=state.watch, daemon=True).start()
    threading.Thread(target=state.prerender, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    url = f"http://127.0.0.1:{port}/"
    print(f"[skarla] preview at {url}")
    print(f"[skarla] watching {state.path} - save the file to hot reload")
    print("[skarla] ctrl-c to stop")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[skarla] stopped")
    finally:
        srv.server_close()
