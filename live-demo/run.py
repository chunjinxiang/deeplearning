"""Run the local CourtVision camera page on the laptop connected to the iPhone."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import secrets
import threading
import webbrowser

HERE = Path(__file__).resolve().parent
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import cv2
import numpy as np
import torch
from engine import LiveSession, Models, MODEL_LABELS


def make_server(models, port=8765, device="cpu"):
    token, session, shape, stopped, final_view = None, None, None, False, None
    selected_model = "gru"
    lock = threading.Lock()
    url = f"http://127.0.0.1:{port}"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, data, mime="application/json"):
            if mime == "application/json":
                data = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (ConnectionError, BrokenPipeError):
                pass

        def do_GET(self):
            files = {"/":("index.html","text/html; charset=utf-8"), "/camera.js":("camera.js","text/javascript"),
                     "/frame-buffer.js":("frame-buffer.js","text/javascript"),
                     "/session.js":("session.js","text/javascript"),
                     "/sample.mp4":("assets/sample.mp4","video/mp4")}
            if self.path not in files:
                return self.send(404, {"error":"Missing resource"})
            path, mime = files[self.path]
            if not (HERE/path).is_file():
                return self.send(404, {"error":"Sample clip unavailable"})
            data = (HERE/path).read_bytes()
            requested = self.headers.get("Range")
            if mime == "video/mp4" and requested:
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", requested)
                if not match:
                    return self.send(416, {"error":"Unsupported media range"})
                first = int(match[1])
                last = min(int(match[2]) if match[2] else len(data)-1, len(data)-1)
                if first > last:
                    return self.send(416, {"error":"Range outside sample"})
                self.send_response(206)
                self.send_header("Content-Type",mime)
                self.send_header("Accept-Ranges","bytes")
                self.send_header("Content-Range",f"bytes {first}-{last}/{len(data)}")
                self.send_header("Content-Length",str(last-first+1))
                self.end_headers()
                try:
                    self.wfile.write(data[first:last+1])
                except ConnectionError:
                    pass
                return
            self.send(200,data,mime)

        def do_POST(self):
            nonlocal token, session, shape, stopped, final_view, selected_model
            if self.headers.get("Host") != url.split("//")[1] or self.headers.get("Origin",url) != url:
                return self.send(403, {"error":"Open the local address printed in Terminal."})
            with lock:
                if self.path == "/start":
                    requested_model = self.headers.get("X-Model", "gru")
                    if requested_model not in MODEL_LABELS:
                        return self.send(400, {"error":"Unknown model. Choose Combined GRU or Trajectory 1D CNN."})
                    if session is not None and not stopped:
                        session.finish()
                    selected_model = requested_model
                    token, session, shape = secrets.token_hex(16), None, None
                    stopped, final_view = False, None
                    return self.send(200, {"token":token,"device":device,"model":selected_model,"model_label":MODEL_LABELS[selected_model]})
                if self.path not in ("/frame", "/stop") or self.headers.get("X-Session") != token or not token:
                    return self.send(409, {"error":"Session ended. Press Start again."})
                if self.path == "/stop":
                    if not stopped:
                        # The lock serialises this after any in-flight frame.
                        final_view = (session if session is not None else LiveSession(models, 1280, selected_model)).finish()
                        stopped = True
                    return self.send(200, final_view)
                if stopped:
                    return self.send(409, {"error":"Recording has finished. Press Start again."})
                try:
                    n = int(self.headers.get("Content-Length","0"))
                    when = float(self.headers["X-Time"])
                    if not 0<n<=3_000_000 or not math.isfinite(when) or when<0:
                        raise ValueError("Invalid frame or timestamp")
                    frame = cv2.imdecode(np.frombuffer(self.rfile.read(n), np.uint8), cv2.IMREAD_COLOR)
                    if frame is None or max(frame.shape[:2])>1920:
                        raise ValueError("Could not decode camera frame")
                    if session is None:
                        session, shape = LiveSession(models, frame.shape[1], selected_model), frame.shape
                    if frame.shape != shape:
                        raise ValueError("Camera orientation changed. Stop and restart the session.")
                    self.send(200, session.update(frame,when))
                except (ValueError, TypeError, KeyError) as err:
                    self.send(400, {"error":str(err)})
                except Exception as err:
                    print(f"Inference failed: {err}",flush=True)
                    self.send(500, {"error":"Inference failed. Check Terminal. For an MPS error, restart with --device cpu."})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{server.server_port}"
    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto","cpu","mps","cuda"], default="auto")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    if not (HERE / "assets/combined/frozen_manifest.json").exists():
        raise SystemExit("Missing local models. Extract the complete Mac ZIP, or run prepare_from_project.py in the project.")
    print(f"Loading trained detector ({device}) and frozen GRU / 1D CNN ensembles (CPU)...", flush=True)
    models = Models(device)
    models.detector.predict(np.zeros((720,1280,3), np.uint8))  # warm up before camera timestamps start
    url = f"http://127.0.0.1:{args.port}"
    with make_server(models, args.port, device) as server:
        print(f"Open {url} on this laptop. Ctrl+C quits. Press Stop in the page first to finalise shots.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

if __name__ == "__main__":
    main()
