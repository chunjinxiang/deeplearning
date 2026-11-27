"""Single-worker, sample-only CourtVision application."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, closing
import logging
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import FileResponse


HERE = Path(__file__).resolve().parent
DEMO = HERE.parents[1] / "live-demo"
SAMPLE = DEMO / "assets/sample.mp4"
FRAMES = 600  # The pinned 20-second, 30 fps practice clip.


class PracticeRun:
    def __init__(self):
        self.lock = Lock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.state = {"status": "ready", "frames": 0, "total": FRAMES}
        self.models = None

    def snapshot(self):
        with self.lock:
            return self.state.copy()

    def start(self):
        with self.lock:
            if self.state["status"] not in ("loading", "processing"):
                self.state = {"status": "loading", "frames": 0, "total": FRAMES}
                self.pool.submit(self.analyze)
            return self.state.copy()

    def update(self, **changes):
        with self.lock:
            self.state.update(changes)

    def analyze(self):
        started = perf_counter()
        try:
            import cv2
            import imageio_ffmpeg
            import numpy as np
            # The same portable engine and frozen assets used by the live dashboard.
            if str(DEMO) not in sys.path:
                sys.path.insert(0, str(DEMO))
            from engine import LiveSession, Models

            if self.models is None:
                self.models = Models("cpu")
            loaded = perf_counter()
            # Match the Windows reference's YUV-to-BGR conversion for this fixed clip.
            # OpenCV wheels ship different FFmpeg versions and color defaults across OSes.
            with closing(imageio_ffmpeg.read_frames(
                str(SAMPLE), pix_fmt="bgr24",
                output_params=["-vf", "scale=in_color_matrix=bt601", "-threads", "1"],
            )) as frames:
                metadata = next(frames)
                width, height = metadata["size"]
                if abs(metadata["fps"] - 30) > 0.01:
                    raise ValueError("Expected the pinned 30 fps practice sample.")
                session = LiveSession(self.models, width, "gru")
                self.update(status="processing")
                count = 0
                for raw in frames:
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
                    # Match the Windows dashboard reference's JPEG transport exactly.
                    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if not ok:
                        raise ValueError("Could not encode sample frame.")
                    session.update(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), count / 30)
                    count += 1
                    self.update(frames=count)
                if count != FRAMES:
                    raise ValueError(f"Decoded {count} frames; expected {FRAMES}.")
                final = session.finish()
            self.update(status="complete", counts=final["counts"], events=final["events"],
                        load_seconds=round(loaded - started, 2),
                        total_seconds=round(perf_counter() - started, 2))
        except Exception:
            logging.exception("Practice analysis failed")
            self.update(status="failed", message="Analysis failed. Check the server log and retry.")


@asynccontextmanager
async def lifespan(api):
    api.state.run = PracticeRun()
    try:
        yield
    finally:
        api.state.run.pool.shutdown(wait=True)


router = APIRouter(lifespan=lifespan)


def index():
    return FileResponse(HERE / "index.html")


@router.get("/sample.mp4")
def sample():
    return FileResponse(SAMPLE, media_type="video/mp4")


@router.get("/api/practice")
def status(request: Request):
    return request.app.state.run.snapshot()


@router.post("/api/practice", status_code=202)
def start(request: Request):
    return request.app.state.run.start()


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_api_route("/", index)
app.include_router(router)
