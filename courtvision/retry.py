"""Selective ball-detection retries used by the video pipeline."""
from dataclasses import asdict
from .core import YOLODetector


class BallRetry:
    def __init__(self, model, video_id, confidence, image_size=1280,
                 device="cpu", cache=None, cached_only=False):
        if not isinstance(image_size, int) or image_size <= 0:
            raise ValueError("Retry image_size must be a positive integer.")

        self.model = model
        self.video_id = video_id
        self.confidence = confidence
        self.image_size = image_size
        self.device = device
        self.cache = {} if cache is None else cache
        self.cached_only = cached_only
        self.detector = None
        self.log = []

    def apply(self, frame, detections, hoop, last, max_gap, image, capture):
        if hoop is None or last is None:
            return detections

        x1, y1, x2, y2 = hoop
        width = x2 - x1

        retry = (
            not any(d.label == "ball" for d in detections)
            and 1 <= frame - last.frame <= max_gap + 1
            and x1 - width <= last.x <= x2 + width
            and y1 - width <= last.y <= y2 + width
        )
        if not retry:
            return detections

        key = (self.video_id, frame)
        reused = key in self.cache

        if not reused:
            if self.cached_only:
                raise RuntimeError(f"Missing retry cache entry: {key}")

            if image is None:
                import cv2
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(
                        f"Cannot decode {self.video_id}, frame {frame}"
                    )

            if self.detector is None:
                self.detector = YOLODetector(
                    self.model,
                    confidence=self.confidence,
                    image_size=self.image_size,
                    device=self.device,
                )

            # Save empty results too, so they are not inferred repeatedly.
            self.cache[key] = [
                d for d in self.detector.predict(image)
                if d.label == "ball"
            ]

        recovered = [
            d for d in self.cache[key]
            if x1 - width <= d.center[0] <= x2 + width
            and y1 - width <= d.center[1] <= y2 + width
        ]

        self.log.append(dict(
            frame=frame,
            reused=reused,
            ball_candidates=len(self.cache[key]),
            admitted_candidates=len(recovered),
        ))

        return detections + recovered

    def records(self):
        """Serialize only the retry frames requested during this video run."""
        return [
            dict(
                video_id=self.video_id,
                frame=row["frame"],
                balls=[
                    asdict(d)
                    for d in self.cache[(self.video_id, row["frame"])]
                ],
            )
            for row in self.log
        ]