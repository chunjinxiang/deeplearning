"""Optional tracking-aware, two-stage ball recovery near the hoop."""
from copy import deepcopy
from dataclasses import asdict

import cv2

from .core import Detection, YOLODetector
from .retry import BallRetry


class HoopCropRetry(BallRetry):
    """Try full-frame recovery, then a four-hoop-width crop if needed.

    The actual tracker decides whether a detection is usable, including any
    camera-specific filters. Cached crop boxes use full-image coordinates.
    """

    crop_image_size = 640
    crop_widths = 4.0

    def __init__(self, *args, tracker, crop_cache=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.tracker = tracker
        self.crop_cache = {} if crop_cache is None else crop_cache
        self.crop_detector = None
        self.crop_log = []

    def _usable(self, frame, detections):
        # Never advance the real tracker while checking the candidates.
        return bool(deepcopy(self.tracker).update(frame, detections))

    def apply(self, frame, detections, hoop, last, max_gap, image, capture):
        if hoop is None or last is None:
            return detections
        if not 1 <= frame - last.frame <= max_gap + 1:
            return detections

        x1, y1, x2, y2 = hoop
        width = x2 - x1
        if not (
            x1 - width <= last.x <= x2 + width
            and y1 - width <= last.y <= y2 + width
        ):
            return detections
        if self._usable(frame, detections):
            return detections

        # An unrelated ball must not block the existing full-frame retry.
        # Retain all original detections when returning to the real tracker.
        nonballs = [d for d in detections if d.label != "ball"]
        retried = super().apply(
            frame, nonballs, hoop, last, max_gap, image, capture
        )
        combined = detections + retried[len(nonballs):]
        if self._usable(frame, combined):
            return combined

        key = (self.video_id, frame)
        reused = key in self.crop_cache
        if not reused:
            if self.cached_only:
                raise RuntimeError(f"Missing hoop-crop cache entry: {key}")
            if image is None:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot decode {self.video_id}, frame {frame}")

            cx, cy = (x1 + x2) / 2, y1 + 0.5 * width
            half_size = self.crop_widths * width / 2
            left, top = max(0, int(cx - half_size)), max(0, int(cy - half_size))
            right = min(image.shape[1], int(cx + half_size))
            bottom = min(image.shape[0], int(cy + half_size))
            if right <= left or bottom <= top:
                raise ValueError("The hoop crop does not overlap the video frame.")

            if self.crop_detector is None:
                self.crop_detector = YOLODetector(
                    self.model, self.confidence, self.crop_image_size, self.device
                )
            predictions = self.crop_detector.predict(image[top:bottom, left:right])
            # Offset crop coordinates back into the original video frame.
            self.crop_cache[key] = [
                Detection(d.label, d.confidence, (
                    d.xyxy[0] + left, d.xyxy[1] + top,
                    d.xyxy[2] + left, d.xyxy[3] + top,
                ))
                for d in predictions if d.label == "ball"
            ]

        recovered = [
            d for d in self.crop_cache[key]
            if x1 - width <= d.center[0] <= x2 + width
            and y1 - width <= d.center[1] <= y2 + width
        ]
        self.crop_log.append(dict(
            frame=frame, reused=reused,
            ball_candidates=len(self.crop_cache[key]),
            admitted_candidates=len(recovered),
        ))
        return combined + recovered

    def crop_records(self):
        """Save requested crop detections separately from full-frame retries."""
        return [
            dict(video_id=self.video_id, frame=row["frame"], balls=[
                asdict(d) for d in self.crop_cache[(self.video_id, row["frame"])]
            ])
            for row in self.crop_log
        ]
