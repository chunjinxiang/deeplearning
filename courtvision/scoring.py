"""Development scoring candidates verified against the saved checkpoint."""
from .core import ShotAnalyzer


class RimTopAnalyzer(ShotAnalyzer):
    """Use the hoop-box top as a rim-height proxy; keep other rules unchanged."""

    def update(self, point, hoop):
        c = self.config

        if self.active:
            expired = self.tick(point.frame, hoop is not None)
            if expired:
                return expired

        if hoop is None or point.frame <= self.cooldown_until:
            return None

        if self.active is None:
            x1, y1, x2, y2 = hoop
            w = x2 - x1

            if (
                not point.interpolated
                and x1 - c.approach_padding * w
                <= point.x
                <= x2 + c.approach_padding * w
                and y1 - c.max_above * w
                <= point.y
                <= y1 - c.above_margin * w
            ):
                self.active = dict(
                    start=point.frame,
                    hoop=hoop,
                    cross_x=None,
                    cross_frame=None,
                    interpolated=False,
                )
                self.previous = point

            return None

        a = self.active

        # Retain one pending attempt while an arc is temporarily out of frame,
        # but never construct a crossing segment over a gap beyond max_gap.
        if point.frame - self.previous.frame > c.max_gap + 1:
            a["cross_x"] = a["cross_frame"] = None
            self.previous = point
            return None

        x1, y1, x2, y2 = a["hoop"]  # Freeze geometry through one candidate.
        w = x2 - x1

        # EXPERIMENT: the baseline uses (y1 + y2) / 2.
        rim_y = y1

        prev = self.previous
        a["interpolated"] |= point.interpolated

        if prev.y < rim_y <= point.y and point.y > prev.y:
            t = (rim_y - prev.y) / (point.y - prev.y)
            a["cross_x"] = prev.x + t * (point.x - prev.x)
            a["cross_frame"] = prev.frame + t * (point.frame - prev.frame)

        # A bounce back above the rim invalidates an earlier crossing.
        if point.y < rim_y and prev.y >= rim_y:
            a["cross_x"] = a["cross_frame"] = None

        self.previous = point

        if (
            a["cross_x"] is not None
            and point.y >= rim_y + c.below_margin * w
        ):
            inside = (
                x1 - c.rim_padding * w
                <= a["cross_x"]
                <= x2 + c.rim_padding * w
            )
            below = (
                x1 - c.below_padding * w
                <= point.x
                <= x2 + c.below_padding * w
            )

            return self._finish(
                point.frame,
                "made" if inside and below else "miss",
                "downward_inside_crossing"
                if inside and below
                else "downward_outside_crossing",
            )

        return None


class ReboundReviewAnalyzer(RimTopAnalyzer):
    """Treat apparent makes after a large rebound as needing review."""

    # Development heuristics, not measured 3D distances.
    minimum_rebound_widths = 1.0
    minimum_upward_steps = 3

    def update(self, point, hoop):
        if self.active is not None and not point.interpolated:
            state = self.active.setdefault(
                "rebound_review",
                dict(
                    last=None,
                    anchor_y=None,
                    upward_steps=0,
                    max_rise_widths=0.0,
                    flagged=False,
                ),
            )

            x1, rim_y, x2, _ = self.active["hoop"]
            width = x2 - x1
            last = state["last"]

            # Do not infer a rebound across an unsupported tracking gap.
            if (
                last is None
                or point.frame - last[0] > self.config.max_gap + 1
            ):
                state["anchor_y"] = None
                state["upward_steps"] = 0
            elif point.y < last[1]:
                # Image y decreases when the ball moves upward.
                state["upward_steps"] += 1
            else:
                state["upward_steps"] = 0

            # Remember an observed centre just below the rim-height proxy.
            # This is image-space evidence, not proof of physical contact.
            if (
                x1 <= point.x <= x2
                and rim_y <= point.y
                <= rim_y + self.config.below_margin * width
            ):
                anchor = state["anchor_y"]
                state["anchor_y"] = (
                    point.y if anchor is None else max(anchor, point.y)
                )

            if state["anchor_y"] is not None:
                rise = (state["anchor_y"] - point.y) / width
                state["max_rise_widths"] = max(
                    state["max_rise_widths"], rise
                )

                if (
                    rise >= self.minimum_rebound_widths
                    and state["upward_steps"] >= self.minimum_upward_steps
                ):
                    state["flagged"] = True

            state["last"] = (point.frame, point.y)

        return super().update(point, hoop)

    def _finish(self, frame, outcome, reason):
        review = self.active.get("rebound_review", {})

        if outcome == "made" and review.get("flagged", False):
            outcome = "unknown"
            reason = "large_rebound_needs_review"

        return super()._finish(frame, outcome, reason)
