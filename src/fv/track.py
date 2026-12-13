"""Track people (players, goalkeepers, referees): BoT-SORT with camera-motion compensation
(default) or plain ByteTrack, with a reset at shot cuts."""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from fv.detect import split_ball


def frame_signature(frame: np.ndarray) -> np.ndarray:
    """Small normalised HSV histogram used to spot hard cuts."""
    small = cv2.resize(frame, (160, 90))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 16], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def thumbnail(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


class CutDetector:
    """A shot cut is a sudden change in colours (histogram) or in the picture itself: cuts between
    two views of grass barely move the histogram. The picture change must also jump compared with
    the previous frame's, so fast pans don't count."""

    def __init__(self, min_corr: float, min_jump: float) -> None:
        self.min_corr, self.min_jump = min_corr, min_jump
        self.sig = self.thumb = None
        self.diff = 0.0

    def __call__(self, frame: np.ndarray) -> bool:
        sig, thumb = frame_signature(frame), thumbnail(frame)
        diff = 0.0 if self.thumb is None else float(np.abs(thumb - self.thumb).mean())
        cut = is_cut(self.sig, sig, self.min_corr) or diff - self.diff > self.min_jump
        self.sig, self.thumb, self.diff = sig, thumb, diff
        return cut


def is_cut(prev_sig: np.ndarray | None, sig: np.ndarray, min_corr: float) -> bool:
    if prev_sig is None:
        return False
    return cv2.compareHist(prev_sig, sig, cv2.HISTCMP_CORREL) < min_corr


class PeopleTracker:
    def __init__(self, fps: float, ball_id: int, cfg: dict) -> None:
        from trackers import BoTSORTTracker, ByteTrackTracker

        common = {
            "lost_track_buffer": int(cfg["lost_track_seconds"] * fps),
            "frame_rate": fps,
            "track_activation_threshold": cfg["activation_threshold"],
            "minimum_consecutive_frames": cfg["min_consecutive_frames"],
            "high_conf_det_threshold": cfg["high_conf_threshold"],
        }
        self.kind = cfg["type"]
        if self.kind == "botsort":
            self.tracker = BoTSORTTracker(**common, enable_cmc=cfg["cmc"],
                                          minimum_iou_threshold_first_assoc=cfg["min_iou"])
        elif self.kind == "bytetrack":
            self.tracker = ByteTrackTracker(**common, minimum_iou_threshold=cfg["min_iou"])
        else:
            raise ValueError(f"unknown tracker type {self.kind!r}")
        self.ball_id = ball_id
        self.offset, self.next_id = 0, 0

    def reset(self) -> None:
        """Forget all tracks (shot cut). The library restarts its IDs at 0, so later IDs are
        shifted past every ID already used: one ID never covers people from two shots."""
        self.tracker.reset()
        self.offset = self.next_id

    def update(self, dets: sv.Detections, frame: np.ndarray | None = None) -> sv.Detections:
        """Track people; the ball passes through with tracker_id -1 (it gets its own pipeline).
        `frame` is needed for BoT-SORT's camera-motion compensation."""
        people, ball = split_ball(dets, self.ball_id)
        tracked = (self.tracker.update(people, frame) if self.kind == "botsort"
                   else self.tracker.update(people))
        if tracked.tracker_id is not None:
            tracked = tracked[tracked.tracker_id >= 0]
            tracked.tracker_id = tracked.tracker_id + self.offset
            if len(tracked):
                self.next_id = max(self.next_id, int(tracked.tracker_id.max()) + 1)
        else:
            tracked.tracker_id = np.full(len(tracked), -1, dtype=int)
        ball.tracker_id = np.full(len(ball), -1, dtype=int)
        out = sv.Detections.merge([tracked, ball])
        if out.tracker_id is None:  # merging empty detections drops the field
            out.tracker_id = np.full(len(out), -1, dtype=int)
        return out
