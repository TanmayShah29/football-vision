"""Layer: the ball as a thin outline ring (no fill), so the real ball stays visible."""

from __future__ import annotations

import cv2
import numpy as np

from fv.ball import DETECTED, NONE
from fv.overlay.style import hex_bgr, px


class BallTrailLayer:
    def __init__(self, cfg: dict, ball: np.lib.npyio.NpzFile | dict) -> None:
        self.xy, self.status = ball["xy"], ball["status"]
        self.color = hex_bgr(cfg["overlay"]["ball_ring_color"])
        self.radius = cfg["overlay"]["ball_ring_radius"]

    def __call__(self, frame: np.ndarray, i: int) -> np.ndarray:
        if self.status[i] == NONE:
            return frame
        c = tuple(int(v) for v in self.xy[i])
        ring = frame.copy()
        cv2.circle(ring, c, px(self.radius), self.color, px(2), cv2.LINE_AA)
        # interpolated positions are an estimate: draw them fainter
        a = 0.95 if self.status[i] == DETECTED else 0.5
        return cv2.addWeighted(ring, a, frame, 1 - a, 0)
