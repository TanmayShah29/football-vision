"""Layer: the pitch markings projected onto the video through the frame's homography."""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from fv.pitch import to_image, vertices_m


def pitch_polylines(pc, samples: int = 24) -> list[np.ndarray]:
    """Pitch markings in metres as polylines: straight edges plus the centre circle and the two
    penalty arcs (outside the box only)."""
    v = vertices_m(pc)
    lines = [np.linspace(v[a - 1], v[b - 1], samples) for a, b in pc.edges]
    cx, cy = pc.length / 200, pc.width / 200
    r = pc.centre_circle_radius / 100
    t = np.linspace(0, 2 * np.pi, 96)
    lines.append(np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1))
    spot, box = pc.penalty_spot_distance / 100, pc.penalty_box_length / 100
    for sx, sign in ((spot, 1), (pc.length / 100 - spot, -1)):
        a = np.linspace(-np.pi / 2, np.pi / 2, 48)
        arc = np.stack([sx + sign * r * np.cos(a), cy + r * np.sin(a)], axis=1)
        keep = sign * (arc[:, 0] - (box if sign > 0 else pc.length / 100 - box)) > 0
        if keep.any():
            lines.append(arc[keep])
    return lines


class PitchLinesLayer:
    def __init__(self, cfg: dict, pc, H: np.ndarray) -> None:
        self.H = H
        self.lines = pitch_polylines(pc)
        self.color = sv.Color.from_hex(cfg["overlay"]["pitch_line_color"]).as_bgr()
        self.alpha = cfg["overlay"]["pitch_line_alpha"]

    def __call__(self, frame: np.ndarray, i: int) -> np.ndarray:
        H = self.H[i]
        if np.isnan(H).any():
            return frame
        h, w = frame.shape[:2]
        overlay = frame.copy()
        for line in self.lines:
            pts = to_image(H, line)
            ok = np.isfinite(pts).all(axis=1) & (np.abs(pts) < 4 * max(h, w)).all(axis=1)
            if ok.sum() < 2:
                continue
            cv2.polylines(overlay, [pts[ok].round().astype(np.int32)], False, self.color, 2,
                          cv2.LINE_AA)
        return cv2.addWeighted(overlay, self.alpha, frame, 1 - self.alpha, 0)
