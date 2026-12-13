"""Pitch keypoints -> per-frame homography (RANSAC, then temporally smoothed) and transforms
between image pixels and pitch coordinates in metres.

Pitch coordinates: x along the length (0..length), y across the width (0..width), metres,
origin at a corner. The 32-keypoint layout is roboflow/sports' SoccerPitchConfiguration.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def pitch_config(cfg: dict):
    from sports.configs.soccer import SoccerPitchConfiguration

    p = cfg["pitch"]
    return SoccerPitchConfiguration(
        length=p["length_cm"], width=p["width_cm"],
        penalty_box_length=p["penalty_box_length_cm"], penalty_box_width=p["penalty_box_width_cm"],
        goal_box_length=p["goal_box_length_cm"], goal_box_width=p["goal_box_width_cm"],
        centre_circle_radius=p["centre_circle_radius_cm"],
        penalty_spot_distance=p["penalty_spot_distance_cm"])


def vertices_m(pc) -> np.ndarray:
    return np.asarray(pc.vertices, dtype=np.float64) / 100.0


class KeypointDetector:
    def __init__(self, weights: str, device: str, imgsz: int) -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.kw = {"imgsz": imgsz, "device": device, "verbose": False}

    def __call__(self, frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """(B, 32, 2) image xy and (B, 32) confidences."""
        xy, conf = [], []
        for r in self.model.predict(frames, **self.kw):
            if r.keypoints is None or len(r.keypoints) == 0:
                xy.append(np.full((32, 2), np.nan))
                conf.append(np.zeros(32))
                continue
            best = int(np.argmax(r.boxes.conf.cpu().numpy())) if r.boxes is not None else 0
            xy.append(r.keypoints.xy[best].cpu().numpy())
            c = r.keypoints.conf
            conf.append(c[best].cpu().numpy() if c is not None else np.ones(32))
        return np.stack(xy), np.stack(conf)


@dataclass
class FitResult:
    H: np.ndarray | None          # pitch (m) -> image (px)
    n_points: int
    n_inliers: int
    reproj_px: float              # mean inlier reprojection error


def usable_keypoints(kp_xy: np.ndarray, kp_conf: np.ndarray, min_conf: float,
                     frame_wh: tuple[int, int]) -> np.ndarray:
    """Confident keypoints that lie inside the frame (the model also emits off-frame guesses)."""
    w, h = frame_wh
    x, y = kp_xy[:, 0], kp_xy[:, 1]
    return (kp_conf >= min_conf) & np.isfinite(x) & (x > 1) & (y > 1) & (x < w - 1) & (y < h - 1)


def fit_homography(kp_xy: np.ndarray, kp_conf: np.ndarray, pitch_m: np.ndarray, min_conf: float,
                   min_points: int, ransac_px: float, frame_wh: tuple[int, int]) -> FitResult:
    m = usable_keypoints(kp_xy, kp_conf, min_conf, frame_wh)
    n = int(m.sum())
    if n < min_points:
        return FitResult(None, n, 0, float("nan"))
    src, dst = pitch_m[m].astype(np.float32), kp_xy[m].astype(np.float32)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    if H is None:
        return FitResult(None, n, 0, float("nan"))
    inl = inl.ravel().astype(bool)
    proj = cv2.perspectiveTransform(src[inl][None], H)[0]
    err = float(np.linalg.norm(proj - dst[inl], axis=1).mean()) if inl.any() else float("nan")
    if inl.sum() < min_points:
        return FitResult(None, n, int(inl.sum()), err)
    return FitResult(H, n, int(inl.sum()), err)


def visible_anchor_mask(H: np.ndarray, anchors_m: np.ndarray, frame_wh: tuple[int, int],
                        slack: float = 0.5) -> np.ndarray:
    """Anchors that H puts in front of the camera (w > 0) and inside the frame, expanded by
    `slack` of its size on each side. Far-off anchors project unstably and wreck averages."""
    w_img, h_img = frame_wh
    homog = np.c_[anchors_m, np.ones(len(anchors_m))] @ H.T
    front = homog[:, 2] > 1e-9
    xy = homog[:, :2] / np.where(front, homog[:, 2], 1.0)[:, None]
    inside = ((xy[:, 0] > -slack * w_img) & (xy[:, 0] < (1 + slack) * w_img)
              & (xy[:, 1] > -slack * h_img) & (xy[:, 1] < (1 + slack) * h_img))
    return front & inside


def smooth_homographies(Hs: list[np.ndarray | None], anchors_m: np.ndarray, window: int,
                        frame_wh: tuple[int, int], cuts: list[int] | None = None,
                        min_anchors: int = 4) -> list[np.ndarray | None]:
    """Centred moving median of where the pitch anchors visible in frame i land in the image
    under each neighbouring frame's H, then refit H for frame i. Neighbours are in the same shot.
    A median, not a mean: one bad per-frame fit would otherwise drag every neighbour with it.
    Frames with no fit of their own borrow the nearest valid neighbour's visible anchors."""
    n = len(Hs)
    shot = np.zeros(n, dtype=int)
    for c in sorted(cuts or []):
        shot[c:] += 1
    out: list[np.ndarray | None] = []
    for i in range(n):
        lo, hi = max(0, i - window), min(n, i + window + 1)
        idx = [j for j in range(lo, hi) if Hs[j] is not None and shot[j] == shot[i]]
        if not idx:
            out.append(None)
            continue
        ref = i if Hs[i] is not None else min(idx, key=lambda j: abs(j - i))
        vis = visible_anchor_mask(Hs[ref], anchors_m, frame_wh)
        if vis.sum() < min_anchors:
            out.append(Hs[i])
            continue
        a = anchors_m[vis].astype(np.float64)
        pts = np.stack([cv2.perspectiveTransform(a[None], Hs[j])[0] for j in idx])
        H, _ = cv2.findHomography(a.astype(np.float32), np.median(pts, axis=0).astype(np.float32), 0)
        out.append(H)
    return out


def to_pitch(H: np.ndarray, xy_img: np.ndarray) -> np.ndarray:
    """Image px (N, 2) -> pitch metres (N, 2)."""
    if len(xy_img) == 0:
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(xy_img.reshape(1, -1, 2).astype(np.float64),
                                    np.linalg.inv(H))[0]


def to_image(H: np.ndarray, xy_m: np.ndarray) -> np.ndarray:
    """Pitch metres (N, 2) -> image px (N, 2)."""
    if len(xy_m) == 0:
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(xy_m.reshape(1, -1, 2).astype(np.float64), H)[0]
