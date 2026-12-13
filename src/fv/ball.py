"""Dedicated ball pipeline: sliced detection, one ball per frame, outlier rejection, gap filling.

Positions are image-pixel centres per frame; NaN where unknown. Status codes per frame:
0 = no ball, 1 = detected, 2 = interpolated.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import supervision as sv

NONE, DETECTED, INTERPOLATED = 0, 1, 2


class SlicedBallDetector:
    """Ball model run on overlapping tiles (sv.InferenceSlicer), so a ~10 px ball stays visible."""

    def __init__(self, weights: str, device: str, cfg: dict) -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.name = str(weights).rsplit("/", 1)[-1]
        slice_wh, overlap_wh = tuple(cfg["slice_wh"]), tuple(cfg["overlap_wh"])
        kw = {"imgsz": max(slice_wh), "conf": cfg["conf"], "device": device, "verbose": False}

        def callback(tiles: list[np.ndarray]) -> list[sv.Detections]:
            return [sv.Detections.from_ultralytics(r) for r in self.model.predict(tiles, **kw)]

        self.slicer = sv.InferenceSlicer(
            callback=callback, slice_wh=slice_wh, overlap_wh=overlap_wh,
            iou_threshold=cfg["nms_iou"], batch_size=cfg["slice_batch"])

    def __call__(self, frame: np.ndarray) -> sv.Detections:
        return self.slicer(frame)


def best_ball(candidates: list[sv.Detections]) -> tuple[np.ndarray, float]:
    """Most confident ball centre among all candidate detections, or (nan, nan), 0."""
    merged = sv.Detections.merge([c for c in candidates if len(c)]) if any(
        len(c) for c in candidates) else sv.Detections.empty()
    if len(merged) == 0:
        return np.array([np.nan, np.nan]), 0.0
    i = int(np.argmax(merged.confidence))
    x1, y1, x2, y2 = merged.xyxy[i]
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2]), float(merged.confidence[i])


def reject_outliers(xy: np.ndarray, max_step: float, window: int) -> np.ndarray:
    """Drop detections that sit far from their neighbours (false positives: heads, socks, logos).

    A point is kept if it is within `max_step` px per frame of gap from at least half of the valid
    neighbours within +/-`window` frames. Isolated points (no neighbours) are kept.
    """
    xy = xy.copy()
    valid = np.flatnonzero(~np.isnan(xy[:, 0]))
    keep = np.ones(len(valid), dtype=bool)
    for k, i in enumerate(valid):
        nb = valid[(np.abs(valid - i) <= window) & (valid != i)]
        if len(nb) == 0:
            continue
        dist = np.linalg.norm(xy[nb] - xy[i], axis=1)
        ok = dist <= max_step * np.abs(nb - i)
        keep[k] = ok.mean() >= 0.5
    xy[valid[~keep]] = np.nan
    return xy


def fill_gaps(xy: np.ndarray, max_gap: int, cuts: list[int] | None = None) -> np.ndarray:
    """Linear interpolation over gaps of at most `max_gap` frames, never across a shot cut."""
    xy = xy.copy()
    cuts = set(cuts or [])
    valid = np.flatnonzero(~np.isnan(xy[:, 0]))
    for a, b in itertools.pairwise(valid):
        gap = b - a - 1
        if gap == 0 or gap > max_gap or any(a < c <= b for c in cuts):
            continue
        t = (np.arange(a + 1, b) - a) / (b - a)
        xy[a + 1:b] = xy[a] + t[:, None] * (xy[b] - xy[a])
    return xy


@dataclass
class BallTrack:
    xy: np.ndarray        # (N, 2) final positions, NaN where unknown
    conf: np.ndarray      # (N,) detection confidence (0 for interpolated/none)
    status: np.ndarray    # (N,) NONE / DETECTED / INTERPOLATED

    def coverage(self) -> dict:
        n = len(self.status)
        return {"detected": float((self.status == DETECTED).mean()) if n else 0.0,
                "with_position": float((self.status != NONE).mean()) if n else 0.0}


def clean(raw_xy: np.ndarray, raw_conf: np.ndarray, cfg: dict, frame_h: int,
          cuts: list[int] | None = None) -> tuple[BallTrack, dict]:
    scale = frame_h / 720
    kept = reject_outliers(raw_xy, cfg["max_step_px_720"] * scale, cfg["outlier_window"])
    filled = fill_gaps(kept, cfg["max_gap_frames"], cuts)
    status = np.where(~np.isnan(kept[:, 0]), DETECTED,
                      np.where(~np.isnan(filled[:, 0]), INTERPOLATED, NONE))
    conf = np.where(status == DETECTED, raw_conf, 0.0)
    n = len(raw_xy)
    stats = {
        "raw": float((~np.isnan(raw_xy[:, 0])).mean()) if n else 0.0,
        "after_outliers": float((~np.isnan(kept[:, 0])).mean()) if n else 0.0,
        "after_fill": float((~np.isnan(filled[:, 0])).mean()) if n else 0.0,
        "rejected": int((~np.isnan(raw_xy[:, 0])).sum() - (~np.isnan(kept[:, 0])).sum()),
    }
    return BallTrack(filled, conf, status), stats
