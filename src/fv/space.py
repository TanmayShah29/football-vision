"""Space control: which team reaches each patch of grass first (a simple pitch-control model)."""

from __future__ import annotations

import numpy as np


def grid(length: float, width: float, step: float) -> tuple[np.ndarray, tuple[int, int]]:
    """Cell centres as (n, 2) metres and the (rows, cols) shape."""
    nx, ny = round(length / step), round(width / step)
    x = (np.arange(nx) + 0.5) * length / nx
    y = (np.arange(ny) + 0.5) * width / ny
    gx, gy = np.meshgrid(x, y)
    return np.c_[gx.ravel(), gy.ravel()], (ny, nx)


def control(cells: np.ndarray, xy: np.ndarray, vel: np.ndarray, team: np.ndarray,
            lookahead_s: float, softness_m: float) -> np.ndarray:
    """Per cell, team 0's control in [0, 1] from the two teams' nearest players, each moved
    `lookahead_s` along their velocity (m/s). NaN when a team has no located player."""
    ok = np.isfinite(xy).all(axis=1)
    pos = xy + np.nan_to_num(vel) * lookahead_s
    near = []
    for t in (0, 1):
        p = pos[ok & (team == t)]
        if not len(p):
            return np.full(len(cells), np.nan)
        near.append(np.linalg.norm(cells[:, None] - p[None], axis=2).min(axis=1))
    return 1 / (1 + np.exp(np.clip((near[0] - near[1]) / softness_m, -50, 50)))


def visible(cells: np.ndarray, H: np.ndarray, frame_wh: tuple[int, int]) -> np.ndarray:
    """Cells the camera can see. H maps pitch metres to image px."""
    if np.isnan(H).any():
        return np.zeros(len(cells), bool)
    p = np.c_[cells, np.ones(len(cells))] @ H.T
    front = p[:, 2] > 1e-9
    z = np.where(front, p[:, 2], 1.0)
    u, v = p[:, 0] / z, p[:, 1] / z
    return front & (u >= 0) & (u < frame_wh[0]) & (v >= 0) & (v < frame_wh[1])


def velocities(frame: np.ndarray, track: np.ndarray, xy: np.ndarray, fps: float,
               max_gap: int = 5) -> np.ndarray:
    """Per-detection velocity (m/s) by differences along each track; NaN across gaps."""
    vel = np.full_like(xy, np.nan)
    order = np.lexsort((frame, track))
    a, b = order[:-1], order[1:]
    dt = frame[b] - frame[a]
    ok = (track[a] == track[b]) & (track[a] >= 0) & (dt > 0) & (dt <= max_gap)
    vel[b[ok]] = (xy[b[ok]] - xy[a[ok]]) / (dt[ok, None] / fps)
    return vel


UNSEEN = 255


def pack(c: np.ndarray) -> np.ndarray:
    """Control in [0, 1] (NaN = unseen) as one byte per cell, so a full match fits in memory."""
    return np.where(np.isfinite(c), np.round(np.nan_to_num(c) * 254), UNSEEN).astype(np.uint8)


def unpack(b: np.ndarray) -> np.ndarray:
    return np.where(b == UNSEEN, np.nan, b / 254.0)
