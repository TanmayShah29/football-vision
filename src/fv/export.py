"""Export helpers: a smooth virtual camera for the 9:16 crop, the vertical layout, and picking the
most eventful window of a processed clip."""

from __future__ import annotations

import itertools

import numpy as np


def _fill(x: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    if not ok.any():
        return np.zeros_like(x)
    out = x.copy()
    out[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), x[ok])
    return out


def follow_x(ball_x: np.ndarray, people_x: np.ndarray, frame_w: int, crop_w: int, fps: float,
             smooth_s: float, max_pan_px_s: float) -> np.ndarray:
    """Left edge of the crop per frame: centred on the ball (players' median where the ball is
    unknown), smoothed both ways, pan speed capped, kept inside the frame."""
    target = np.where(np.isfinite(ball_x), ball_x, people_x)
    target = _fill(target)
    k = max(1, round(smooth_s * fps))
    kernel = np.exp(-0.5 * (np.arange(-2 * k, 2 * k + 1) / k) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(target, 2 * k, mode="edge")
    c = np.convolve(padded, kernel, mode="valid")
    step = max_pan_px_s / fps
    for i in range(1, len(c)):
        c[i] = c[i - 1] + np.clip(c[i] - c[i - 1], -step, step)
    return np.clip(c - crop_w / 2, 0, frame_w - crop_w)


def window_scores(n: int, fps: float, moments: list[dict], offside_ok: np.ndarray,
                  ball_speed: np.ndarray, final_third: np.ndarray) -> np.ndarray:
    """Per-frame interest: callouts (weighted by kind), trusted offside line, fast ball, ball in a
    final third. Used to pick the best window; general, no clip-specific input."""
    s = np.zeros(n)
    w = {"won_ball": 3.0, "long_pass": 2.0, "sprint": 1.5}
    for m in moments:
        a = m["frame"]
        s[a:a + round(2 * fps)] += w.get(m["kind"], 1.0)
    s += 0.5 * offside_ok
    s += np.clip(np.nan_to_num(ball_speed) / 60.0, 0, 1)
    s += 0.5 * final_third
    return s


def best_window(scores: np.ndarray, length: int) -> tuple[int, int]:
    if len(scores) <= length:
        return 0, len(scores)
    c = np.convolve(scores, np.ones(length), mode="valid")
    a = int(np.argmax(c))
    return a, a + length


def wide_shots(cuts: list[int], looks_wide: np.ndarray, window: int, min_frac: float
               ) -> np.ndarray:
    """Frames on the wide main camera: at least `min_frac` of the `window` frames around them, in
    the same shot, look wide. Runs shorter than `window` are dropped. Works inside a shot too, so
    a replay wipe that isn't a hard cut doesn't spoil the good part."""
    n = len(looks_wide)
    out = np.zeros(n, bool)
    for a, b in itertools.pairwise([0, *sorted(c for c in cuts if 0 < c < n), n]):
        c = np.r_[0, np.cumsum(looks_wide[a:b])]
        i = np.arange(b - a)
        lo, hi = np.maximum(i - window // 2, 0), np.minimum(i + window // 2 + 1, b - a)
        ok = (c[hi] - c[lo]) / (hi - lo) >= min_frac
        edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
        for s, e in zip(edges[::2], edges[1::2], strict=True):
            out[a + s:a + e] = e - s >= window
    return out
