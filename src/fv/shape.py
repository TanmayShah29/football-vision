"""Team shape from the players in view: width, defensive line height and average speed per team."""

from __future__ import annotations

import numpy as np


def team_shape(frame_rows: list[np.ndarray], xy: np.ndarray, speed: np.ndarray, team: np.ndarray,
               is_gk: np.ndarray, defends_low: dict[int, bool], length: float,
               min_players: int = 4) -> dict[str, np.ndarray]:
    """Arrays (n_frames, 2), NaN where a team has fewer than `min_players` located outfielders.

    width_m: sideways distance between the widest players. line_m: distance from the team's own
    goal line to its second-deepest outfielder (one straggler doesn't move the line).
    speed_kmh: mean speed."""
    n = len(frame_rows)
    out = {k: np.full((n, 2), np.nan) for k in ("width_m", "line_m", "speed_kmh")}
    located = np.isfinite(xy).all(axis=1) & ~is_gk
    for i, rows in enumerate(frame_rows):
        for t in (0, 1):
            r = rows[located[rows] & (team[rows] == t)]
            if len(r) < min_players:
                continue
            out["width_m"][i, t] = np.ptp(xy[r, 1])
            if t in defends_low:
                x = xy[r, 0] if defends_low[t] else length - xy[r, 0]
                out["line_m"][i, t] = max(0.0, np.sort(x)[1])
            if np.isfinite(speed[r]).any():
                out["speed_kmh"][i, t] = np.nanmean(speed[r])
    return out


def steady(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing median over the last `window` known frames' values, held through unknown frames:
    what a live screen would show. NaN only before the first known value."""
    out = np.full_like(x, np.nan, dtype=float)
    for k in range(x.shape[1]):
        last, recent = np.nan, []
        for i, v in enumerate(x[:, k]):
            if np.isfinite(v):
                recent = [*recent[-(window - 1):], v]
                last = float(np.median(recent))
            else:
                recent = []
            out[i, k] = last
    return out


def lead_in(x: np.ndarray, longest: int) -> np.ndarray:
    """Start a series with its first reading when that comes within `longest` frames, so the
    screen isn't blank while the first measurements settle."""
    known = np.isfinite(x.reshape(len(x), -1)).all(axis=1)
    first = int(np.argmax(known))
    out = x.copy()
    if known.any() and first <= longest:
        out[:first] = x[first]
    return out


def space_leads(share: np.ndarray, margin: float) -> list[dict]:
    """Events when a team takes over most of the space in view: its share passes 50% + `margin`
    after the other team last held such a lead."""
    feed, lead = [], -1
    for i, s in enumerate(share):
        if not np.isfinite(s):
            continue
        now = 0 if s >= 0.5 + margin else 1 if s <= 0.5 - margin else lead
        if now != lead:
            feed.append({"frame": i, "team": now, "kind": "space", "value": float(max(s, 1 - s))})
            lead = now
    return feed


def line_moves(line: np.ndarray, frames_back: int, min_m: float, max_line_m: float) -> list[dict]:
    """Events when a defensive line moves at least `min_m` within `frames_back` frames, at most
    one per `frames_back`. Lines beyond `max_line_m` are ignored: the team is attacking and its
    last defenders are probably out of view."""
    feed = []
    for t in (0, 1):
        ref, last = 0, -frames_back
        for i in range(len(line)):
            ref = max(ref, i - frames_back)
            d = line[i, t] - line[ref, t]
            if (np.isfinite(d) and abs(d) >= min_m and i - last >= frames_back
                    and line[i, t] <= max_line_m):
                feed.append({"frame": i, "team": t, "kind": "line_up" if d > 0 else "line_back",
                             "value": float(line[i, t])})
                ref = last = i
    return feed
