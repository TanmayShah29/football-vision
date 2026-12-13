"""Per-player speed and distance from pitch positions, and team possession.

Positions come from the homography (metres). Each track's path is gap-filled, then speed is the
Savitzky-Golay derivative (a local quadratic fit's slope) over a ~2 s window. On the test clip,
fixed pitch landmarks show an apparent speed of 1.2 km/h median with this window (2.3 km/h at
1 s, 22 km/h from raw frame-to-frame steps), which is the noise floor. Speeds above a human cap
come from tracking glitches (an ID jumping between players); they are marked invalid (NaN),
counted, and left out of distance rather than clipped.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrackPath:
    frames: np.ndarray     # (T,) frame indices, increasing
    xy: np.ndarray         # (T, 2) metres, NaN where unknown


def group_tracks(frame_idx: np.ndarray, tracker_id: np.ndarray, xy: np.ndarray,
                 keep: np.ndarray) -> dict[int, TrackPath]:
    """Split flat per-detection arrays into one path per track (rows where `keep`)."""
    paths: dict[int, list] = defaultdict(list)
    for f, t, p, k in zip(frame_idx, tracker_id, xy, keep, strict=True):
        if k and t >= 0:
            paths[int(t)].append((int(f), p))
    out = {}
    for t, rows in paths.items():
        rows.sort(key=lambda r: r[0])
        out[t] = TrackPath(np.array([r[0] for r in rows]), np.array([r[1] for r in rows], float))
    return out


def smooth_path(xy: np.ndarray, window: int, poly: int) -> np.ndarray:
    """Interpolate NaN gaps, then Savitzky-Golay. Short paths fall back to a shorter window."""
    from scipy.signal import savgol_filter

    xy = xy.copy()
    for k in range(2):
        v = xy[:, k]
        ok = np.isfinite(v)
        if ok.sum() == 0:
            return xy
        v[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), v[ok])
    w = min(window, len(xy) if len(xy) % 2 else len(xy) - 1)
    if w <= poly:
        return xy
    return savgol_filter(xy, w, poly, axis=0)


@dataclass
class TrackMotion:
    frames: np.ndarray
    xy: np.ndarray          # smoothed, metres
    speed_kmh: np.ndarray   # per frame; NaN where above the cap (invalid)
    distance_m: float       # integral of valid speed
    max_speed_kmh: float    # max valid speed
    invalid_frames: int


def motion(path: TrackPath, fps: float, window: int, poly: int, cap_kmh: float,
           max_gap: int = 5) -> TrackMotion:
    """Speed along a track, computed separately on each stretch without a gap longer than
    `max_gap` frames (a track seen again after a cut or occlusion is not one continuous run)."""
    from scipy.signal import savgol_filter

    n = len(path.frames)
    xy = np.full((n, 2), np.nan)
    speed = np.full(n, np.nan)
    if n == 0:
        return TrackMotion(path.frames, xy, speed, 0.0, 0.0, 0)
    breaks = np.flatnonzero(np.diff(path.frames) > max_gap) + 1
    dist, invalid_n = 0.0, 0
    for seg in np.split(np.arange(n), breaks):
        frames, raw = path.frames[seg], path.xy[seg]
        if not np.isfinite(raw).all(axis=1).any():  # never located: no position, no speed
            continue
        xy[seg] = smooth_path(raw, window, poly)
        m = len(seg)
        w = min(window, m if m % 2 else m - 1)
        if w <= poly:
            continue
        # resample to every frame so the derivative is per frame, then back to the track's frames
        full = np.arange(frames[0], frames[-1] + 1)
        filled = np.c_[np.interp(full, frames, smooth_path(raw, 1, 0)[:, 0]),
                       np.interp(full, frames, smooth_path(raw, 1, 0)[:, 1])]
        wf = min(window, len(full) if len(full) % 2 else len(full) - 1)
        vel = savgol_filter(filled, wf, poly, deriv=1, delta=1 / fps, axis=0)
        v = np.linalg.norm(vel, axis=1)[frames - frames[0]] * 3.6
        bad = v > cap_kmh
        v[bad] = np.nan
        invalid_n += int(bad.sum())
        speed[seg] = v
        dt = np.r_[np.diff(frames), 1] / fps
        ok = ~bad
        dist += float(np.sum(v[ok] / 3.6 * dt[ok]))
    vmax = float(np.nanmax(speed)) if np.isfinite(speed).any() else 0.0
    return TrackMotion(path.frames, xy, speed, dist, vmax, invalid_n)


# --- possession ---------------------------------------------------------------

@dataclass
class Possession:
    player: np.ndarray      # (N,) tracker_id in possession, -1 = loose / unknown
    team: np.ndarray        # (N,) team of the last possessor (carried while loose), -1 = none yet
    events: list[dict] = field(default_factory=list)  # possession changes


def possession(ball_xy: np.ndarray, people: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
               radius_m: float, confirm_frames: int) -> Possession:
    """`people[i]` = (tracker_ids, teams, xy metres) of outfield players + goalkeepers in frame i.

    The closest player within `radius_m` of the ball is the candidate. Possession switches to a new
    player only after they are the candidate for `confirm_frames` consecutive frames (hysteresis:
    a ball rolling past someone doesn't count). While the ball is loose, the last team keeps it.
    """
    n = len(ball_xy)
    player = np.full(n, -1)
    team = np.full(n, -1)
    cur_p, cur_t, cand, streak = -1, -1, -1, 0
    events = []
    for i in range(n):
        tids, teams, xy = people[i]
        c = -1
        if np.isfinite(ball_xy[i]).all() and len(tids):
            d = np.linalg.norm(xy - ball_xy[i], axis=1)
            d[~np.isfinite(d)] = np.inf
            j = int(np.argmin(d))
            if d[j] <= radius_m:
                c = j
        if c >= 0:
            tid = int(tids[c])
            streak = streak + 1 if tid == cand else 1
            cand = tid
            if tid != cur_p and streak >= confirm_frames:
                start = i - confirm_frames + 1
                events.append({"frame": start, "from_player": cur_p, "to_player": tid,
                               "from_team": cur_t, "to_team": int(teams[c])})
                cur_p, cur_t = tid, int(teams[c])
                player[start:i + 1], team[start:i + 1] = cur_p, cur_t
        else:
            cand, streak = -1, 0
        player[i] = cur_p if c >= 0 and int(tids[c]) == cur_p else -1
        team[i] = cur_t
    return Possession(player, team, events)


def drop_touches(pos: Possession, min_frames: int) -> Possession:
    """Remove spells where a team has the ball for under `min_frames` between two spells of the
    other team: a touch or the ball passing a defender's feet, not a turnover."""
    events = [dict(e) for e in pos.events]
    player, team = pos.player.copy(), pos.team.copy()
    i = 1
    while i < len(events):
        e = events[i]
        j = i
        while j < len(events) and events[j]["to_team"] == e["to_team"]:
            j += 1
        back = j < len(events) and events[j]["to_team"] == e["from_team"]
        if e["from_team"] >= 0 and e["from_team"] != e["to_team"] and back \
                and events[j]["frame"] - e["frame"] < min_frames:
            a, b = e["frame"], events[j]["frame"]
            team[a:b], player[a:b] = e["from_team"], -1
            events[j] |= {"from_player": e["from_player"], "from_team": e["from_team"]}
            same = events[j]["to_player"] == e["from_player"]
            del events[i:j + same]
            continue
        i = j
    return Possession(player, team, events)


def split_unseen(pos: Possession, seen: np.ndarray) -> Possession:
    """Forget who had the ball before any change that wasn't watched from the last touch to the
    first (a close-up in between): it can't be called a pass or a ball win."""
    events = []
    for e in pos.events:
        held = np.flatnonzero(pos.player[:e["frame"]] == e["from_player"])
        ok = e["from_player"] >= 0 and len(held) and seen[held[-1]:e["frame"] + 1].all()
        events.append(dict(e) if ok else {**e, "from_player": -1, "from_team": -1})
    return Possession(pos.player, pos.team, events)


def last_carrier(pos: Possession, seen: np.ndarray) -> np.ndarray:
    """The last player on the ball at every watched frame, until someone else gets it."""
    out = np.full(len(seen), -1)
    ends = [e["frame"] for e in pos.events[1:]] + [len(seen)]
    for e, end in zip(pos.events, ends, strict=True):
        out[e["frame"]:end] = e["to_player"]
    out[~seen] = -1
    return out


def close_gaps(player: np.ndarray, carrier: np.ndarray) -> np.ndarray:
    """Fill frames between two touches of the same player: they kept the ball in between."""
    out = player.copy()
    idx = np.flatnonzero(player >= 0)
    for a, b in itertools.pairwise(idx):
        if b - a > 1 and player[a] == player[b] and (carrier[a:b] == player[a]).all():
            out[a:b] = player[a]
    return out


def possession_share(team: np.ndarray) -> dict[int, float]:
    known = team[team >= 0]
    if len(known) == 0:
        return {0: 0.0, 1: 0.0}
    return {k: float((known == k).mean()) for k in (0, 1)}
