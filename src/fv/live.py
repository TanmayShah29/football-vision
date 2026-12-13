"""Running match statistics, frame by frame.

The totals at frame i only count frames <= i. Their inputs are smoothed over a short centred window
(`metrics.smooth_seconds`), so a live version would lag by about half that window. Totals start when
tracking starts; the UI labels them that way.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

STATS = ("possession", "passes", "recoveries", "box_entries", "distance_m", "top_speed_kmh")


@dataclass
class LiveStats:
    values: dict[str, np.ndarray]           # stat -> (n_frames, 2) per team
    feed: list[dict] = field(default_factory=list)  # events: frame, team, kind, value


def in_box(xy: np.ndarray, defends_low: bool, length: float, width: float, box_len: float,
           box_w: float) -> np.ndarray:
    """Is the point inside the penalty area of the team that defends the low (x = 0) goal,
    or the high goal when `defends_low` is False?"""
    x = xy[:, 0] if defends_low else length - xy[:, 0]
    y0, y1 = (width - box_w) / 2, (width + box_w) / 2
    return (x >= 0) & (x <= box_len) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)


def sustained(frame: np.ndarray, track: np.ndarray, speed: np.ndarray, k: int) -> np.ndarray:
    """Per detection, the speed its track held for the last `k` frames in a row (their minimum).
    NaN where the track is shorter, has a gap, or comes within `k` frames of a rejected sample:
    a spike from a position jump is not a top speed."""
    out = np.full(len(speed), np.nan)
    for t in np.unique(track[track >= 0]):
        r = np.flatnonzero(track == t)
        r = r[np.argsort(frame[r])]
        f, s = frame[r], speed[r]
        bad = f[~np.isfinite(s)]
        for j in range(k - 1, len(r)):
            near = len(bad) and np.abs(bad - f[j]).min() <= 2 * k
            if f[j] - f[j - k + 1] == k - 1 and not near:
                out[r[j]] = s[j - k + 1:j + 1].min()
    return out


def compute(n: int, fps: float, possession_team: np.ndarray, events: list[dict],
            row_frame: np.ndarray, row_team: np.ndarray, row_speed: np.ndarray,
            ball_xy: np.ndarray, defends_low: dict[int, bool], pitch: tuple[float, float],
            box: tuple[float, float], sprint_kmh: float,
            sprint_frames: int, row_track: np.ndarray) -> LiveStats:
    """Cumulative per-team stats. `row_*` are per-detection arrays (players only, valid speed
    or NaN). `defends_low[t]`: team t defends the x = 0 goal."""
    length, width = pitch
    v = {k: np.zeros((n, 2)) for k in STATS}
    feed: list[dict] = []

    # possession share so far
    for t in (0, 1):
        own = np.cumsum(possession_team == t)
        known = np.cumsum(possession_team >= 0)
        v["possession"][:, t] = np.where(known > 0, own / np.maximum(known, 1), 0.5)

    # passes and recoveries from possession changes
    inc = {k: np.zeros((n, 2)) for k in ("passes", "recoveries")}
    for e in events:
        f, to, frm = e["frame"], e["to_team"], e["from_team"]
        if to not in (0, 1) or frm < 0:
            continue
        if frm == to:
            inc["passes"][f, to] += 1
            feed.append({"frame": f, "team": to, "kind": "pass", "value": 0.0})
        else:
            inc["recoveries"][f, to] += 1
            feed.append({"frame": f, "team": to, "kind": "recovery", "value": 0.0})
    v |= {k: np.cumsum(x, axis=0) for k, x in inc.items()}

    # box entries: the ball enters the opponents' penalty area while a team has possession. One
    # attack counts once: the ball has to be seen outside the area for a second to count again.
    if defends_low:
        entries = np.zeros((n, 2))
        armed, outside = {0: True, 1: True}, {0: 0, 1: 0}
        for i in range(n):
            if not np.isfinite(ball_xy[i]).all():
                continue
            for t in (0, 1):
                if not in_box(ball_xy[i][None], defends_low[1 - t], length, width, *box)[0]:
                    outside[t] += 1
                    armed[t] = armed[t] or outside[t] >= fps
                    continue
                outside[t] = 0
                if armed[t] and possession_team[i] == t:
                    armed[t] = False
                    entries[i, t] += 1
                    feed.append({"frame": i, "team": t, "kind": "box_entry", "value": 0.0})
        v["box_entries"] = np.cumsum(entries, axis=0)

    # distance and top speed from per-player speeds
    dist_inc = np.zeros((n, 2))
    top = np.zeros((n, 2))
    ok = np.isfinite(row_speed) & np.isin(row_team, (0, 1))
    np.add.at(dist_inc, (row_frame[ok], row_team[ok]), row_speed[ok] / 3.6 / fps)
    held = sustained(row_frame, row_track, row_speed, round(fps / 2))
    okh = ok & np.isfinite(held)
    np.maximum.at(top, (row_frame[okh], row_team[okh]), held[okh])
    v["distance_m"] = np.cumsum(dist_inc, axis=0)
    v["top_speed_kmh"] = np.maximum.accumulate(top, axis=0)

    # sprints for the feed: a track at >= sprint_kmh for sprint_frames in a row
    run: dict[int, int] = {}
    order = np.argsort(row_frame, kind="stable")
    bounds = np.searchsorted(row_frame[order], np.arange(n + 1))
    for f in range(n):
        rows = order[bounds[f]:bounds[f + 1]]
        seen = set()
        for r in rows:
            t = int(row_track[r])
            seen.add(t)
            if np.isfinite(row_speed[r]) and row_speed[r] >= sprint_kmh and row_team[r] in (0, 1):
                run[t] = run.get(t, 0) + 1
                if run[t] == sprint_frames:
                    feed.append({"frame": f, "team": int(row_team[r]), "kind": "sprint",
                                 "value": float(row_speed[r])})
            else:
                run[t] = 0
        run = {t: k for t, k in run.items() if t in seen and k}
    feed.sort(key=lambda e: e["frame"])
    return LiveStats(v, feed)


def clock_seconds(text: str | int | None) -> int | None:
    """"41:42" -> 2502, empty -> None. YAML already reads an unquoted 41:42 as 2502."""
    if text is None or isinstance(text, int):
        return text
    if not text.strip():
        return None
    m = re.fullmatch(r"(\d{1,3}):([0-5]\d)", text.strip())
    if not m:
        raise ValueError(f"{text!r} is not minutes:seconds")
    return int(m[1]) * 60 + int(m[2])


def clock_text(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"
