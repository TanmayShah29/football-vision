"""Notable moments found from metrics alone (no clip-specific input): a team winning the ball, a
sprint, a long pass. Then a scheduler keeps callouts sparse: one at a time, with a cooldown."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Moment:
    frame: int      # first frame the callout shows
    track: int      # player it is attached to
    team: int
    kind: str       # won_ball | sprint | long_pass
    value: float    # km/h for sprints, metres for passes, 0 otherwise
    priority: int


PRIORITY = {"won_ball": 3, "long_pass": 2, "sprint": 1}


def won_ball(events: list[dict]) -> list[Moment]:
    return [Moment(e["frame"], e["to_player"], e["to_team"], "won_ball", 0.0, PRIORITY["won_ball"])
            for e in events if e["from_team"] >= 0 and e["to_team"] != e["from_team"]]


def long_passes(events: list[dict], player: np.ndarray, ball_xy: np.ndarray,
                min_m: float) -> list[Moment]:
    """Same-team possession change where the ball travelled at least `min_m` between the passer's
    last touch and the receiver's first. Attached to the passer, shown from the pass."""
    out = []
    for e in events:
        if e["from_team"] != e["to_team"] or e["from_player"] < 0:
            continue
        held = np.flatnonzero(player[:e["frame"]] == e["from_player"])
        if not len(held):
            continue
        a, b = ball_xy[held[-1]], ball_xy[e["frame"]]
        if np.isfinite(a).all() and np.isfinite(b).all():
            d = float(np.linalg.norm(b - a))
            if d >= min_m:
                out.append(Moment(int(held[-1]), e["from_player"], e["from_team"], "long_pass",
                                  d, PRIORITY["long_pass"]))
    return out


def sprints(frames: np.ndarray, speed_kmh: np.ndarray, track: int, team: int,
            min_kmh: float, min_frames: int) -> list[Moment]:
    """Runs of at least `min_frames` consecutive frames at or above `min_kmh` (one per run). A run
    next to a sample discarded as a tracking glitch (NaN) is treated as part of the glitch."""
    fast = np.isfinite(speed_kmh) & (speed_kmh >= min_kmh)
    out, i, n = [], 0, len(fast)
    while i < n:
        if fast[i]:
            j = i
            while j + 1 < n and fast[j + 1] and frames[j + 1] == frames[j] + 1:
                j += 1
            glitch = (i > 0 and np.isnan(speed_kmh[i - 1])) or (j + 1 < n
                                                                  and np.isnan(speed_kmh[j + 1]))
            if j - i + 1 >= min_frames and not glitch:
                out.append(Moment(int(frames[i]), track, team, "sprint",
                                  float(np.nanmax(speed_kmh[i:j + 1])), PRIORITY["sprint"]))
            i = j + 1
        else:
            i += 1
    return out


def schedule(moments: list[Moment], show_frames: int, cooldown_frames: int) -> list[Moment]:
    """Greedy by time; a moment that would overlap the previous callout (plus cooldown) is dropped,
    unless it outranks it and starts within the first half of it, in which case it replaces it."""
    kept: list[Moment] = []
    for m in sorted(moments, key=lambda m: (m.frame, -m.priority)):
        if not kept or m.frame >= kept[-1].frame + show_frames + cooldown_frames:
            kept.append(m)
        elif m.priority > kept[-1].priority and m.frame < kept[-1].frame + show_frames // 2:
            kept[-1] = m
    return kept
