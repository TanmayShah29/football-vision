"""Offside line (a visual estimate, not a refereeing decision).

Pitch x runs 0..length. A team "defends low" if its goal is at x = 0.
Per frame: the defending team is the one without possession. Its second-last player (counting the
goalkeeper) sets the line. If its goalkeeper isn't visible, the goalkeeper is assumed to be behind
everyone, so the last visible outfield defender is the second-last. An attacker is flagged when
they are in the opponents' half and closer to the goal line than both the line and the ball.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def defending_low(gk_x_by_team: dict[int, list[float]], team_x: dict[int, list[float]],
                  half_x: float) -> dict[int, bool]:
    """Which team defends the x = 0 goal. Every sighting of a goalkeeper is a vote for
    their team defending that end (single keeper tracks are often given the wrong team in a
    crowded box). With no keeper seen, the team whose players stand deeper on average (lower x)
    is assumed to defend low."""
    votes = {0: 0, 1: 0}
    for t, xs in gk_x_by_team.items():
        low_n = int(np.sum(np.asarray(xs) < half_x))
        votes[t] += low_n
        votes[1 - t] += len(xs) - low_n
    if votes[0] != votes[1]:
        low = max(votes, key=votes.get)
    else:
        means = {t: float(np.mean(xs)) for t, xs in team_x.items() if xs}
        if len(means) < 2:
            return {}
        low = min(means, key=means.get)
    return {low: True, 1 - low: False}


def keepers_by_end(gk_x: dict[int, np.ndarray], defends_low: dict[int, bool],
                   half_x: float) -> dict[int, int]:
    """Each goalkeeper track joins the team defending the end it stands at."""
    team_low = next((t for t, v in defends_low.items() if v), None)
    if team_low is None:
        return {}
    return {g: team_low if np.median(x) < half_x else 1 - team_low
            for g, x in gk_x.items() if len(x)}


@dataclass
class FrameOffside:
    line_x: float               # NaN if unknown
    defending_team: int         # -1 if unknown
    flagged: np.ndarray         # bool per given attacker row


def frame_offside(def_x: np.ndarray, def_is_gk: np.ndarray, att_x: np.ndarray, ball_x: float,
                  defends_low: bool, length: float) -> tuple[float, np.ndarray]:
    """Line x and attacker flags for one frame. Works in 'attack towards x = 0' space by mirroring
    when the defending team's goal is at x = length."""
    if len(def_x) == 0:
        return float("nan"), np.zeros(len(att_x), bool)
    f = (lambda x: x) if defends_low else (lambda x: length - x)
    d, a, b = f(np.asarray(def_x, float)), f(np.asarray(att_x, float)), f(ball_x)
    order = np.sort(d)
    if def_is_gk.any():
        second_last = order[1] if len(order) > 1 else np.nan
    else:
        second_last = order[0]  # goalkeeper assumed behind everyone
    if not np.isfinite(second_last):
        return float("nan"), np.zeros(len(att_x), bool)
    limit = min(second_last, b) if np.isfinite(b) else second_last
    flagged = (a < limit) & (a < length / 2)
    line = float(second_last if defends_low else length - second_last)
    return line, flagged


def receiver_offside(receiver_x: float, line_x: float, ball_x: float, defends_low: bool,
                     length: float) -> bool:
    """At the moment of a pass: is the receiver in the opponents' half and nearer the defending
    goal line than both the second-last defender and the ball?"""
    f = (lambda x: x) if defends_low else (lambda x: length - x)
    r, ln, b = f(receiver_x), f(line_x), f(ball_x)
    limit = min(ln, b) if np.isfinite(b) else ln
    return bool(r < limit and r < length / 2)


def visible_depth(H: np.ndarray, frame_wh: tuple[int, int], length: float, width: float,
                  defends_low: bool, grid: int = 24) -> float:
    """How far towards the defending team's goal line the camera sees (pitch x, metres): the
    goal-ward-most point of the frame that lands on the pitch. A defender deeper than this would
    be off-screen, so a line close to it can't be trusted."""
    from fv.pitch import to_pitch

    w, h = frame_wh
    gx, gy = np.meshgrid(np.linspace(0, w - 1, grid), np.linspace(0, h - 1, grid))
    p = to_pitch(H, np.c_[gx.ravel(), gy.ravel()])
    on = (p[:, 0] >= 0) & (p[:, 0] <= length) & (p[:, 1] >= 0) & (p[:, 1] <= width)
    if not on.any():
        return float("nan")
    return float(p[on, 0].min() if defends_low else p[on, 0].max())


def smooth_line(line_x: np.ndarray, window: int) -> np.ndarray:
    """Centred median over +/- window frames, ignoring NaN."""
    out = np.full_like(line_x, np.nan)
    for i in range(len(line_x)):
        w = line_x[max(0, i - window):i + window + 1]
        w = w[np.isfinite(w)]
        if len(w) and np.isfinite(line_x[i]):
            out[i] = np.median(w)
    return out
