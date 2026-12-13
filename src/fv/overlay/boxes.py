"""Layer: optional team-coloured ground markers under every person (`markers` layer) and tracker
IDs (`ids` layer). Both are off in the default output: the HUD marks only the players that carry
information (ball carrier, nearest opponent)."""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from fv.detect import split_ball
from fv.overlay.style import draw_text, hex_bgr, px

TEAM_A, TEAM_B, REFEREE, UNKNOWN = 0, 1, 2, 3


class BoxesLayer:
    def __init__(self, cfg: dict, draw_ball: bool = True,
                 teams: dict[int, int] | None = None, ids: bool = False,
                 markers: bool = False) -> None:
        ov = cfg["overlay"]
        classes = cfg["models"]["player"]["classes"]
        self.ball_id, self.ref_id = classes["ball"], classes["referee"]
        self.teams, self.ids, self.draw_ball, self.markers = teams, ids, draw_ball, markers
        if teams is None:
            self.class_colors = {v: hex_bgr(ov["class_colors"][k]) for k, v in classes.items()}
        self.colors = {TEAM_A: hex_bgr(ov["team_colors"][0]), TEAM_B: hex_bgr(ov["team_colors"][1]),
                       REFEREE: hex_bgr(ov["referee_marker_color"]),
                       UNKNOWN: hex_bgr(ov["unknown_color"])}
        self.disc_alpha, self.arc_alpha = ov["marker_disc_alpha"], ov["marker_arc_alpha"]
        self.team_names = ov["team_names"]

    def groups(self, people: sv.Detections) -> np.ndarray:
        """Colour group per person: TEAM_A / TEAM_B / REFEREE / UNKNOWN."""
        tids = people.tracker_id if people.tracker_id is not None else np.full(len(people), -1)
        out = np.full(len(people), UNKNOWN)
        for k, (t, c) in enumerate(zip(tids, people.class_id, strict=True)):
            if c == self.ref_id:
                out[k] = REFEREE
            elif self.teams is not None and int(t) in self.teams:
                out[k] = self.teams[int(t)]
        return out

    def _color(self, g: int, cls: int):
        return self.colors[g] if self.teams is not None else self.class_colors[int(cls)]

    def __call__(self, frame: np.ndarray, dets: sv.Detections) -> np.ndarray:
        people, ball = split_ball(dets, self.ball_id)
        groups = self.groups(people)
        if self.markers:
            frame = self._markers(frame, people, groups)
        if self.ids and people.tracker_id is not None:
            for (x1, _, x2, y2), t, g in zip(people.xyxy, people.tracker_id, groups, strict=True):
                draw_text(frame, f"{t}", (int((x1 + x2) / 2) - 6, int(y2) + 6), 11,
                          self.colors[int(g)])
        if self.draw_ball:
            for x1, y1, x2, y2 in ball.xyxy:
                cv2.circle(frame, (int((x1 + x2) / 2), int((y1 + y2) / 2)), 9, (255, 255, 255),
                           2, cv2.LINE_AA)
        return frame

    def _markers(self, frame: np.ndarray, people: sv.Detections, groups: np.ndarray):
        disc, arc = frame.copy(), frame.copy()
        for (x1, _, x2, y2), g, c in zip(people.xyxy, groups, people.class_id, strict=True):
            if self.teams is not None and g == UNKNOWN:
                continue
            col = self._color(int(g), int(c))
            w = x2 - x1
            centre, axes = (int((x1 + x2) / 2), int(y2)), (max(int(w * 0.62), px(8)),
                                                            max(int(w * 0.2), px(3)))
            cv2.ellipse(disc, centre, axes, 0, 0, 360, col, -1, cv2.LINE_AA)
            cv2.ellipse(arc, centre, axes, 0, -30, 210, col, px(2), cv2.LINE_AA)
        frame = cv2.addWeighted(disc, self.disc_alpha, frame, 1 - self.disc_alpha, 0)
        frame = cv2.addWeighted(arc, self.arc_alpha, frame, 1 - self.arc_alpha, 0)
        return frame
