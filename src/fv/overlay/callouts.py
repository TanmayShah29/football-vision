"""Layer: short callouts for notable moments ("Team B · won the ball", "29 km/h sprint"),
attached above the player, fading in and out. Which moments show is decided by fv.moments."""

from __future__ import annotations

import numpy as np
import supervision as sv

from fv.overlay.stats import PANEL
from fv.overlay.style import card, draw_text, hex_bgr, px, text_size

FADE = 6  # frames


def label(m: dict, team_names: list[str]) -> tuple[str, str]:
    team = team_names[m["team"]] if m["team"] in (0, 1) else ""
    if m["kind"] == "won_ball":
        return team, "won the ball"
    if m["kind"] == "sprint":
        return team, f"{m['value']:.0f} km/h sprint"
    return team, f"{m['value']:.0f} m pass"


class CalloutLayer:
    def __init__(self, cfg: dict, tracks: list[sv.Detections], shown: list[dict],
                 fps: float) -> None:
        ov = cfg["overlay"]
        self.tracks, self.shown = tracks, shown
        self.n_show = round(cfg["moments"]["show_seconds"] * fps)
        self.colors = [hex_bgr(c) for c in ov["team_colors"]]
        self.names, self.alpha = ov["team_names"], ov["panel_alpha"]

    def __call__(self, frame: np.ndarray, i: int) -> np.ndarray:
        for m in self.shown:
            k = i - m["frame"]
            if not 0 <= k < self.n_show:
                continue
            d = self.tracks[i]
            hit = np.flatnonzero(d.tracker_id == m["track"])
            if not len(hit):
                continue
            fade = min(1.0, (k + 1) / FADE, (self.n_show - k) / FADE)
            x1, y1, x2, _ = d.xyxy[hit[0]]
            head, sub = label(m, self.names)
            hw, hh = text_size(head.upper(), 11)
            sw, sh = text_size(sub, 15)
            w, h = max(hw, sw) + px(28), hh + sh + px(22)
            x, y = int((x1 + x2) / 2 - w / 2), int(y1) - h - px(40)
            if y < 0 or x < 0 or x + w > frame.shape[1]:
                continue
            roi = frame[y:y + h, x:x + w].copy()
            card(frame, x, y, w, h, PANEL, self.alpha, radius=px(8))
            card(frame, x + px(8), y + px(9), px(4), h - px(18), self.colors[m["team"]], 1.0,
                 radius=px(2))
            draw_text(frame, head.upper(), (x + px(18), y + px(8)), 11, (200, 196, 190), spacing=1)
            draw_text(frame, sub, (x + px(18), y + px(12) + hh), 15, (250, 250, 250))
            if fade < 1:
                frame[y:y + h, x:x + w] = (frame[y:y + h, x:x + w] * fade
                                           + roi * (1 - fade)).astype(np.uint8)
        return frame
