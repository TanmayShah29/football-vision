"""Layer: the heads-up display. The player in possession gets a team-coloured ring and a speed
tag; the nearest opponent within `pressure_max_m` is linked to them with the gap in metres (how
much pressure the carrier is under). Plus a compact possession card."""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from fv.overlay.style import card, draw_text, hex_bgr, px, text_size

PANEL = (22, 17, 14)  # near-black, slightly blue (BGR)
MUTED = (200, 196, 190)


class HudLayer:
    def __init__(self, cfg: dict, tracks: list[sv.Detections], speed_kmh: np.ndarray,
                 player: np.ndarray, team: np.ndarray, pitch_xy: np.ndarray,
                 teams: dict[int, int], show_card: bool = True) -> None:
        ov = cfg["overlay"]
        counts = np.cumsum([0] + [len(f) for f in tracks])
        self.speed = [speed_kmh[counts[i]:counts[i + 1]] for i in range(len(tracks))]
        self.pxy = [pitch_xy[counts[i]:counts[i + 1]] for i in range(len(tracks))]
        self.teams, self.pressure_max = teams, ov["pressure_max_m"]
        self.tracks, self.player, self.team = tracks, player, team
        self.colors = [hex_bgr(c) for c in ov["team_colors"]]
        self.names = ov["team_names"]
        known = team >= 0
        self.cum = [np.cumsum(known & (team == k)) for k in (0, 1)]
        self.cum_known = np.cumsum(known)
        self.margin, self.show_card = ov["hud_margin"], show_card
        self.panel_alpha = ov["panel_alpha"]

    def _carrier(self, frame: np.ndarray, i: int) -> None:
        if self.player[i] < 0:
            return
        d = self.tracks[i]
        hit = np.flatnonzero(d.tracker_id == self.player[i])
        if not len(hit):
            return
        k = hit[0]
        x1, y1, x2, y2 = d.xyxy[k]
        col = self.colors[self.team[i]]
        self._ring(frame, (x1, x2, y2), col)
        self._pressure(frame, i, k)
        v = self.speed[i][k]
        label = f"{v:.0f} km/h" if np.isfinite(v) else self.names[self.team[i]]
        tw, th = text_size(label, 13)
        pw, ph = tw + px(22), th + px(10)
        cx, top = int((x1 + x2) / 2), int(y1) - ph - px(10)
        x = cx - pw // 2
        if top < 0 or x < 0 or x + pw > frame.shape[1]:
            return
        card(frame, x, top, pw, ph, PANEL, self.panel_alpha, radius=ph // 2)
        card(frame, x + px(6), top + ph // 2 - px(3), px(6), px(6), col, 1.0, radius=px(3))
        draw_text(frame, label, (x + px(16), top + px(5)), 13, (245, 245, 245))

    @staticmethod
    def _ring(frame: np.ndarray, box: tuple, col) -> None:
        x1, x2, y2 = box
        w = x2 - x1
        c, axes = (int((x1 + x2) / 2), int(y2)), (max(int(w * 0.7), px(10)), max(int(w * 0.24), px(4)))
        layer = frame.copy()
        cv2.ellipse(layer, c, axes, 0, 0, 360, col, px(2), cv2.LINE_AA)
        frame[:] = cv2.addWeighted(layer, 0.95, frame, 0.05, 0)

    def _pressure(self, frame: np.ndarray, i: int, k: int) -> None:
        d, xy = self.tracks[i], self.pxy[i]
        if not np.isfinite(xy[k]).all():
            return
        opp = 1 - self.team[i]
        best, j = np.inf, -1
        for r, t in enumerate(d.tracker_id):
            if self.teams.get(int(t)) == opp and np.isfinite(xy[r]).all():
                dist = float(np.linalg.norm(xy[r] - xy[k]))
                if dist < best:
                    best, j = dist, r
        if j < 0 or best > self.pressure_max:
            return
        (ax1, _, ax2, ay2), (bx1, _, bx2, by2) = d.xyxy[k], d.xyxy[j]
        a, b = (int((ax1 + ax2) / 2), int(ay2)), (int((bx1 + bx2) / 2), int(by2))
        layer = frame.copy()
        cv2.line(layer, a, b, (245, 245, 245), px(1), cv2.LINE_AA)
        self._ring(layer, (bx1, bx2, by2), self.colors[opp])
        frame[:] = cv2.addWeighted(layer, 0.7, frame, 0.3, 0)
        label = f"{best:.1f} m"
        tw, th = text_size(label, 11)
        bw_, bh_ = tw + px(12), th + px(8)
        mx, my = (a[0] + b[0]) // 2 - bw_ // 2, (a[1] + b[1]) // 2 - bh_ // 2
        if mx > 0 and my > 0:
            card(frame, mx, my, bw_, bh_, PANEL, self.panel_alpha, radius=bh_ // 2)
            draw_text(frame, label, (mx + px(6), my + px(4)), 11, (245, 245, 245))

    def card_size(self, i: int) -> tuple[int, int]:
        a = self._share(i)
        lw, _ = text_size(f"{self.names[0]}  {a:.0%}", 14)
        rw, _ = text_size(f"{1 - a:.0%}  {self.names[1]}", 14)
        return max(px(236), lw + rw + px(52)), px(62)

    def _share(self, i: int) -> float:
        return self.cum[0][i] / self.cum_known[i] if self.cum_known[i] else 0.5

    def possession_card(self, frame: np.ndarray, i: int, x: int, y: int) -> None:
        """The possession card with its top-left at (x, y)."""
        if self.cum_known[i] == 0:
            return
        a = self._share(i)
        left, right = f"{self.names[0]}  {a:.0%}", f"{1 - a:.0%}  {self.names[1]}"
        rw, _ = text_size(right, 14)
        cw, ch = self.card_size(i)
        card(frame, x, y, cw, ch, PANEL, self.panel_alpha, radius=px(10))
        draw_text(frame, "POSSESSION", (x + px(14), y + px(10)), 10, MUTED, spacing=2)
        draw_text(frame, left, (x + px(14), y + px(26)), 14, (245, 245, 245))
        draw_text(frame, right, (x + cw - px(14) - rw, y + px(26)), 14, (245, 245, 245))
        bx, by, bw, bh = x + px(14), y + ch - px(13), cw - px(28), px(4)
        split = int(bw * a)
        if split > 0:
            card(frame, bx, by, split, bh, self.colors[0], 1.0, radius=px(2))
        if bw - split > 0:
            card(frame, bx + split, by, bw - split, bh, self.colors[1], 1.0, radius=px(2))

    def __call__(self, frame: np.ndarray, i: int) -> np.ndarray:
        self._carrier(frame, i)
        if self.show_card:
            _, ch = self.card_size(i)
            m = px(self.margin)
            self.possession_card(frame, i, m, frame.shape[0] - m - ch)
        return frame
