"""Layer: bird's-eye radar card with both teams, referees, the ball and (when trusted) the offside
line."""

from __future__ import annotations

import cv2
import numpy as np

from fv.overlay.boxes import REFEREE, TEAM_A, TEAM_B, UNKNOWN
from fv.overlay.style import hex_bgr, paste, px
from fv.space import unpack


class RadarLayer:
    SS = 2  # supersampling for smooth lines and dots

    def __init__(self, cfg: dict, pc, person_xy: list[np.ndarray], person_group: list[np.ndarray],
                 ball_xy: np.ndarray, frame_wh: tuple[int, int],
                 offside_x: np.ndarray | None = None, width: int | None = None,
                 control: np.ndarray | None = None) -> None:
        from fv.overlay.pitch_lines import pitch_polylines

        rc, ov = cfg["radar"], cfg["overlay"]
        self.length_m, self.width_m = pc.length / 100, pc.width / 100
        self.out_w = width or int(frame_wh[0] * rc["width_frac"])
        pad_m = 3.0
        self.px_per_m = self.out_w * self.SS / (self.length_m + 2 * pad_m)
        self.out_h = round((self.width_m + 2 * pad_m) * self.px_per_m / self.SS)
        self.pad_px = pad_m * self.px_per_m
        W, H = self.out_w * self.SS, self.out_h * self.SS
        base = np.empty((H, W, 3), np.uint8)
        base[:] = hex_bgr(rc["background"])
        for k in range(10):  # mown stripes
            x0 = int(self.pad_px + k * self.length_m / 10 * self.px_per_m)
            x1 = int(self.pad_px + (k + 1) * self.length_m / 10 * self.px_per_m)
            if k % 2:
                base[:, x0:x1] = (base[:, x0:x1] * 0.92).astype(np.uint8)
        lines = base.copy()
        for pl in pitch_polylines(pc):
            cv2.polylines(lines, [self._canvas(pl)], False, (235, 240, 235), self.SS * 2,
                          cv2.LINE_AA)
        self.base = cv2.addWeighted(lines, 0.55, base, 0.45, 0)
        self.colors = {TEAM_A: hex_bgr(ov["team_colors"][0]),
                       TEAM_B: hex_bgr(ov["team_colors"][1]),
                       REFEREE: hex_bgr(rc["referee_color"]), UNKNOWN: hex_bgr(ov["unknown_color"])}
        self.ball_color = hex_bgr(ov["ball_ring_color"])
        self.line_color = hex_bgr(cfg["offside"]["line_color"])
        self.margin, self.alpha, self.position = rc["margin"], rc["alpha"], rc["position"]
        self.person_xy, self.person_group, self.ball_xy = person_xy, person_group, ball_xy
        self.offside_x = offside_x
        self.control, self.control_alpha = control, cfg["space"]["alpha"]

    def _canvas(self, xy_m: np.ndarray) -> np.ndarray:
        return (self.pad_px + np.asarray(xy_m) * self.px_per_m).round().astype(np.int32)

    def _on_pitch(self, xy_m: np.ndarray, slack: float = 2.0) -> np.ndarray:
        return ((xy_m[:, 0] > -slack) & (xy_m[:, 0] < self.length_m + slack)
                & (xy_m[:, 1] > -slack) & (xy_m[:, 1] < self.width_m + slack))

    def blank(self) -> np.ndarray:
        return cv2.resize(self.base, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)

    def _shade(self, radar: np.ndarray, c: np.ndarray) -> None:
        """Tint the pitch by controlling team; stronger where control is clearer, none unseen."""
        x0, y0 = self._canvas([[0, 0]])[0]
        x1, y1 = self._canvas([[self.length_m, self.width_m]])[0]
        size = (int(x1 - x0), int(y1 - y0))
        seen = np.isfinite(c)
        sure = np.where(seen, np.abs(np.nan_to_num(c, nan=0.5) - 0.5) * 2, 0).astype(np.float32)
        first = np.nan_to_num(c, nan=0.5).astype(np.float32)
        a = cv2.resize(sure, size, interpolation=cv2.INTER_LINEAR)[..., None] * self.control_alpha
        m = cv2.resize(first, size, interpolation=cv2.INTER_LINEAR)[..., None] > 0.5
        col = np.where(m, np.float32(self.colors[TEAM_A]), np.float32(self.colors[TEAM_B]))
        roi = radar[y0:y1, x0:x1]
        roi[:] = (roi * (1 - a) + col * a).astype(np.uint8)

    def image(self, i: int) -> np.ndarray:
        """The radar for frame i as an (out_h, out_w) BGR image."""
        radar = self.base.copy()
        if self.control is not None:
            c = unpack(self.control[i])
            if np.isfinite(c).any():
                self._shade(radar, c)
        r = int(self.px_per_m * 1.7)
        if self.offside_x is not None and np.isfinite(self.offside_x[i]):
            x = int(self._canvas([[self.offside_x[i], 0]])[0, 0])
            cv2.line(radar, (x, int(self.pad_px)), (x, radar.shape[0] - int(self.pad_px)),
                     self.line_color, self.SS * 2, cv2.LINE_AA)
        xy, groups = self.person_xy[i], self.person_group[i]
        ok = np.isfinite(xy).all(axis=1)
        ok[ok] &= self._on_pitch(xy[ok])
        for p, g in zip(self._canvas(xy[ok]), groups[ok], strict=True):
            if g == UNKNOWN:
                continue
            cv2.circle(radar, tuple(p), r + self.SS, (25, 25, 25), -1, cv2.LINE_AA)
            cv2.circle(radar, tuple(p), r, self.colors[int(g)], -1, cv2.LINE_AA)
        b = self.ball_xy[i]
        if np.isfinite(b).all() and self._on_pitch(b[None])[0]:
            p = tuple(self._canvas(b[None])[0])
            cv2.circle(radar, p, int(r * 0.9), self.ball_color, self.SS * 2, cv2.LINE_AA)
        return cv2.resize(radar, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)

    def __call__(self, frame: np.ndarray, i: int) -> np.ndarray:
        radar = self.image(i)
        w, m = frame.shape[1], px(self.margin)
        x0 = w - self.out_w - m if self.position == "top_right" else m
        paste(frame, radar, x0, m, self.alpha, radius=px(10))
        return frame
