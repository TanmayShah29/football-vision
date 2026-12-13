"""Layer: the offside line painted on the grass across the pitch, plus a small tag over flagged
attackers. Drawn only in frames where the line is trusted (see fv.offside)."""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from fv.overlay.style import card, draw_text, hex_bgr, px, text_size
from fv.pitch import to_image


class OffsideLayer:
    def __init__(self, cfg: dict, H: np.ndarray, tracks: list[sv.Detections],
                 off: np.lib.npyio.NpzFile | dict) -> None:
        oc = cfg["offside"]
        self.H, self.tracks = H, tracks
        self.line, self.ok = off["line_x"], off["confident"]
        counts = np.cumsum([0] + [len(f) for f in tracks])
        self.flag = [off["flagged"][counts[i]:counts[i + 1]] for i in range(len(tracks))]
        self.color, self.flag_color = hex_bgr(oc["line_color"]), hex_bgr(oc["flag_color"])
        self.width_m = cfg["pitch"]["width_cm"] / 100

    def __call__(self, frame: np.ndarray, i: int) -> np.ndarray:
        if not self.ok[i] or np.isnan(self.H[i]).any():
            return frame
        ys = np.linspace(0, self.width_m, 40)
        pts = to_image(self.H[i], np.c_[np.full_like(ys, self.line[i]), ys]).astype(np.int32)
        glow, core = frame.copy(), frame.copy()
        cv2.polylines(glow, [pts], False, self.color, px(9), cv2.LINE_AA)
        cv2.polylines(core, [pts], False, self.color, px(2), cv2.LINE_AA)
        frame = cv2.addWeighted(glow, 0.18, frame, 0.82, 0)
        frame = cv2.addWeighted(core, 0.8, frame, 0.2, 0)
        d = self.tracks[i]
        for (x1, y1, x2, _), f in zip(d.xyxy, self.flag[i], strict=True):
            if f:
                tw, th = text_size("OFFSIDE", 11)
                x, y = int((x1 + x2) / 2 - (tw + px(14)) / 2), int(y1) - th - px(18)
                if y > 0:
                    card(frame, x, y, tw + px(14), th + px(8), self.flag_color, 0.85, radius=px(4))
                    draw_text(frame, "OFFSIDE", (x + px(7), y + px(4)), 11, (255, 255, 255))
        return frame
