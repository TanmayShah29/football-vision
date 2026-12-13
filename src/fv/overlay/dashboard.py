"""The analysis screen: the annotated video surrounded by panels that run on the match clock
(running team stats, radar with space control, event feed, rolling possession timeline). The
panels stay on screen through close-ups and replays, where they hold their last values."""

from __future__ import annotations

import cv2
import numpy as np

from fv.live import clock_text
from fv.overlay.style import card, draw_text, hex_bgr, paste, text_size

WHITE, MUTED, FAINT = (245, 245, 245), (165, 158, 150), (62, 54, 46)
ROWS = (("possession", "POSSESSION"), ("passes", "PASSES"), ("recoveries", "BALL WINS"),
        ("box_entries", "BOX ENTRIES"), ("distance_m", "DISTANCE"),
        ("top_speed_kmh", "TOP SPEED"))
EVENTS = {"pass": "completed a pass", "recovery": "won the ball", "box_entry": "into the box", "sprint": "sprint",
          "long_pass": "long pass", "space": "controls the space",
          "line_up": "line pushes up to", "line_back": "line drops to"}
LIVE, HELD = (92, 200, 92), (70, 170, 245)

# Panel rectangles (x, y, w, h) on each canvas, in output pixels.
LAYOUTS = {
    "dashboard": {"size": (1920, 1080), "header": (24, 20, 1872, 60), "video": (24, 92, 1416, 797),
                  "stats": (1456, 468, 440, 588), "radar": (1456, 92, 440, 360),
                  "timeline": (24, 905, 900, 151), "feed": (940, 905, 500, 151)},
    "vertical": {"size": (1080, 1920), "header": (24, 24, 1032, 76), "video": (0, 116, 1080, 1080),
                 "stats": (548, 1212, 508, 516), "radar": (24, 1212, 508, 406),
                 "timeline": (24, 1744, 1032, 152), "feed": (24, 1634, 508, 94)},
}


def fmt(key: str, v: float) -> str:
    if key == "possession":
        return f"{v:.0%}"
    if key == "distance_m":
        return f"{v / 1000:.2f} km"
    if key == "top_speed_kmh":
        return f"{v:.0f} km/h"
    return f"{v:.0f}"


def event_text(e: dict) -> str:
    what = EVENTS.get(e["kind"], e["kind"])
    if e["kind"] == "sprint":
        return f"{what} {e['value']:.0f} km/h"
    if e["kind"] in ("long_pass", "line_up", "line_back"):
        return f"{what} {e['value']:.0f} m"
    if e["kind"] == "space":
        return f"{what} ({e['value']:.0%})"
    return what


class Dashboard:
    """Sizes are output pixels, so draw it with the UI scale at 1 (`compose` takes care of it)."""

    def __init__(self, cfg: dict, layout: str, values: dict[str, np.ndarray], feed: list[dict],
                 possession_team: np.ndarray, wide: np.ndarray, fps: float,
                 clock_start: float | None, space_share: np.ndarray | None,
                 shape: dict[str, np.ndarray] | None = None) -> None:
        dc, ov = cfg["dashboard"], cfg["overlay"]
        self.rect = LAYOUTS[layout]
        self.v, self.feed, self.wide = values, feed, wide
        self.poss = possession_team.copy()  # the last team on the ball keeps it until it changes
        for f in range(1, len(self.poss)):
            if self.poss[f] < 0:
                self.poss[f] = self.poss[f - 1]
        self.fps, self.c0, self.space = fps, clock_start or 0.0, space_share
        self.colors = [hex_bgr(c) for c in ov["team_colors"]]
        self.names = ov["team_names"]
        self.bg, self.panel = hex_bgr(dc["background"]), hex_bgr(dc["panel"])
        self.estimate = cfg["match"]["possession_estimate"]
        self.shape = shape
        self.span, self.k = dc["timeline_seconds"], dc["feed_items"]

    def _clock(self, i: float) -> str:
        return clock_text(self.c0 + i / self.fps)

    def _panel(self, img: np.ndarray, r: tuple[int, int, int, int]) -> None:
        card(img, *r, self.panel, 1.0, radius=14)

    def _right(self, img, text: str, x1: int, y: int, size: int, color) -> None:
        draw_text(img, text, (x1 - text_size(text, size)[0], y), size, color)

    def _split_bar(self, img, x: int, y: int, w: int, h: int, share: float) -> None:
        a = round((w - 4) * share)
        if a > 0:
            card(img, x, y, a, h, self.colors[0], 1.0, radius=h // 2)
        if w - 4 - a > 0:
            card(img, x + a + 4, y, w - 4 - a, h, self.colors[1], 1.0, radius=h // 2)

    def header(self, img: np.ndarray, i: int) -> None:
        x, y, w, h = self.rect["header"]
        self._panel(img, (x, y, w, h))
        mid, size = y + h // 2, 22
        cx = x + 20
        for t in (0, 1):
            card(img, cx, mid - 12, 8, 24, self.colors[t], 1.0, radius=4)
            draw_text(img, self.names[t], (cx + 18, mid - 10), size, WHITE)
            cx += 18 + text_size(self.names[t], size)[0] + 32
        clk = self._clock(i)
        cw = text_size("00:00", 28)[0]
        draw_text(img, clk, (x + w - 20 - cw, mid - 12), 28, WHITE)
        tracking = bool(self.wide[i])
        state = "TRACKING" if tracking else "STATS HELD"
        sw = text_size(state, 13)[0]
        sx = x + w - 20 - cw - 32 - sw
        if sx - 20 > cx:
            card(img, sx - 20, mid - 5, 10, 10, LIVE if tracking else HELD, 1.0, radius=5)
            draw_text(img, state, (sx, mid - 6), 13, MUTED)

    def stats(self, img: np.ndarray, i: int) -> None:
        x, y, w, h = self.rect["stats"]
        self._panel(img, (x, y, w, h))
        if self.estimate is not None:
            self._match_stats(img, i)
            return
        pad, foot = 22, 34
        step = (h - 20 - foot) / len(ROWS)
        for r, (key, label) in enumerate(ROWS):
            yy = round(y + 20 + r * step)
            a, b = self.v[key][i]
            draw_text(img, fmt(key, a), (x + pad, yy), 24, WHITE)
            self._right(img, fmt(key, b), x + w - pad, yy, 24, WHITE)
            lw = text_size(label, 13)[0]
            draw_text(img, label, (x + (w - lw) // 2, yy + 5), 13, MUTED)
            self._split_bar(img, x + pad, yy + 34, w - 2 * pad, 7, a / (a + b) if a + b else 0.5)
        draw_text(img, f"Counting since {self._clock(0)}, players in view",
                  (x + pad, y + h - 30), 13, MUTED, bold=False)

    def _match_stats(self, img: np.ndarray, i: int) -> None:
        """Estimated match possession, space control over time, and both teams' shape now."""
        x, y, w, h = self.rect["stats"]
        pad = 22
        x0, x1 = x + pad, x + w - pad
        a, b = self.estimate
        draw_text(img, "MATCH POSSESSION (EST.)", (x0, y + 18), 13, MUTED)
        draw_text(img, f"{a}%", (x0, y + 44), 40, WHITE)
        self._right(img, f"{b}%", x1, y + 44, 40, WHITE)
        self._split_bar(img, x0, y + 94, x1 - x0, 10, a / (a + b))

        cv2.line(img, (x0, y + 126), (x1, y + 126), FAINT, 1)
        draw_text(img, "WHO CONTROLS THE SPACE", (x0, y + 144), 13, MUTED)
        self._space_graph(img, i, x0, y + 172, x1 - x0, 170)

        cv2.line(img, (x0, y + 364), (x1, y + 364), FAINT, 1)
        draw_text(img, "TEAM SHAPE (PLAYERS IN VIEW)", (x0, y + 382), 13, MUTED)
        rows = (("width_m", "WIDTH", "m"), ("line_m", "DEFENSIVE LINE", "m"),
                ("speed_kmh", "AVERAGE SPEED", "km/h"))
        step = (h - 412) // len(rows)
        for r, (key, label, unit) in enumerate(rows):
            yy = y + 410 + r * step
            u, v = self.shape[key][i] if self.shape else (np.nan, np.nan)
            if np.isfinite(u):
                draw_text(img, f"{u:.0f} {unit}", (x0, yy), 22, WHITE)
            if np.isfinite(v):
                self._right(img, f"{v:.0f} {unit}", x1, yy, 22, WHITE)
            lw = text_size(label, 13)[0]
            draw_text(img, label, (x + (w - lw) // 2, yy + 4), 13, MUTED)
            if np.isfinite(u) and np.isfinite(v):
                self._split_bar(img, x0, yy + 32, x1 - x0, 5, u / (u + v) if u + v else 0.5)

    def _space_graph(self, img, i: int, x: int, y: int, w: int, h: int) -> None:
        """Area chart: team 0's share of the space fills from the bottom, team 1's from the top."""
        n = round(self.span * self.fps)
        fr = np.round(i - n + (np.arange(w) + 1) * n / w).astype(int)
        s = np.where(fr >= 0, self.space[np.clip(fr, 0, None)], np.nan)
        known = np.isfinite(s)
        split = y + np.round((1 - np.nan_to_num(s, nan=0.5)) * h).astype(int)
        yy = np.arange(y, y + h)[:, None]
        roi = img[y:y + h, x:x + w]
        first = (yy >= split[None]) & known[None]
        second = (yy < split[None]) & known[None]
        for mask, col in ((first, self.colors[0]), (second, self.colors[1])):
            roi[mask] = (np.float32(roi[mask]) * 0.25 + np.float32(col) * 0.75).astype(np.uint8)
        mid = y + h // 2
        for dx in range(0, w - 6, 14):
            cv2.line(img, (x + dx, mid), (x + dx + 6, mid), self.panel, 2)

    def radar(self, img: np.ndarray, i: int, radar: np.ndarray | None) -> None:
        x, y, w, h = self.rect["radar"]
        self._panel(img, (x, y, w, h))
        if radar is not None:
            rw = w - 20
            rh = round(radar.shape[0] * rw / radar.shape[1])
            r = cv2.resize(radar, (rw, rh), interpolation=cv2.INTER_AREA)
            paste(img, r, x + 10, y + 10, 1.0, radius=10)
        yy = y + h - 48
        s = self.space[i] if self.space is not None else np.nan
        label = "SPACE IN VIEW"
        draw_text(img, label, (x + (w - text_size(label, 12)[0]) // 2, yy + 3), 12, MUTED)
        if np.isfinite(s):
            draw_text(img, f"{s:.0%}", (x + 20, yy), 17, WHITE)
            self._right(img, f"{1 - s:.0%}", x + w - 20, yy, 17, WHITE)
            self._split_bar(img, x + 20, yy + 25, w - 40, 6, float(s))
        else:
            card(img, x + 20, yy + 25, w - 40, 6, FAINT, 1.0, radius=3)

    def feed_panel(self, img: np.ndarray, i: int) -> None:
        x, y, w, h = self.rect["feed"]
        self._panel(img, (x, y, w, h))
        k = min(self.k, h // 42)
        past = [e for e in self.feed if e["frame"] <= i][-k:][::-1]
        step = (h - 16) / max(1, len(past))
        for r, e in enumerate(past):
            yy = round(y + 8 + r * step + step / 2) - 9
            fresh = (i - e["frame"]) / self.fps < 2.5
            col = WHITE if fresh else MUTED
            draw_text(img, self._clock(e["frame"]), (x + 18, yy), 17, MUTED)
            card(img, x + 92, yy - 2, 6, 22, self.colors[e["team"]], 1.0, radius=3)
            draw_text(img, f"{self.names[e['team']]} {event_text(e)}", (x + 110, yy), 17, col)

    def timeline(self, img: np.ndarray, i: int) -> None:
        """Who had the ball over the last `timeline_seconds`, newest at the right edge."""
        x, y, w, h = self.rect["timeline"]
        self._panel(img, (x, y, w, h))
        draw_text(img, "WHO HAD THE BALL", (x + 20, y + 14), 13, MUTED)
        x0, bw, by, bh = x + 20, w - 40, y + 62, 34
        n = round(self.span * self.fps)
        fr = i - n + np.round((np.arange(bw) + 1) * n / bw).astype(int)
        t = np.where(fr >= 0, self.poss[np.clip(fr, 0, None)], -2)
        strip = np.empty((1, bw, 3), np.uint8)
        strip[:] = FAINT
        for k in (0, 1):
            strip[0, t == k] = self.colors[k]
        strip[0, t == -2] = self.panel
        img[by:by + bh, x0:x0 + bw] = strip
        for e in self.feed:
            if i - n < e["frame"] <= i:
                ex = x0 + round((e["frame"] - (i - n)) * bw / n)
                tri = np.array([[ex - 6, by - 14], [ex + 6, by - 14], [ex, by - 4]])
                cv2.fillPoly(img, [tri], self.colors[e["team"]], cv2.LINE_AA)
        now = self.c0 + i / self.fps
        for s in range(int(np.ceil((now - self.span) / 5)) * 5, int(now) + 1, 5):
            tx = x0 + round((s - (now - self.span)) * bw / self.span)
            tw = text_size(clock_text(s), 13)[0]
            if s >= self.c0 and x0 <= tx - tw // 2 and tx + tw // 2 <= x0 + bw:
                cv2.line(img, (tx, by + bh), (tx, by + bh + 6), MUTED, 1)
                draw_text(img, clock_text(s), (tx - tw // 2, by + bh + 12), 13, MUTED, bold=False)

    def compose(self, video: np.ndarray, i: int, radar: np.ndarray | None,
                crop_x: int | None = None) -> np.ndarray:
        from fv.overlay import style

        W, H = self.rect["size"]
        img = np.empty((H, W, 3), np.uint8)
        img[:] = self.bg
        x, y, w, h = self.rect["video"]
        if crop_x is not None:
            video = video[:, crop_x:crop_x + round(video.shape[0] * w / h)]
        if video.shape[:2] != (h, w):
            video = cv2.resize(video, (w, h), interpolation=cv2.INTER_AREA)
        paste(img, video, x, y, 1.0, radius=14 if x else 0)
        scale = style.UI_SCALE
        style.set_ui_scale(1.0)
        self.header(img, i)
        self.radar(img, i, radar)
        self.stats(img, i)
        self.timeline(img, i)
        self.feed_panel(img, i)
        style.set_ui_scale(scale)
        return img
