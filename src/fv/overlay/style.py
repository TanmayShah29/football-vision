"""Shared drawing helpers for the broadcast-style overlay: TrueType text, translucent rounded
cards, and alpha blending limited to the region that changes."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

UI_SCALE = 1.0  # overlay sizes are designed at 720p; set_ui_scale(h / 720) for other heights


def set_ui_scale(scale: float) -> None:
    global UI_SCALE
    UI_SCALE = scale


def px(v: float) -> int:
    """A design-size length (pixels at 720p) at the current output resolution."""
    return max(1, round(v * UI_SCALE))


@lru_cache(maxsize=32)
def font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    """DejaVu Sans ships with matplotlib, so the same font is available locally and on Colab."""
    import matplotlib

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf" / name
    return ImageFont.truetype(str(path), size)


def text_size(text: str, size: int, bold: bool = True) -> tuple[int, int]:
    """Size in output pixels of `text` at design size `size`."""
    x0, y0, x1, y1 = font(px(size), bold).getbbox(text)
    return x1 - x0, y1 - y0


def draw_text(img: np.ndarray, text: str, org: tuple[int, int], size: int,
              color_bgr: tuple[int, int, int], bold: bool = True, spacing: int = 0) -> None:
    """Anti-aliased text with its top-left at `org` (output px), design size `size`."""
    f = font(px(size), bold)
    spacing = px(spacing) if spacing else 0
    tw, th = text_size(text, size, bold)
    tw += spacing * max(len(text) - 1, 0)
    x, y = org
    pad = 4
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + tw + pad, img.shape[1]), min(y + th + 2 * pad, img.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    roi = Image.fromarray(img[y0:y1, x0:x1][:, :, ::-1])
    d = ImageDraw.Draw(roi)
    oy = -f.getbbox(text)[1]
    if spacing:
        cx = x - x0
        for ch in text:
            d.text((cx, y - y0 + oy), ch, font=f, fill=color_bgr[::-1])
            cx += text_size(ch, size, bold)[0] + spacing if ch != " " else px(size) // 3 + spacing
    else:
        d.text((x - x0, y - y0 + oy), text, font=f, fill=color_bgr[::-1])
    img[y0:y1, x0:x1] = np.asarray(roi)[:, :, ::-1]


@lru_cache(maxsize=64)
def rounded_mask(h: int, w: int, r: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - r - 1, h - 1), 255, -1)
    cv2.rectangle(m, (0, r), (w - 1, h - r - 1), 255, -1)
    for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
        cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    m.setflags(write=False)
    return m


def card(img: np.ndarray, x: int, y: int, w: int, h: int, color_bgr, alpha: float,
         radius: int = 10) -> None:
    """Translucent rounded rectangle, blended in place."""
    roi = img[y:y + h, x:x + w]
    if roi.size == 0:
        return
    h, w = roi.shape[:2]
    m = rounded_mask(h, w, min(radius, h // 2, w // 2)).astype(np.float32)[..., None] / 255
    fill = np.empty_like(roi)
    fill[:] = color_bgr
    img[y:y + h, x:x + w] = (roi * (1 - alpha * m) + fill * (alpha * m)).astype(np.uint8)


def paste(img: np.ndarray, patch: np.ndarray, x: int, y: int, alpha: float,
          radius: int = 0) -> None:
    """Blend `patch` onto `img` at (x, y), optionally with rounded corners."""
    h, w = patch.shape[:2]
    roi = img[y:y + h, x:x + w]
    m = np.full((h, w, 1), alpha, np.float32)
    if radius:
        m *= rounded_mask(h, w, radius).astype(np.float32)[..., None] / 255
    img[y:y + h, x:x + w] = (roi * (1 - m) + patch * m).astype(np.uint8)


def hex_bgr(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    r, g, b = (int(c[k:k + 2], 16) for k in (0, 2, 4))
    return b, g, r
