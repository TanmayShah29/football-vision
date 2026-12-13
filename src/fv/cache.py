"""Per-clip cache of per-frame detections/tracks as one flat .npz (plus a JSON sidecar of metadata)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import supervision as sv


def save_frames(path: Path, frames: list[sv.Detections], meta: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = [len(d) for d in frames]

    def cat(f, shape, dtype):
        return np.concatenate([f(d) for d in frames]) if sum(n) else np.zeros(shape, dtype)

    np.savez_compressed(
        path,
        frame=np.repeat(np.arange(len(frames)), n),
        xyxy=cat(lambda d: d.xyxy, (0, 4), float),
        confidence=cat(lambda d: d.confidence, (0,), float),
        class_id=cat(lambda d: d.class_id, (0,), int),
        tracker_id=cat(
            lambda d: d.tracker_id if d.tracker_id is not None else np.full(len(d), -1),
            (0,), int),
        n_frames=np.array(len(frames)),
    )
    if meta is not None:
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def load_frames(path: Path) -> list[sv.Detections]:
    with np.load(path) as f:
        z = {k: f[k] for k in f.files}
    n = int(z["n_frames"])
    bounds = np.searchsorted(z["frame"], np.arange(n + 1))
    out = []
    for i in range(n):
        m = slice(bounds[i], bounds[i + 1])
        out.append(sv.Detections(
            xyxy=z["xyxy"][m], confidence=z["confidence"][m], class_id=z["class_id"][m],
            tracker_id=z["tracker_id"][m]))
    return out


def load_meta(path: Path) -> dict:
    p = path.with_suffix(".json")
    return json.loads(p.read_text()) if p.exists() else {}
