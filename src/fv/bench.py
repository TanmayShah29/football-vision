"""Processing speed of an analysed clip, from the timings each step saved.

All steps = the steps run one after another on one machine, without drawing the video."""

from __future__ import annotations

import json
from pathlib import Path


def table(folder: Path) -> str:
    def meta(name: str) -> dict:
        return json.loads((folder / f"{name}.json").read_text())

    det, trk, ball, kp, teams = (meta(k) for k in
                                 ("detections", "tracks", "ball", "keypoints", "teams"))
    fps = {"Players": det["infer_fps"], "Tracking": trk["n_frames"] / trk["track_seconds"],
           "Ball": ball["ball_model_fps"], "Pitch lines": kp["infer_fps"],
           "Teams": teams["n_frames"] / teams["embed_seconds"]}
    rows = [f"| {k} | {v:.2f} |" for k, v in fps.items()]
    total = 1 / sum(1 / v for v in fps.values())
    return "\n".join([f"{det['n_frames']} frames on {det['device']}", "",
                      "| Step | Frames per second |", "|---|---|", *rows,
                      f"| **All steps** | **{total:.2f}** |"])
