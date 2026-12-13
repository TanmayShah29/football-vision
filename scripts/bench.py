"""Per-stage and end-to-end processing speed of a clip, from the timings each stage saved.

Usage: python scripts/bench.py <clip name in cache/> [...]
End-to-end is the stages run one after another on one machine (rendering not included)."""

from __future__ import annotations

import json
import sys

from fv.config import load_config, resolve


def stage_fps(d) -> tuple[dict[str, float], dict]:
    def meta(name: str) -> dict:
        return json.loads((d / f"{name}.json").read_text())

    det, trk, ball, kp, teams = (meta(k) for k in
                                 ("detections", "tracks", "ball", "keypoints", "teams"))
    return {"player detection": det["infer_fps"],
            "tracking": trk["n_frames"] / trk["track_seconds"],
            "ball detection (tiled)": ball["ball_model_fps"],
            "pitch keypoints": kp["infer_fps"],
            "team embeddings": teams["n_frames"] / teams["embed_seconds"]}, det


def main() -> None:
    root = resolve(load_config()["paths"]["cache"])
    for name in sys.argv[1:]:
        fps, det = stage_fps(root / name)
        total = 1 / sum(1 / v for v in fps.values())
        print(f"\n{name}: {det['n_frames']} frames on {det['device']}\n\n| Stage | FPS |\n|---|---|")
        for k, v in fps.items():
            print(f"| {k} | {v:.2f} |")
        print(f"| **all stages** | **{total:.2f}** |")


if __name__ == "__main__":
    main()
