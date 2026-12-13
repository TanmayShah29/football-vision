"""List the longest continuous shots (no hard cuts) in a video, using ffmpeg scene detection.

Usage: uv run python scripts/find_shots.py data/raw/rma_ars_highlights.mp4 [--threshold 0.12] [--top 10]
A low threshold (~0.12) is needed: cuts between two cameras on the same green pitch score low.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import subprocess


def shot_boundaries(path: str, threshold: float) -> list[float]:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", path, "-vf",
         f"scale=320:-1,select='gt(scene,{threshold})',showinfo", "-an", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    return [float(t) for t in re.findall(r"pts_time:([0-9.]+)", proc.stderr)]


def duration(path: str) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(out.stdout)["format"]["duration"])


def longest_shots(cuts: list[float], total: float, top: int) -> list[tuple[float, float]]:
    edges = [0.0, *cuts, total]
    shots = sorted(itertools.pairwise(edges), key=lambda s: s[1] - s[0], reverse=True)
    return shots[:top]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--threshold", type=float, default=0.12)
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()
    cuts = shot_boundaries(args.video, args.threshold)
    print(f"{len(cuts)} cuts")
    for a, b in longest_shots(cuts, duration(args.video), args.top):
        print(f"{a:8.1f} - {b:8.1f}  {b - a:5.1f}s")


if __name__ == "__main__":
    main()
