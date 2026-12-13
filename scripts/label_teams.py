"""Make a hand-labelling sheet for team accuracy: one frame with large track-ID tags, plus a CSV
with a blank `team` column to fill in (A = lighter kit, B = darker kit, R = referee, ? = unsure).

Usage: uv run python scripts/label_teams.py --clip data/test_clip.mp4 --frame 150
Then fill in labels/<clip>_frame<N>.csv and run scripts/eval_teams.py.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from fv import cache, pipeline
from fv.config import ROOT, load_config
from fv.video import read_frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--frame", type=int, required=True)
    args = ap.parse_args()
    cfg = load_config()
    clip = Path(args.clip).resolve()
    tracks = cache.load_frames(pipeline.clip_dir(cfg, clip) / "tracks.npz")
    d = tracks[args.frame]
    frame = next(f for i, f in enumerate(read_frames(clip)) if i == args.frame)
    names = {v: k for k, v in cfg["models"]["player"]["classes"].items()}
    rows = []
    for (x1, y1, x2, y2), c, t in zip(d.xyxy.astype(int), d.class_id, d.tracker_id, strict=True):
        if t < 0:
            continue
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 1)
        cv2.putText(frame, str(t), (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(frame, str(t), (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        rows.append({"track_id": int(t), "class": names[int(c)], "team": ""})
    out_dir = ROOT / "labels"
    out_dir.mkdir(exist_ok=True)
    stem = f"{clip.stem}_frame{args.frame}"
    cv2.imwrite(str(out_dir / f"{stem}.jpg"), frame)
    with open(out_dir / f"{stem}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["track_id", "class", "team"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["track_id"]))
    print(f"wrote labels/{stem}.jpg and labels/{stem}.csv ({len(rows)} people)")


if __name__ == "__main__":
    main()
