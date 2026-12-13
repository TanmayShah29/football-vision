"""Team-classification accuracy against a hand-labelled frame (see scripts/label_teams.py).

Usage: uv run python scripts/eval_teams.py labels/test_clip_frame150.csv
Counts players and goalkeepers labelled A or B; rows marked R or ? are skipped.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from fv import pipeline
from fv.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--clip", default="data/test_clip.mp4")
    args = ap.parse_args()
    cfg = load_config()
    teams_path = pipeline.clip_dir(cfg, Path(args.clip).resolve()) / "teams.json"
    pred = json.loads(teams_path.read_text())["track_team"]
    letter = {"A": 0, "B": 1}
    n = correct = missing = 0
    wrong = []
    with open(args.labels) as fh:
        for row in csv.DictReader(fh):
            gt = row["team"].strip().upper()
            if gt not in letter:
                continue
            n += 1
            p = pred.get(row["track_id"])
            if p is None:
                missing += 1
            elif p == letter[gt]:
                correct += 1
            else:
                wrong.append(row["track_id"])
    print(json.dumps({"labelled": n, "correct": correct, "wrong": wrong, "no_prediction": missing,
                      "accuracy": round(correct / n, 3) if n else None}, indent=2))


if __name__ == "__main__":
    main()
