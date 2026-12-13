"""Cut the quick-iteration test clip described in `test_clip` of the config.

Usage: uv run python scripts/make_test_clip.py
"""

from __future__ import annotations

import subprocess

from fv.config import load_config, resolve


def main() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Cut a working clip from the source video.")
    ap.add_argument("--start", type=float, help="seconds into the source (default: config)")
    ap.add_argument("--duration", type=float, help="seconds (default: config)")
    ap.add_argument("--out", help="output path (default: paths.test_clip)")
    args = ap.parse_args()
    cfg = load_config()
    tc = dict(cfg["test_clip"])
    tc["start"] = args.start if args.start is not None else tc["start"]
    tc["duration"] = args.duration if args.duration is not None else tc["duration"]
    src = resolve(tc["source"])
    dst = resolve(args.out) if args.out else resolve(cfg["paths"]["test_clip"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", str(tc["start"]), "-i", str(src),
         "-t", str(tc["duration"]), "-vf", f"scale=-2:{tc['height']}", "-an",
         "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(dst)],
        check=True,
    )
    # where the clip came from, so later stages can go back to the full-resolution source
    dst.with_suffix(".source.json").write_text(json.dumps(
        {"source": str(src), "start": tc["start"], "duration": tc["duration"]}, indent=2))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
