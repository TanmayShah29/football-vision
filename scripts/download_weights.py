"""Download the roboflow/sports YOLOv8 weights (player, ball, pitch) listed in the config.

Usage: uv run python scripts/download_weights.py [--force]
"""

from __future__ import annotations

import argparse

import gdown

from fv.config import load_config, resolve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    args = ap.parse_args()
    cfg = load_config()
    for name, m in cfg["models"].items():
        if not isinstance(m, dict) or "gdrive_id" not in m:
            continue
        dest = resolve(m["weights"])
        if dest.exists() and not args.force:
            print(f"{name}: exists ({dest.stat().st_size / 1e6:.1f} MB)")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=m["gdrive_id"], output=str(dest), quiet=True)
        print(f"{name}: {dest.stat().st_size / 1e6:.1f} MB -> {dest}")


if __name__ == "__main__":
    main()
