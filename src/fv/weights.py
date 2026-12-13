"""Download the roboflow/sports YOLOv8 weights (player, ball, pitch) listed in the config."""

from __future__ import annotations

from collections.abc import Callable

from fv.config import resolve


def missing(cfg: dict) -> list[str]:
    return [name for name, m in cfg["models"].items()
            if isinstance(m, dict) and "gdrive_id" in m and not resolve(m["weights"]).exists()]


def download(cfg: dict, names: list[str], say: Callable[[str], None] = print) -> None:
    import gdown

    for name in names:
        m = cfg["models"][name]
        dest = resolve(m["weights"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        say(f"Downloading the {name} model (about 140 MB, first time only)")
        gdown.download(id=m["gdrive_id"], output=str(dest), quiet=True)
        if not dest.exists():
            raise RuntimeError(f"The {name} model did not download. Check your internet "
                               "connection and try again.")
