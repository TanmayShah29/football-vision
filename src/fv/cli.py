"""Command line: `python -m fv app` for the web page, `python -m fv run clip.mp4` without it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fv.config import load_config, resolve
from fv.device import select_device
from fv.video import ensure_ffmpeg


def cmd_app(args: argparse.Namespace) -> None:
    from fv.server import serve

    serve(args.port, not args.no_browser, args.any_host)


def cmd_run(args: argparse.Namespace) -> None:
    from fv import pipeline, studio

    cfg = load_config(args.config)
    if args.team_names:
        cfg["overlay"]["team_names"] = [n.strip() for n in args.team_names.split(",")][:2]
    clip, device = Path(args.clip).resolve(), select_device(args.device or cfg["device"])
    print(f"Analysing {clip.name} on {device}")
    d = studio.analyse(cfg, clip, device, lambda i, note="": print(note or studio.STEPS[i]),
                       args.max_frames, args.force)
    window = pick_window(cfg, clip, d, args.window)
    tag = f"_{window[0]}-{window[1]}" if window else ""
    layers = set(args.layers.split(",")) if args.layers else studio.LAYERS
    for layout in studio.LAYOUTS if args.layout == "all" else [args.layout]:
        out = resolve(cfg["paths"]["outputs"]) / f"{d.name}{tag}_{layout}.mp4"
        pipeline.render(cfg, clip, out, layers, args.max_frames, layout, window)
        print(f"Saved {out}")


def cmd_bench(args: argparse.Namespace) -> None:
    from fv.bench import table

    print(table(resolve(load_config()["paths"]["cache"]) / Path(args.clip).stem))


def pick_window(cfg: dict, clip: Path, d: Path, spec: str | None) -> tuple[int, int] | None:
    """None (whole clip), "auto" (most eventful stretch) or "A:B" seconds -> frame range."""
    import numpy as np

    from fv import export
    from fv.video import probe

    if not spec:
        return None
    fps = probe(clip).fps
    if spec != "auto":
        a, b = (float(x) for x in spec.split(":"))
        return round(a * fps), round(b * fps)
    moments = json.loads((d / "moments.json").read_text())["shown"]
    off, ball = np.load(d / "offside.npz")["confident"], np.load(d / "homography.npz")["ball_xy"]
    speed = np.r_[0, np.linalg.norm(np.diff(ball, axis=0), axis=1) * fps * 3.6]
    length = cfg["pitch"]["length_cm"] / 100
    third = (ball[:, 0] < length / 3) | (ball[:, 0] > 2 * length / 3)
    scores = export.window_scores(len(ball), fps, moments, off, speed, third)
    return export.best_window(scores, round(cfg["export"]["window"]["seconds"] * fps))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fv")
    sub = parser.add_subparsers(dest="cmd", required=True)

    app = sub.add_parser("app", help="open the app in your browser")
    app.add_argument("--port", type=int, default=7860)
    app.add_argument("--no-browser", action="store_true")
    app.add_argument("--any-host", action="store_true", help="for notebooks that proxy the page")
    app.set_defaults(fn=cmd_app)

    run = sub.add_parser("run", help="analyse a clip from the command line")
    run.add_argument("clip")
    run.add_argument("--layout", choices=["dashboard", "vertical", "plain", "all"],
                     default="dashboard", help="16:9 with panels, 9:16 with panels, or video only")
    run.add_argument("--config", help="YAML merged over configs/default.yaml")
    run.add_argument("--team-names", help='"Real Madrid,Barcelona", lighter shirts first')
    run.add_argument("--window", help='export only "A:B" seconds, or "auto" for the best stretch')
    run.add_argument("--layers", help="comma list of what to draw: teams,markers,ball,offside,"
                                      "hud,moments,radar,pitch_lines,ids")
    run.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"])
    run.add_argument("--max-frames", type=int, help="stop after this many frames")
    run.add_argument("--force", action="store_true", help="redo every step, ignoring saved results")
    run.set_defaults(fn=cmd_run)

    bench = sub.add_parser("bench", help="speed of each step for an analysed clip")
    bench.add_argument("clip")
    bench.set_defaults(fn=cmd_bench)

    args = parser.parse_args(argv)
    ensure_ffmpeg()
    args.fn(args)


if __name__ == "__main__":
    main()
