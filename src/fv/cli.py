"""Command line: `python -m fv <command>`."""

from __future__ import annotations

import argparse
import json
import subprocess

from fv.config import load_config, resolve
from fv.device import select_device


def probe(path: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,codec_name,nb_frames:format=duration,size",
         "-of", "json", path],
        capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)


def cmd_info(args: argparse.Namespace) -> None:
    import torch

    cfg = load_config(args.config)
    print(f"torch {torch.__version__}  device -> {select_device(cfg['device'])}")
    for name, m in cfg["models"].items():
        if isinstance(m, dict):
            p = resolve(m["weights"])
            size = f"{p.stat().st_size / 1e6:.1f} MB" if p.exists() else "MISSING"
            print(f"weights {name:7s} {size:>10s}  {m['weights']}")
    clip = resolve(cfg["paths"]["test_clip"])
    if clip.exists():
        print("test clip", json.dumps(probe(str(clip))))
    else:
        print("test clip MISSING")


STAGES = {  # mode -> stages to run, in order
    "detect": ["detect"],
    "track": ["detect", "track"],
    "ball": ["detect", "track", "ball"],
    "teams": ["detect", "track", "teams"],
    "pitch": ["detect", "track", "ball", "pitch"],
    "metrics": ["detect", "track", "ball", "teams", "pitch", "metrics"],
    "offside": ["detect", "track", "ball", "teams", "pitch", "metrics", "offside"],
    "full": ["detect", "track", "ball", "teams", "pitch", "metrics", "offside",
             "live"],
}
LAYERS = {  # mode -> overlay layers drawn by default
    "detect": set(), "track": set(), "ball": {"ball"}, "teams": {"teams"},
    "pitch": {"ball", "pitch_lines", "radar"},
    "metrics": {"teams", "ball", "hud"},
    "offside": {"teams", "ball", "offside", "radar"},
    "full": {"teams", "markers", "ball", "offside", "hud", "moments", "radar"},
}


def cmd_run(args: argparse.Namespace) -> None:
    from pathlib import Path

    from fv import cache, pipeline

    cfg = load_config(args.config)
    if args.team_names:
        cfg["overlay"]["team_names"] = [n.strip() for n in args.team_names.split(",")][:2]
    clip = Path(args.clip).resolve()
    device = select_device(args.device or cfg["device"])
    stages, mf, force = STAGES[args.mode], args.max_frames, args.force
    d = pipeline.clip_dir(cfg, clip, mf)

    pipeline.run_detection(cfg, clip, device, mf, force=force)
    m = cache.load_meta(d / "detections.npz")
    print(f"detector {m['model']} on {m['device']} @ {m['imgsz']}px: {m['infer_fps']} FPS "
          f"({m['n_frames']} frames)")
    if "track" in stages:
        pipeline.run_tracking(cfg, clip, mf, force=force)
        m = cache.load_meta(d / "tracks.npz")
        print(f"tracking: {m['unique_track_ids']} unique IDs, cuts at {m['cuts']}")
    if "ball" in stages:
        m = cache.load_meta(pipeline.run_ball(cfg, clip, device, mf, force=force))
        print(f"ball model (sliced) {m['ball_model_fps']} FPS; coverage {m['coverage']}")
    if "teams" in stages:
        m = cache.load_meta(pipeline.run_teams(cfg, clip, device, mf, force=force))
        print(f"teams: {m['n_crops']} crops, SigLIP {m['crops_per_second']} crops/s, "
              f"{len(m['track_team'])} tracks, mean vote agreement {m['mean_agreement']}, "
              f"goalkeepers {m['goalkeepers']}")
    if "pitch" in stages:
        m = cache.load_meta(pipeline.run_pitch(cfg, clip, device, mf, force=force))
        print(f"pitch: keypoints {m['keypoint_fps']} FPS; homography in "
              f"{m['frames_with_homography']:.0%} of frames (raw {m['frames_with_raw_fit']:.0%}); "
              f"smoothed median reprojection {m['smoothed_median_reproj_px']} px")
    if "metrics" in stages:
        pipeline.run_metrics(cfg, clip, mf)
        m = json.loads((d / "metrics.json").read_text())
        print(f"metrics: possession {m['possession_share']}, speed {m['speed_kmh']} km/h, "
              f"{m['invalid_speed_frames']}/{m['total_speed_frames']} speed samples invalid")
    if "offside" in stages:
        pipeline.run_offside(cfg, clip, mf)
        o = json.loads((d / "offside.json").read_text())
        print(f"offside: line trusted in {o['frames_line_drawn']:.0%} of frames, "
              f"attackers flagged in {o['frames_with_flagged_attacker']} frames")
    if "live" in stages:
        pipeline.run_live(cfg, clip, mf)
        print(f"live: {json.loads((d / 'live.json').read_text())['final']}")
    layers = set(args.layers.split(",")) if args.layers else LAYERS[args.mode]
    stage = "tracks" if "track" in stages else "detections"
    suffix = "" if mf is None else f"_first{mf}"
    window = _window(cfg, clip, d, args.window, mf)
    if window:
        suffix += f"_{window[0]}-{window[1]}"
    fmts = ["1080p", "dashboard", "vertical"] if args.format == "all" else [args.format]
    for fmt in fmts:
        tag = "" if fmt == "clip" else f"_{fmt}"
        out = resolve(cfg["paths"]["outputs"]) / f"{clip.stem}_{args.mode}{suffix}{tag}.mp4"
        fps = pipeline.render(cfg, clip, stage, out, layers, mf, fmt=fmt, window=window)
        print(f"render {fmt} ({', '.join(sorted(layers)) or 'boxes'}): {fps:.1f} FPS -> {out}")


def _window(cfg, clip, d, spec, mf):
    """None (whole clip), "auto" (most eventful window), or "A:B" seconds -> frame range."""
    import numpy as np

    from fv import export
    from fv.video import probe

    if not spec:
        return None
    fps = probe(clip).fps
    if spec != "auto":
        a, b = (float(x) for x in spec.split(":"))
        return round(a * fps), round(b * fps)
    n = len(np.load(d / "metrics.npz")["possession_team"])
    moments = json.loads((d / "moments.json").read_text())["shown"]
    off = np.load(d / "offside.npz")["confident"] if (d / "offside.npz").exists() else np.zeros(n)
    ball = np.load(d / "homography.npz")["ball_xy"]
    speed = np.r_[0, np.linalg.norm(np.diff(ball, axis=0), axis=1) * fps * 3.6]
    length = cfg["pitch"]["length_cm"] / 100
    third = (ball[:, 0] < length / 3) | (ball[:, 0] > 2 * length / 3)
    scores = export.window_scores(n, fps, moments, off, speed, third)
    return export.best_window(scores, round(cfg["export"]["window"]["seconds"] * fps))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fv")
    parser.add_argument("--config", default=None, help="YAML merged over configs/default.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="device, weights and test clip status").set_defaults(fn=cmd_info)
    run = sub.add_parser("run", help="run the pipeline on a clip")
    run.add_argument("--clip", required=True)
    run.add_argument("--mode", choices=list(STAGES), default="track")
    run.add_argument("--format", choices=["clip", "1080p", "dashboard", "vertical", "all"], default="clip",
                     help="clip resolution, 16:9 1080p, 16:9 analysis screen, 9:16 analysis "
                          "screen, or all but the first")
    run.add_argument("--window", help='"auto" (most eventful stretch) or "A:B" seconds')
    run.add_argument("--team-names", help='e.g. "Real Madrid,Barcelona" (lighter kit first)')
    run.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default=None)
    run.add_argument("--max-frames", type=int, default=None)
    run.add_argument("--layers", default=None,
                     help="comma list overriding the mode's layers: "
                          "teams,ball,markers,pitch_lines,offside,hud,moments,radar,ids")
    run.add_argument("--force", action="store_true", help="recompute every stage, ignoring the cache")
    run.set_defaults(fn=cmd_run)
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
