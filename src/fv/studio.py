"""One call from any uploaded video to the finished analysis video. Used by the web page and the command line."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from fv import cache, pipeline, weights
from fv.config import load_config, resolve
from fv.live import clock_seconds
from fv.video import probe

LAYERS = {"teams", "markers", "ball", "offside", "hud", "moments", "radar"}
LAYOUTS = ("dashboard", "vertical", "plain")
STEPS = ("Prepare the clip", "Find the players", "Follow each player", "Find the ball",
         "Sort players into teams", "Map the pitch", "Measure speed, space and events",
         "Draw the video")


class ClipProblem(ValueError):
    """The clip can't be analysed; the message is meant for the person who uploaded it."""


@dataclass
class Job:
    video: Path
    start: float = 0.0
    seconds: float = 10.0
    team_names: tuple[str, str] = ("Team A", "Team B")     # lighter shirts first
    team_colors: tuple[str, str] = ("#F2F2F2", "#E0315B")
    clock: str = ""                                        # match clock at the start of the video, "mm:ss"
    layout: str = "dashboard"


def parse_clock(text: str) -> int | None:
    try:
        return clock_seconds(text)
    except ValueError as e:
        raise ClipProblem('Write the match clock as minutes:seconds, like "41:42".') from e


def hex_colour(text: str) -> str:
    """Colour pickers return "#rrggbb" or "rgb(a)(r, g, b, ...)"."""
    if re.fullmatch(r"#[0-9a-fA-F]{6}", text):
        return text
    m = re.fullmatch(r"rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*(?:,\s*[\d.]+\s*)?\)", text)
    if not m:
        raise ClipProblem(f"{text!r} is not a colour.")
    return "#" + "".join(f"{min(255, round(float(v))):02X}" for v in m.groups())


def prepare_clip(job: Job, folder: Path, max_fps: float = 30.0) -> Path:
    """Cut the chosen part and convert it to what the pipeline expects: constant frame rate, 16:9,
    at most 1080 lines, H.264. The name depends on the content, so a repeated upload reuses its
    saved results."""
    meta = probe(job.video)
    if meta.n_frames <= 0 or meta.fps <= 0 or not meta.height:
        raise ClipProblem("This file could not be read as a video. Try an MP4.")
    if job.start >= meta.n_frames / meta.fps:
        raise ClipProblem(f"The video is only {meta.n_frames / meta.fps:.0f} seconds long, so it "
                          f"can't start at {job.start:g} s.")
    with job.video.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()[:10]
    out = folder / f"upload_{digest}_{job.start:g}_{job.seconds:g}.mp4"
    if not out.exists():
        folder.mkdir(parents=True, exist_ok=True)
        fps = meta.fps
        while fps > max_fps:
            fps /= 2
        h = min(meta.height, 1080) // 2 * 2
        w = round(h * 16 / 9 / 2) * 2
        tmp = out.with_suffix(".part.mp4")
        filters = (f"fps={fps:.4f},scale={w}:{h}:force_original_aspect_ratio=decrease,"
                   f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1")
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", str(job.start), "-t", str(job.seconds),
             "-i", str(job.video), "-an", "-vf",
             filters,
             "-c:v", "libx264", "-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p", str(tmp)],
            capture_output=True, text=True, check=False)
        if r.returncode or not tmp.exists() or probe(tmp).n_frames < fps:
            tmp.unlink(missing_ok=True)
            raise ClipProblem("That part of the video could not be read, or is under a second long.")
        tmp.rename(out)
    return out


def job_config(job: Job) -> dict:
    cfg = load_config()
    names = [n.strip() or d for n, d in zip(job.team_names, ("Team A", "Team B"), strict=True)]
    cfg["overlay"] |= {"team_names": names, "team_colors": [hex_colour(c) for c in job.team_colors]}
    zero = parse_clock(job.clock)
    cfg["match"]["clock_at_start"] = None if zero is None else zero + int(job.start)
    return cfg


def analyse(cfg: dict, clip: Path, device: str, say: Callable[..., None],
            max_frames: int | None = None, force: bool = False) -> Path:
    """Every step up to drawing; returns the folder with the results. `say(step, note)` is called
    as each of STEPS begins. Saved results are reused unless `force`."""
    say(0)
    weights.download(cfg, weights.missing(cfg), lambda note: say(0, note))
    d, meta = pipeline.clip_dir(cfg, clip, max_frames), probe(clip)
    mf = max_frames
    say(1)
    dets = cache.load_frames(pipeline.run_detection(cfg, clip, device, mf, force))
    if pipeline.many_small_people(cfg, dets, meta.height).sum() < meta.fps:
        raise ClipProblem("No wide view of the pitch was found. Pick a part where the main TV "
                          "camera shows at least 8 players at once.")
    say(2)
    pipeline.run_tracking(cfg, clip, mf, force)
    say(3)
    pipeline.run_ball(cfg, clip, device, mf, force)
    say(4)
    pipeline.run_teams(cfg, clip, device, mf, force)
    say(5)
    pipeline.run_pitch(cfg, clip, device, mf, force)
    if not pipeline.analysable_frames(cfg, clip, d).any():
        raise ClipProblem("The pitch lines could not be matched. Pick a part where the main camera "
                          "clearly shows a penalty area or the centre circle.")
    say(6)
    pipeline.run_metrics(cfg, clip, mf)
    pipeline.run_offside(cfg, clip, mf)
    pipeline.run_live(cfg, clip, mf)
    return d


def make_video(job: Job, device: str, say: Callable[..., None]) -> tuple[Path, list[dict]]:
    """Uploaded video in, analysis video and its event feed out."""
    cfg = job_config(job)
    say(0)
    clip = prepare_clip(job, resolve(cfg["paths"]["cache"]) / "uploads")
    d = analyse(cfg, clip, device, say)
    say(7)
    out = resolve(cfg["paths"]["outputs"]) / f"{clip.stem}_{job.layout}.mp4"
    pipeline.render(cfg, clip, out, LAYERS, layout=job.layout)
    return out, json.loads((d / "live.json").read_text())["feed"]
