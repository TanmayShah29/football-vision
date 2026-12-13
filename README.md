# Football Vision

Turns ordinary broadcast football video into a running match analysis: who has the ball, who controls the space, where every visible player is on the pitch, and what just happened, all on the match clock.

It needs one broadcast feed, not stadium tracking cameras.

## What you get
- **Analysis screen** (16:9 and 9:16): the annotated video beside live-style panels. Panels hold their values during close-ups and replays and carry on when the wide camera returns.
- **Players, goalkeepers, referees and ball** detected and tracked, with camera-motion compensation.
- **Teams** found automatically from shirts, with no colours to configure. A shirt check keeps referees out of teams and corrects wrongly detected goalkeepers.
- **Pitch map**: every player in metres on a 105 × 68 m pitch, with the space each team controls, shaded only where the camera can see.
- **Space control graph and team shape**: which team holds more of the pitch over time, plus each team's width, defensive line and average speed.
- **Running stats**: possession, passes, ball wins, box entries, distance and top speed.
- **Event feed and possession timeline** stamped with the match clock.
- **Offside line** at the moment of a pass, drawn only when the last defenders are in view.
- **Data files**: every stage writes JSON/NPZ to `cache/<clip>/` for your own analysis.

## How it works
```mermaid
flowchart LR
  V[Broadcast video] --> D[YOLOv8: players, keepers, referees]
  V --> B[YOLOv8 on tiles: ball]
  V --> K[YOLOv8-pose: pitch keypoints]
  D --> T[BoT-SORT tracking, reset at cuts]
  T --> S[SigLIP + UMAP + KMeans: teams]
  K --> H[RANSAC homography, smoothed]
  D --> B
  T --> P[Positions in metres]
  H --> P
  B --> P
  P --> W{Wide shot?}
  W -- yes --> M[Speed, possession, offside, space]
  W -- no --> X[Hold stats, plain picture]
  S --> M
  M --> L[Running stats + event feed]
  L --> O[Analysis screen]
  X --> O
```

Choices that matter on real broadcast footage:
- **Cuts are handled.** Tracks reset at every cut, IDs are never reused, and speeds never span a cut.
- **Only wide shots are measured.** A shot counts if the pitch can be mapped in at least 70% of its frames and players look small.
- **Bad pitch maps are rejected.** If the mapped lines don't land on the painted ones, that frame is not measured.
- **Unreliable numbers are dropped.** Speeds above 36 km/h are rejected, and a top speed must be held for half a second.
- **The ball model runs on tiles at full resolution**, because the ball is only a few pixels wide.

## Quick start
Needs Python 3.11, [uv](https://docs.astral.sh/uv/) and ffmpeg. Runs on NVIDIA GPUs, Apple Silicon or CPU.
```bash
git clone https://github.com/TanmayShah29/football-vision.git
cd football-vision
uv sync
uv run python scripts/download_weights.py
uv run python -m fv info
uv run python -m fv run --clip my_clip.mp4 --mode full --format dashboard --team-names "Home,Away"
```
List the team in the lighter kit first. The video is written to `outputs/`.

To reproduce the demo, download the section of the match, cut the clip, and use its match file:
```bash
bash scripts/download_youtube.sh
uv run python scripts/make_test_clip.py --start 378 --duration 48 --out data/showcase.mp4
uv run python -m fv --config configs/matches/rma_bar_2025.yaml run --clip data/showcase.mp4 --mode full --format dashboard --window 23.4:48
```

### Your own match
Copy `configs/matches/rma_bar_2025.yaml`, then set the team names and the match clock at the start of your video. Every other setting is in [configs/default.yaml](configs/default.yaml).

| Option | What it does |
|---|---|
| `--format dashboard` | 16:9 analysis screen |
| `--format vertical` | 9:16 analysis screen that follows the ball |
| `--format 1080p` | full-screen video with overlays |
| `--window auto` or `A:B` | export only the most eventful stretch, or seconds A to B |
| `--mode` | stop after an earlier stage (`track`, `ball`, `teams`, `pitch`, ...) |
| `--layers` | choose exactly which overlays are drawn |

**Match possession on a short clip.** A clip can't know the possession of the whole match. `match.possession_estimate` lets you supply one; it replaces the measured running stats and is always marked "est." on screen. The example match file uses the published full-time split (32% to 68%) as an estimate. Set it to `null` to show what the pipeline measured.

### A full match
Nothing in the pipeline is specific to a clip, but process **each half as its own file**: teams swap ends at half-time, and attacking direction is worked out once per file. Use a GPU for anything longer than a minute or two. A full match has not been run end to end yet.

## Speed
`scripts/bench.py` prints this table from the timings each stage saves.

<!-- bench:start -->
Apple M1 Air (8 GB), 1,200 frames at 1080p:

| Stage | FPS |
|---|---|
| player detection | 0.85 |
| tracking | 37.08 |
| ball detection (tiled) | 0.38 |
| pitch keypoints | 3.89 |
| team embeddings | 12.48 |
| **all stages** | **0.24** |
<!-- bench:end -->

This is **not real time**. The three detectors are YOLOv8x-size and account for almost all of the time. The route to real time is an NVIDIA GPU, small fine-tuned detectors (`scripts/finetune_detector.py`) and TensorRT. That has not been measured here, so no number is claimed. The running totals only look backwards, so they suit streaming, but teams and smoothing currently need the whole file.

## Accuracy
| Check | Result |
|---|---|
| Team assignment, hand-labelled players in 2 frames | 26 / 26 |
| Pitch mapping error on a clean wide shot (720p) | 4.4 px median |
| Speed noise, measured on fixed landmarks | 1.2 km/h median |
| Ball found in wide shots, 48 s demo clip | detected in 74% of frames, filled in for another 18% |
| Pitch mapped, 48 s demo clip including close-ups | 64% of frames |

These are small checks, not a benchmark. HOTA and IDF1 on SoccerNet are planned.

## Known limits
- Only players in view are counted, so team distances are lower than official figures.
- Passes and ball wins are inferred from who is nearest the ball. Headers, deflections and ball-in-the-air moments are missed or misread.
- The ball is lost when it is hidden, blurred, or in front of the crowd.
- A player who leaves the view comes back with a new ID. There is no player identification.
- The offside line is a guide. One camera cannot match official systems.

## Development
```bash
.claude/check.sh    # lint and tests
```
Code is in `src/fv/`: one module per stage, `overlay/` for drawing, `pipeline.py` to connect them. Progress notes are in [PROGRESS.md](PROGRESS.md).

## Credits and licences
- [roboflow/sports](https://github.com/roboflow/sports) (MIT): model weights, datasets and the original recipe this builds on.
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) is AGPL-3.0, which affects how you may distribute or host anything built with it. [supervision](https://github.com/roboflow/supervision) is MIT.
- Space control is a simplified version of the pitch-control idea popularised by [Friends of Tracking](https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking).
- Demo footage © LALIGA, from the official LALIGA EA SPORTS YouTube channel. No footage or weights are included in this repository. Sources are in [docs/DATA.md](docs/DATA.md).
