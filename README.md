# Football Vision

Give it a clip of a football match from TV. It gives you back the same clip with every player tracked, the pitch mapped, and live match stats around it.

![Football Vision following Real Madrid's winning goal against Barcelona](docs/demo.gif)

It works from one ordinary broadcast feed. No stadium cameras, no setup per match, no account, and the video never leaves your computer.

## Start

1. [Download the project](https://github.com/TanmayShah29/football-vision/archive/refs/heads/main.zip) and unzip it.
2. Open the folder and double-click **`start.command`** on a Mac, or **`start.bat`** on Windows. On Linux, run `./start.command`.
3. The app opens in your browser. Drop in a clip, name the teams, and press **Make the video**.

![The app: an example video on the left, with clip, length and team settings on the right](docs/app.jpg)

The first start installs everything it needs. The first video also downloads the models, about 1.3 GB in total. After that it works offline.

**If your Mac blocks the file:** open System Settings, then Privacy & Security, and choose Open Anyway. You can also open Terminal in the folder and run `bash start.command`.

### How long it takes
| Computer | 10 seconds of video |
|---|---|
| M1 MacBook Air, 8 GB | 20 to 25 minutes |
| NVIDIA graphics card | not measured yet, expected to be much faster |
| No graphics card | very slow, try 5 seconds first |

You can stop at any time. Finished work is saved, and the same clip carries on where it left off.

**No fast computer?** Run it on a free Google GPU: [open the notebook in Colab](https://colab.research.google.com/github/TanmayShah29/football-vision/blob/main/notebooks/colab.ipynb), choose Runtime, then Run all.

### Clips that work well
- The normal TV camera from the side, with pitch lines in view. A penalty area or the centre circle helps most.
- 720p or better. The ball is only a few pixels wide below that.
- Close-ups and replays are fine. They are left untouched, and the panels hold until the wide camera returns.

## What you see

- **Players and ball**: team-coloured rings, the ball carrier's speed, and the distance to the nearest opponent.
- **Pitch map**: where everyone is, with the grass each team would reach first shaded in its colour.
- **Who controls the space**: that share over time.
- **Team shape**: width, defensive line and average speed of the players in view.
- **Match events**: passes, ball wins, box entries, sprints, and shifts in space or shape.
- **Offside line** at the moment of a pass, drawn only when the last defenders are in view.

## How it works

```mermaid
flowchart LR
  V[Clip] --> D[Find players]
  V --> B[Find the ball, in tiles]
  V --> K[Find pitch lines]
  D --> T[Track each player]
  T --> S[Sort into teams by shirt]
  K --> H[Map the camera to the pitch]
  T --> P[Positions in metres]
  B --> P
  H --> P
  S --> M[Speed, space, shape, events]
  P --> M
  M --> O[Finished video]
```

| Step | Method |
|---|---|
| Players, referees, ball, pitch lines | YOLOv8 models from [roboflow/sports](https://github.com/roboflow/sports) |
| Tracking | BoT-SORT with camera-motion compensation, reset at every cut |
| Teams | SigLIP image features, UMAP and KMeans, then a shirt-colour check |
| Pitch map | RANSAC homography, smoothed, rejected when it misses the painted lines |
| Speed | Savitzky-Golay smoothing over 2 seconds, nothing above 36 km/h accepted |

TV footage is messy, so most of the work is knowing when not to measure. Close-ups, replays and badly mapped frames are left out, and a number that can't be trusted isn't shown.

## Accuracy

Measured on a 48-second clip with eight cuts, close-ups and a goal:

- The ball was found in 74% of wide-camera frames and filled in for another 18%.
- The pitch was mapped in 64% of all frames, close-ups included.
- Points that stand still on the pitch appear to move at 1.2 km/h, which is the noise in the speed readings.

Good to know:
- Only players in view are counted.
- Passes and ball wins come from who is nearest the ball, so headers and deflections can be missed.
- Players are not identified by name. One who leaves the picture returns as a new player.
- The offside line is a guide, not a refereeing decision.

## Command line

```bash
uv run python -m fv run clip.mp4 --team-names "Real Madrid,Barcelona"
```

| Option | What it does |
|---|---|
| `--layout` | `dashboard` (16:9), `vertical` (9:16), `plain` (video only) or `all` |
| `--window 10:25` | export only these seconds, or `auto` for the most eventful stretch |
| `--config my_match.yaml` | your own settings, see [the example](configs/example_match.yaml) |
| `--layers` | choose exactly what is drawn |

Every setting is in [configs/default.yaml](configs/default.yaml). Each step saves its results to `cache/<clip>/` as JSON and NPZ, ready for your own analysis. `python -m fv bench clip.mp4` prints the speed of each step.

For a full match, process each half as its own file, because teams swap ends. Use a GPU. A full match has not been run end to end yet.

## Contributing

```bash
uv run pytest
uv run ruff check src tests
```

Each step is one module in `src/fv/`, joined in `pipeline.py`. Drawing is in `overlay/`, and the app is `server.py` with `web/index.html`.

## Credits

- Models and the original recipe: [roboflow/sports](https://github.com/roboflow/sports) (MIT).
- Detection: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0, which applies to anything you distribute or host with it).
- Space control follows the pitch-control idea shared by [Friends of Tracking](https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking).
- Demo footage © LALIGA, from the official LALIGA EA SPORTS YouTube channel.

## Licence

[AGPL-3.0](LICENSE). You can use, change and share this. If you distribute it or run it as a service, you must share your source code under the same licence. The demo footage is not covered.
