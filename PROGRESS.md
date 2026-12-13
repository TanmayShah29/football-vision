# Progress

## Done
- **M1 Setup and data** (2026-12-10)
  - uv project (Python 3.11), package `fv` in `src/fv/`, `python -m fv info`.
  - `fv.device.select_device`: cuda → mps → cpu, with `PYTORCH_ENABLE_MPS_FALLBACK=1`.
  - `configs/default.yaml` holds the paths, model weights and IDs, dataset slugs, test-clip window and thresholds.
  - Weights from roboflow/sports in `weights/` (YOLOv8, about 137–140 MB each): player/GK/referee/ball, ball, pitch keypoints.
  - Source footage: official LALIGA upload of Real Madrid 2-1 Barcelona (2025/26), match minutes 35–45 → `data/raw/rma_bar_2025_clasico_35-45.mp4` (1080p25, 600 s). Replaces the third-party RMA vs ARS highlights first used.
  - Test clip: `data/test_clip.mp4`, 561.0–573.0 s of the section, 720p25, 300 frames, one wide main-camera take.
  - Scripts: `download_weights.py`, `download_youtube.sh`, `download_dfl.sh`, `make_test_clip.py`, `find_shots.py`.
  - `docs/DATA.md` covers YouTube (with rights note), DFL via Kaggle and SoccerNet.
  - `notebooks/colab_run.ipynb` stub (clone, uv sync, weights, test clip).
  - Tests: 9 passing (`.claude/check.sh` runs ruff + pytest).

- **M2 Detection + tracking** (2026-12-10)
  - `fv.detect`: local YOLO weights (default) or the hosted Roboflow backend (`inference-sdk`, needs `ROBOFLOW_API_KEY` and `models.player.roboflow_model_id`). Class-agnostic NMS over people; the ball is kept separately.
  - `fv.track`: BoT-SORT with camera-motion compensation (default) or ByteTrack (baseline), from Roboflow's `trackers` package (ByteTrack is no longer in supervision 0.33). Tracks reset at shot cuts (HSV-histogram correlation).
  - `fv.cache`: per-clip `.npz` + JSON meta in `cache/<clip>/`. Each cache records the settings it was made with and is recomputed only when they change.
  - `fv.overlay.boxes`: class-coloured ellipses, `#id` tags, ball triangle. Output is H.264 via ffmpeg.
  - CLI: `python -m fv run --clip data/test_clip.mp4 --mode detect|track`.
  - `scripts/finetune_detector.py`: YOLO11 fine-tune on the Roboflow Universe dataset (Colab cell added).
  - Tests: 15 passing.

- **M3 Ball pipeline** (2026-12-10)
  - `fv.ball`: the dedicated ball model runs on 640 px tiles (`sv.InferenceSlicer`, 128 px overlap); the player model's ball boxes are also candidates; the most confident ball per frame is kept.
  - Outlier rejection: a detection is dropped if it is more than 40 px/frame (at 720p) from most of its neighbours within ±5 frames. Linear gap-filling up to 12 frames, never across a shot cut.
  - `overlay/ball_trail.py`: fading 18-frame trail; filled-in positions are drawn hollow.
- **M4 Team classification** (2026-12-10)
  - `fv.teams`: torso crops (up to 8 per track) → SigLIP (`google/siglip-base-patch16-224`, vision tower, MPS) → UMAP (3-D) → KMeans(k=2) → majority vote per track. The lighter kit is always team A. Goalkeepers join the team whose players are closer on average; referees are excluded.
  - Overlay: team-coloured ellipses and `A#id`/`B#id` tags; referees yellow; unknown grey.
  - `scripts/label_teams.py` + `scripts/eval_teams.py`: hand-labelled frames in `labels/`.
  - CLI modes: `detect | track | ball | teams | full`. Tests: 25 passing.

- **M5 Pitch homography + radar** (2026-12-10)
  - `fv.pitch`: pitch keypoint model (32 points, roboflow/sports layout) → RANSAC homography per frame. Uses only confident, in-frame keypoints, and leaves out the virtual points 11/12/19/20 (nothing painted there; RANSAC rejected them in 60–84% of frames).
  - Pitch geometry: the real Bernabéu 105 × 68 m with box sizes from the Laws of the Game. roboflow/sports' default (120 × 70 m, 20.15 m box) fitted the noisy keypoints about 2 px better, but projected the wrong box and no D. The real geometry lands on the painted D and centre circle, and the default would inflate distances along the pitch by about 14%.
  - Temporal smoothing: centred **median** over ±3 frames of where the visible pitch anchors land, then refit. A mean was dragged by single bad fits (38 px error, 60 m jitter).
  - Layers: projected pitch lines (`overlay/pitch_lines.py`, with centre circle and penalty arcs) and a radar inset (`overlay/radar.py`, top-right).
  - Pitch positions in metres for every tracked person and the ball are cached in `homography.npz` for M6.
  - CLI modes add `pitch`; `--layers` overrides the drawn layers. Tests: 33 passing.

- **M6 Metrics** (2026-12-10)
  - `fv.metrics`: per-track pitch paths, gap-filled. Speed is the Savitzky-Golay derivative over a 2 s window. Above 36 km/h a sample is treated as a tracking glitch (NaN, left out of distance), not clipped.
  - Noise floor measured on fixed pitch landmarks: they appear to move at 1.2 km/h median with the 2 s window, 2.3 km/h at 1 s, and 22 km/h from raw frame-to-frame steps. Raw steps are why the first version reported a 17 km/h median.
  - Possession: closest team player within 2 m of the ball; a new holder must keep it for 4 frames before possession switches (backdated to the first frame). A loose ball stays with the last team.
  - Layers: speed tags, possession marker over the holder, live possession bar (bottom-left). The radar is now drawn last.
  - Team labels are now `RMA`/`BAR` (cluster 0 = lighter kit; clip-specific, set in the config).
  - Tests: 40 passing.

- **M7 Offside line (logic)** (2026-12-10)
  - `fv.offside`: attacking direction from goalkeeper positions; line = the defending team's second-last player (goalkeeper assumed deepest when off-screen); attackers flagged when in the opponents' half and past both the line and the ball. The line is median-smoothed.
  - The line is trusted only when the ball is in the defending half, the camera sees the defending penalty-box line, and it sees ≥ 4 m behind the line; otherwise the real back line may be off-screen.
  - Test clip: Barça are building from their own box the whole time, so the line is computed in 99% of frames but trusted in 0%. The first, looser rule flagged 3 Barça players wrongly because Real's back line was off-screen.
  - Visual estimate only, not a refereeing decision. Drawing comes with the overlay redesign.
  - Tests: 48 passing.

- **Overlay redesign** (2026-12-10, after feedback that the old UI broke immersion)
  - No markers or text on most players: a circle under everyone added nothing (user feedback). Team discs (`markers`) and IDs (`ids`) are opt-in layers.
  - Only players that carry information are marked: the ball carrier (team ring + speed pill) and the nearest opponent within 8 m, linked to the carrier with the gap in metres (pressure).
  - The ball is a thin white outline ring (fainter when interpolated), no fill or trail; the same on the radar.
  - A compact translucent possession card (bottom-left).
  - Radar: a rounded translucent card, 22% of the frame width, with mown stripes. It shows the offside line when trusted.
  - Offside line drawn on the grass with a soft glow; `OFFSIDE` tag over flagged attackers.
  - The projected pitch-line layer is off by default (it doubled the painted lines). Text uses DejaVu Sans (ships with matplotlib, so it works the same on Colab).
  - Render 34 FPS at 720p on the M1.

- **Moment callouts** (2026-12-10)
  - `fv.moments`: finds moments from metrics only: a team winning the ball, a sprint (≥ 25 km/h for ≥ 1 s, not next to a speed thrown out as a glitch), a long pass (≥ 20 m of ball travel). A scheduler shows one at a time (2.5 s on, 2 s gap), and a higher-priority moment replaces a lower one.
  - Callout card above the player: team name + what happened, fading in and out. No player names: shirt numbers proved unreadable from the wide camera at 1080p (TrOCR trial read stripes as "1" at 99% confidence), so that approach was dropped.
  - Generality: team names are no longer hard-coded; default "Team A"/"Team B", set per clip with `--team-names` (lighter kit first). Player circles are back on by default. The possession card sizes to its text.
  - Test clip: 1 callout (a 29 km/h Real Madrid sprint). A 36 km/h "sprint" running into glitch samples was rejected; the clip's two passes (17 m, 15 m) are below the long-pass threshold. The thresholds are general football values, not tuned to this clip.
  - Tests: 53 passing.

- **Second clip check** (2026-12-11): `data/clip_523_31s.mp4` (31 s wide shot, 775 frames), with the same config.
  - Tracking crashed on a frame with no detections (never happened in the 12 s clip); fixed, with a test.
  - Detector 1.47 FPS (MPS); homography 99% of frames, 1.7 px smoothed reprojection; team vote agreement 0.976; render 45 FPS.
  - Possession Real Madrid 31% / Barcelona 69%; speed median 3.6 km/h (calmer phase than the 12 s clip).
  - Moments: 1 long pass (33 m, Real Madrid), 1 won ball (Barcelona); no sprints.
  - Offside line trusted in 7% of frames (55), drawn on Barcelona's back line during a Real Madrid attack; nobody flagged.
  - Seen in the frames: the possession card can sit under broadcast graphics (a player stats card bottom-left), and 3 tracks were labelled goalkeeper (2 of them assigned to Real Madrid), to check.
  - `scripts/make_test_clip.py` takes `--start/--duration/--out` and writes `<clip>.source.json` (source file and start time).

- **M8 Export + goal clip** (2026-12-11)
  - `--format clip|1080p|vertical|all`: 1080p is drawn on the full-resolution source frames (each clip records its source in `<clip>.source.json`); the overlay scales from its 720p design. Vertical is 1080x1920: a 4:5 crop that follows the ball over a panel with the possession card and radar. `--window auto|A:B` exports the most eventful stretch or a given one.
  - Goal clip `data/goal_bellingham.mp4` (404.2–426 s of the section: Güler close-up, wide build-up, Vinícius on the touchline camera, wide shot of Bellingham's goal, celebration). It exposed three general bugs, all fixed with tests:
    - Non-wide shots (close-ups, touchline camera) produced nonsense metrics and overlays. Now each shot is checked (homography fits ≥ 70% of frames, median player height < 15% of the frame); other shots get the plain broadcast picture and stay out of the metrics.
    - A track seen again after a cut was differentiated across the gap (fake speeds); speed is now computed per continuous stretch.
    - Offside flagged several attackers during the shot itself. Offside is now judged only when a team-mate passes, for the receiver, with the line shown from the pass to 1 s after the reception.
  - Result: possession Real Madrid 78% / Barcelona 22%; Barcelona win the ball, Real Madrid win it back, a 20 m Real Madrid pass; 2 passes judged for offside, both onside (the goal stood).
  - Render speed on the M1: 720p ~30 FPS, 1080p ~12 FPS, vertical ~8–14 FPS.

- **Showcase: analysis screen** (2026-12-13, in progress)
  - New `dashboard` (16:9) and `vertical` (9:16) formats: video plus running panels on the match clock (stats, space-control radar, event feed, possession timeline). Panels hold through close-ups.
  - Root-cause fix: track IDs restarted at 0 after every cut, so different people were merged. Teams, possession and speeds on multi-cut clips before this were unreliable (including the goal-clip numbers above). Goal clip after: vote agreement 0.878 -> 0.975, referee and keepers correct, top speeds 23 and 26 km/h.
  - Working resolution is now 1080p (ball candidate in 24/40 wide frames vs 16/40 at 720p).
  - `scripts/bench.py`: 0.24 FPS for all stages on the M1 Air.

## Next
- Showcase done (2026-12-14): 24.6 s, `--format dashboard --window 23.4:48` on `data/showcase.mp4`, every panel filled.
- Later: search for the ball near its last position (faster), LinkedIn post text, SoccerNet evaluation, smaller detectors on a GPU.

## Known issues
- **Footage:** broadcast feed with cuts, replays, close-ups and split-screen ad breaks. Main-camera takes run 20–35 s. The tracker and homography need shot-cut handling (reset on cut) for full-section runs. © LALIGA; credit the source.
- **Hardware:** M1 Air with 8 GB unified memory. The provided weights are large (YOLOv8x-size): about 1 FPS at 1280 px on MPS. Smaller fine-tuned YOLO11 models (on Colab) should be several times faster.
- **Teams:** track #28 is a referee that the detector labels "player", so it gets a team colour. A per-track class vote won't fix it; it needs a third kit cluster or an "outlier" distance cut. Goalkeeper side (#19 → B) is unverified: please confirm. The hand labels were made by Claude from the kits; you should double-check `labels/*.csv`.
- **Radar placement:** top-right covers some play in pans to the right; to be revisited in the M8 layout.
- **Homography jitter** of 1.5 m (measured over the whole frame, including the far side) will add noise to speeds; M6 smooths positions per track.
- **Speed:** the full run on the 12 s clip takes about 18 min on the M1 (player model 5 min + sliced ball 10 min + SigLIP 30 s); the cache makes reruns of the later stages take seconds.
- **Tracking:** IDs fragment when people leave and re-enter the view; the lost-track buffer (1–3 s) makes no difference.
- **Claude Code sandbox:** MPS (Metal) and HTTPS from Python (certifi `cacert.pem`) only work outside the sandbox, and so do yt-dlp section downloads (ffmpeg ignores the sandbox proxy); uv's cache is set to `.uv-cache/` in the project; `.env*` files can't be read or written by Claude, so you create `.env.example`/`.env` yourself.

## Metrics so far
Test clip: 300 frames, 720p25, M1 Air (8 GB), MPS.
| Stage | Result |
|---|---|
| Player detector (YOLOv8x-size, 1280 px, batch 2) | 0.97 FPS on MPS; 0.2 FPS on the CPU |
| Detections | about 13.8 people/frame; ball found by the player model in 264/300 frames |
| Tracking: ByteTrack | 46 unique IDs, mean track 89 frames |
| Tracking: BoT-SORT, no CMC | 41 IDs, mean 97 frames |
| Tracking: BoT-SORT + CMC (default) | 40 IDs, mean 103 frames, about 100 FPS |
| Render (boxes layer + H.264) | about 38 FPS |
| Ball model, sliced (6 tiles/frame at 640 px) | 0.48 FPS on MPS |
| Ball position, share of frames | player model only 88.0%; sliced ball model only 95.3%; combined 96.7%; after outlier rejection 95.7% (3 rejected); **after gap fill 100%** |
| Team classification | 249 crops, SigLIP 8.4 crops/s on MPS; 35 tracks labelled; mean per-track vote agreement 0.985 |
| Pitch keypoint model (640 px) | 3.98 FPS on MPS |
| Homography | fitted in **100%** of frames; 8.6 keypoints and 6.8 RANSAC inliers per frame on average |
| Reprojection error (median px, at 720p) | raw per-frame fits 2.0; after ±3 median smoothing 4.4 |
| Homography jitter (2nd difference of an image grid mapped to the pitch) | raw 4.4 m → smoothed 1.5 m (3× steadier) |
| Speed noise floor (fixed landmarks, 2 s window) | 1.2 km/h median, 9 km/h p95 |
| Player speed, tracks ≥ 2 s (23 players) | median 13.4 km/h, p95 24.5 km/h, fastest 33.5 km/h; 3.4% of samples invalid (>36 km/h) |
| Distance over 12 s (top) | 57 m (RMA #12), 54 m (RMA #7), 51 m (BAR #4) |
| Possession (this clip) | BAR 100%: #15 → GK #19 → #0; a player within 2 m of the ball in 34% of frames |
| Team accuracy (hand-labelled, frames 120 + 270) | **26/26 = 100%** (players with a clear kit; goalkeeper and referees excluded) |
At most about 26 people appear (22 players + 4 officials), so the extra IDs come from people leaving and re-entering the frame during the pan. Appearance/jersey re-ID (M4/M10) should address this.
