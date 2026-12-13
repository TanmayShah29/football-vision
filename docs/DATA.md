# Data

## 1. Main demo footage (in use)
- Source: "Real Madrid 2 - 1 FC Barcelona 2025/26 FULL MATCH", official upload on the LALIGA EA SPORTS YouTube channel, <https://www.youtube.com/watch?v=TSIV7SW8nq8>.
- Get it: `scripts/download_youtube.sh` downloads only the configured section, video 42:29–52:29. That is match minutes 35–45 and includes Fermín's 1–1 and Bellingham's 2–1. It is saved to `data/raw/rma_bar_2025_clasico_35-45.mp4` (1080p25, 600 s, 275 MB). Kick-off is at 7:29 in the video.
- **Rights:** the rights holder (LALIGA) uploaded the video publicly, but the footage is still theirs. Credit "LALIGA EA SPORTS" wherever clips appear.
- Pipeline notes: it is the broadcast feed, with cuts, replays, close-ups and occasional split-screen ad breaks. The main camera has long stretches; `scripts/find_shots.py` lists them (in this section: 523–554 s, 560–592 s, 65–92 s).
- Test clip: `scripts/make_test_clip.py` produces `data/test_clip.mp4`, 561.0–573.0 s of the section at 720p25, 300 frames (window set in `configs/default.yaml`).
- Sandbox note: section downloads go through ffmpeg, which does not use the Claude Code sandbox's network proxy, so run this script outside the sandbox.

## 2. DFL Bundesliga Data Shootout (Kaggle)
- Licensed clean tactical-camera clips, which the roboflow/sports weights were trained on.
- Accept the rules: <https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout/rules>. Then add `KAGGLE_USERNAME`/`KAGGLE_KEY` to `.env`.
- `scripts/download_dfl.sh` lists the files; `scripts/download_dfl.sh clips/<name>.mp4` downloads one. Download only selected clips: the full archive is very large and this machine has about 35 GB free.

## 3. SoccerNet (Stage 2 evaluation, cloud only)
- Tracking (SNMOT) and Game State Reconstruction (GSR) data: <https://www.soccer-net.org/data>.
- Videos need the NDA form on that page, which gives you a password. Labels and tracking data download without it.
- Download inside the Colab/Kaggle notebook, not on the Mac:
  ```python
  from SoccerNet.Downloader import SoccerNetDownloader
  d = SoccerNetDownloader(LocalDirectory="data/SoccerNet")
  d.downloadDataTask(task="tracking-2023", split=["test"])
  ```
- Check the task names on soccer-net.org before running; they change between challenge years.

## 4. Model weights
- `scripts/download_weights.py` fetches the three YOLOv8 weights used by roboflow/sports (player/GK/referee/ball, ball, pitch keypoints) from the Google Drive IDs in the config, into `weights/`. Each is about 140 MB.
- Licence: Ultralytics YOLOv8 is AGPL-3.0; roboflow/sports code is MIT.
