#!/usr/bin/env bash
# Download the source video section named in configs/default.yaml (sources.youtube) to data/raw/.
# Only the configured section is fetched (yt-dlp hands it to ffmpeg), not the full match.
set -euo pipefail
cd "$(dirname "$0")/.."
read -r URL SECTION OUT < <(uv run python -c "
from fv.config import load_config
y = load_config()['sources']['youtube']
print(y['url'], y.get('section', '*0-inf'), y['file'])")
mkdir -p "$(dirname "$OUT")"
uv run --with yt-dlp yt-dlp --no-playlist --download-sections "$SECTION" \
  -f "bv*[height<=1080][ext=mp4][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=1080][ext=mp4]+ba[ext=m4a]" \
  --merge-output-format mp4 -o "$OUT" "$URL"
