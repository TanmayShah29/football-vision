#!/usr/bin/env bash
# Download selected clips from the DFL Bundesliga Data Shootout (Kaggle competition).
# Before the first run: accept the competition rules at
#   https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout/rules
# and put KAGGLE_USERNAME / KAGGLE_KEY in .env.
# The full competition archive is very large, so this fetches only the files you name.
#
# Usage: scripts/download_dfl.sh                 # list the competition's files
#        scripts/download_dfl.sh <file> [<file>]  # e.g. clips/08fd33_4.mp4
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
COMP=dfl-bundesliga-data-shootout
DEST=data/dfl
mkdir -p "$DEST"
if [ $# -eq 0 ]; then
  uv run kaggle competitions files -c "$COMP" --page-size 200
  exit 0
fi
for f in "$@"; do
  uv run kaggle competitions download -c "$COMP" -f "$f" -p "$DEST"
done
(cd "$DEST" && for z in *.zip; do [ -e "$z" ] && unzip -o -q "$z" && rm "$z"; done) || true
ls -lh "$DEST"
