#!/usr/bin/env bash
# Mac and Linux: installs what is missing, then opens Football Vision in your browser.
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  echo "Installing uv, which sets up Python for this project..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
echo "Getting ready. The first time takes a few minutes."
uv sync --frozen --no-dev
echo "Opening in your browser. Keep this window open while you use it."
uv run --frozen --no-dev python -m fv app
