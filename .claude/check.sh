#!/usr/bin/env bash
# Stop-hook check: lint + tests. Keep it fast (no model inference here).
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.uv-cache}"
uv run --frozen ruff check src scripts tests
uv run --frozen pytest -q tests
