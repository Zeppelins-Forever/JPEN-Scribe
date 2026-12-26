#!/usr/bin/env sh
# Start JPEN Scribe (macOS / Linux).
cd "$(dirname "$0")" || exit 1
if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed. Install it with:  curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi
exec uv run jpen-scribe "$@"
