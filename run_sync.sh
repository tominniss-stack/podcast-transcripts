#!/usr/bin/env bash
set -euo pipefail

# Resolve script directory
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

# Prefer local .venv if present, otherwise fall back to python3 on PATH
if [ -x "$DIR/.venv/bin/python" ]; then
  PYTHON_BIN="$DIR/.venv/bin/python"
else
  PYTHON_BIN="python3"
fi

echo "=== [$(date)] Starting Podcast Sync ==="

# If a local feeds.conf exists, sync each feed defined there (Name|RSS_URL|Vault_Folder).
# Otherwise, fall back to PODCAST_FEED_URL and TRANSCRIPTS_REL_PATH from .env.
if [ -f "$DIR/feeds.conf" ]; then
  while IFS='|' read -r name feed_url folder || [ -n "${name:-}" ]; do
    # Skip blank lines and comments
    [[ -z "${name// }" || "$name" =~ ^[[:space:]]*# ]] && continue
    echo "--> Checking ${name}..."
    "$PYTHON_BIN" "$DIR/podcast_sync.py" \
      --feed "$feed_url" \
      --folder "$folder" "$@" || echo "Warning: ${name} sync encountered an error."
  done < "$DIR/feeds.conf"
else
  "$PYTHON_BIN" "$DIR/podcast_sync.py" "$@"
fi

echo "=== [$(date)] Sync Completed ==="
