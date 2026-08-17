#!/usr/bin/env bash
# Link the SURE harness model root into this repo (deployment by symlink).
#
# Deployment units (sure/models/<Model__Name>/ with their own .venv, weights,
# and MCP server) stay owned by the harness; this repo only links to them.
#
# Usage:
#   ./link_sure_harness.sh /path/to/sure-harness          # harness repo root
#   ./link_sure_harness.sh /path/to/sure/models           # a models dir directly
#   SURE_HARNESS_ROOT=/path/to/sure-harness ./link_sure_harness.sh
#
# Creates:  models/sure -> <resolved models dir>
# Then prints the per-category readiness report.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${1:-${SURE_HARNESS_ROOT:-}}"

if [ -z "$ROOT" ]; then
    echo "Usage: $0 /path/to/sure-harness   (or set SURE_HARNESS_ROOT)" >&2
    exit 1
fi

ROOT="$(cd "$ROOT" && pwd)"

# Accept: a models dir itself, a harness repo root, or a legacy SURE-EVAL root.
if [ "$(basename "$ROOT")" = "models" ]; then
    TARGET="$ROOT"
elif [ -d "$ROOT/sure/models" ]; then
    TARGET="$ROOT/sure/models"
elif [ -d "$ROOT/src/sure_eval/models" ]; then
    TARGET="$ROOT/src/sure_eval/models"
else
    echo "error: no models dir found under $ROOT" >&2
    echo "  looked for: $ROOT/sure/models, $ROOT/src/sure_eval/models" >&2
    exit 1
fi

mkdir -p "$REPO_ROOT/models"
ln -sfn "$TARGET" "$REPO_ROOT/models/sure"
echo "linked: models/sure -> $TARGET"
echo

cd "$REPO_ROOT"
python3 -m audio_agent.harness.doctor || true
