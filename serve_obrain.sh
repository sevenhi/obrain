#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OBRAIN="${OBRAIN_ROOT:-$SCRIPT_DIR/../obrain}"
PYTHON="${OBRAIN_PYTHON:-$SCRIPT_DIR/../.venvs/obrain-mkdocs/bin/python}"
PORT="${PORT:-8000}"

if [[ ! -x "$PYTHON" ]]; then
  PYTHON="${OBRAIN_PYTHON:-python3}"
fi

if [[ "${1:-}" == "--build" && $# -eq 1 ]]; then
  TEMPORARY="$(mktemp -d "${TMPDIR:-/tmp}/obrain-preview.XXXXXXXX")"
  trap 'rm -rf -- "$TEMPORARY"' EXIT
  "$PYTHON" "$OBRAIN/tools/build_site.py" --root "$OBRAIN" --mode preview --output "$TEMPORARY/site"
  SITE="$TEMPORARY/site"
elif [[ "${1:-}" == "--site" && $# -eq 2 ]]; then
  SITE="$2"
elif [[ $# -eq 0 ]]; then
  SITE="$OBRAIN/site"
else
  printf 'Usage: %s [--build | --site DIRECTORY]\n' "$0" >&2
  exit 2
fi

if [[ ! -f "$SITE/index.html" ]]; then
  printf 'Missing build: %s; use --build or --site DIRECTORY\n' "$SITE" >&2
  exit 1
fi

printf 'Obrain: http://127.0.0.1:%s (Ctrl-C to stop)\n' "$PORT"
"$PYTHON" -m http.server "$PORT" --bind 127.0.0.1 --directory "$SITE"
