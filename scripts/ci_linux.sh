#!/usr/bin/env bash
set -euo pipefail
[[ "$(uname -s)" == Linux && -z "${GITHUB_ACTIONS:-}" ]] || exit 1
cd "$(dirname "$0")/.."
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
uv build --wheel --out-dir "$work"
uv venv "$work/venv"
uv pip install --python "$work/venv/bin/python" --no-index "$work"/*.whl
"$work/venv/bin/python" -I -m unittest discover -s tests "$@"
