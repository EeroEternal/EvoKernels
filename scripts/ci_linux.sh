#!/usr/bin/env bash
set -euo pipefail
[[ "$(uname -s)" == Linux && -z "${GITHUB_ACTIONS:-}" ]] || exit 1
cd "$(dirname "$0")/.."
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
uv build --wheel --out-dir "$work"
python3 scripts/check_wheel_version.py "$work"/evokernels-*.whl
python3 -m zipfile -l "$(find "$work" -name "*.whl" -print -quit)" | grep -F ".dist-info/licenses/LICENSE" > /dev/null
uv venv "$work/venv"
uv pip install --python "$work/venv/bin/python" --no-index "$work"/*.whl
"$work/venv/bin/python" -I -m unittest discover -s tests "$@"

# Keep proof tooling out of the runtime wheel and its test environment.
if [[ "${EVOKERNELS_VERIFY_SM120:-0}" == 1 ]]; then
    verification/equiv/verify.sh ir --wheel "$work"/evokernels-*.whl
fi
