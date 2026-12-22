#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
python3 ring_zero.py
python3 ring_model.py
bazel build --override_module=rattle="${RATTLE_ROOT:?set RATTLE_ROOT to the Rattle Bazel module directory}" //:tp8ring "$@"
