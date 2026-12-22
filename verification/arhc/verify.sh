#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
python3 screen.py
python3 report.py
bazel build --override_module=rattle="${RATTLE_ROOT:?set RATTLE_ROOT to the Rattle Bazel module directory}" //:arhc "$@"
