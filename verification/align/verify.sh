#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 screen.py | cmp - samples.json
python3 bind.py | cmp - <(sed -n '/^\/\/ ZeroLang samples/,$p' src/lib.rt)
bazel build --override_module=rattle="${RATTLE_ROOT:?set RATTLE_ROOT to the Rattle Bazel module directory}" //:moe "$@"
