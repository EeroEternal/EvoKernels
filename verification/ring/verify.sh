#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
root="$PWD"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
source_file="$root/../../src/evokernels/sm120/csrc/shm_allreduce_kernels.cu"
(
    cd "$work"
    python3 "$root/ring_overlay.py" "$source_file"
)
python3 ring_zero.py
python3 ring_model.py
bazel build --override_module=rattle="${RATTLE_ROOT:?set RATTLE_ROOT to the Rattle Bazel module directory}" //:tp8ring "$@"
