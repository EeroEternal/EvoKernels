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
    cp "$root/epilogue.cuh" .
    for mode in original static early; do
        python3 "$root/fuse.py" "$source_file" "$mode"
    done
)
python3 screen.py
python3 report.py
bazel build --override_module=rattle="${RATTLE_ROOT:?set RATTLE_ROOT to the Rattle Bazel module directory}" //:arhc "$@"
