#!/usr/bin/env bash
# Dedicated offline SM120 test container, eight PXB GPUs.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
root="$PWD"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export PYTHONPATH="$root/../../src${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR="$work/ext"
export ARHC_LIBRARY="$work/arhc.so"
export OMP_NUM_THREADS=1
cp epilogue.cuh "$work/"
cd "$work"
python3 "$root/fuse.py" "$root/../../src/evokernels/sm120/csrc/shm_allreduce_kernels.cu" "${1:-static}"
nvcc -arch=sm_120 -O3 --shared --compiler-options -fPIC -Xptxas=-v generated.cu -o "$ARHC_LIBRARY"
python3 -c 'from evokernels.sm120.shm_allreduce import get_host_mapped_allreduce_extension as build; build()'
python3 -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29501 --nproc-per-node=8 "$root/bench.py"
