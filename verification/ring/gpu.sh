#!/usr/bin/env bash
# Run inside an offline SM120 test container with a dedicated set of eight GPUs.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE W9_DEDICATED
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export TORCH_EXTENSIONS_DIR="$work/extensions"
export PYTHONPATH="$work${PYTHONPATH:+:$PYTHONPATH}"
cp -r ../../src/evokernels "$work/"
(
    cd "$work"
    python3 "$OLDPWD/ring_overlay.py" evokernels/sm120/csrc/shm_allreduce_kernels.cu
    mv ring.cu evokernels/sm120/csrc/shm_allreduce_kernels.cu
)
python3 -c 'from evokernels.sm120.shm_allreduce import get_host_mapped_allreduce_extension as build; build()'
for reverse in 0 1; do
    W9_REVERSE=$reverse python3 -m torch.distributed.run --master-addr=127.0.0.1 \
        --master-port=29501 --nproc-per-node=8 ring_gpu.py
done
