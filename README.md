# EvoKernels

A standalone Python library for inference operators shared across engine projects.
The first adapter follows the MXFP8 linear interface used in XEngine on SM120.
It calls the installed FlashInfer implementation without modifying its modules.

## Usage

Build with `uv build --wheel`. Install the wheel into an offline GPU runtime
that already contains compatible CUDA, PyTorch and FlashInfer builds.

```sh
python -m pip install --no-index --no-deps dist/evokernels-0.1.0-py3-none-any.whl
```

Bind once at startup. Pass BF16 activations and existing prepacked weights.

```python
from evokernels import FlashInferMXFP8

ops = FlashInferMXFP8()

def linear(x, weight_fp8, weight_sf_swizzled, out=None):
    x_fp8, x_sf = ops.quantize(x)
    return ops.linear_from_quant(x_fp8, x_sf, weight_fp8, weight_sf_swizzled, out=out)
```

Inputs are CUDA matrices on one device. Use contiguous E4M3 weights in
[N, K] order, swizzled UE8M0 scales for both operands and a separate contiguous
BF16 [M, N] output buffer. The adapter transposes the weight view for FlashInfer.
Callers must supply valid packed scales and supported dimensions. Backend
errors propagate to the caller. There is no implicit fallback or tuning.

## Verification

- Run `./scripts/ci_linux.sh --quiet` on intranet Linux with uv. It builds a
  wheel and tests the installed package with CPU test doubles.
- Run `python scripts/check_sm120.py` inside the offline SM120 runtime with
  the wheel installed. This synthetic smoke test compares signed unit inputs
  against a PyTorch reference and checks output buffer reuse.

The adapter is opt-in. Engine integration, alternative kernels and workload
dispatch are future work. Correctness gates, independent measurements and
promotion decisions stay with Evolith. No speedup is claimed.
