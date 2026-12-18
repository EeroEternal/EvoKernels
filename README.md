# EvoKernels

A standalone Python library for inference operators shared across engine projects.
The SM120 package contains the CUDA, Triton and FlashInfer integration sources
from XEngine at `c48a075e44219373073b9c3b51f577d707037a5e`. Its matching zstep
revision is `6b357ba25805692b1d67802315b50ed312c81eba`. XEngine's MIT notices
and license are retained. Third-party FlashInfer and b12x are supplied by the
offline runtime. The wheel does not redistribute the upstream overlay.

| Module under `evokernels.sm120` | Contents |
| --- | --- |
| `dsv41_native_ops`, `b12x_w4a8_compact` | DeepSeek Triton attention, FlashInfer MXFP8, adaptive CuTe W4A8 MoE |
| `qwen35_ops`, `qwen4_ops`, `hy4_ops`, `tree_gdn` | Model operators, GDN, CUDA helpers and Top-K |
| `primitives`, `moe_router`, `norm_quant` | Shared Triton primitives, routing and RMSNorm quantization |
| `nvfp4_attn_preprocess`, `mla_prefill_patch` | CUDA preprocessing and optional FlashInfer transforms |
| `shm_allreduce`, `kv_rans_codec` | PCIe shared memory collectives and KV compression |

Importing the package does not install FlashInfer patches. The optional install
functions modify process state and should only be invoked during explicit
worker initialization. The standalone modules use the EVOKERNELS_ prefix for
configuration. Offline GPU execution also needs compatible Triton, NumPy,
CUDA build tools and operator-specific dependencies such as CuTe DSL and b12x.

## Usage

Build with `uv build --wheel`. Install the wheel into an offline GPU runtime
that already contains compatible CUDA, PyTorch and FlashInfer builds.

```sh
python -m pip install --no-index --no-deps dist/evokernels-0.2.0-py3-none-any.whl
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

The smoke script also checks Triton RMSNorm quantization and CUDA NVFP4 K/V
packing, scales and QK correction. It does not certify every operator or measure
throughput.

## Evolith integration

Evolith checks source parity via `evolith evokernels-check` and accepts
`git diff --full-index` patches for existing files under `src/evokernels/sm120/`
through `evolith zstep-submit`. It translates edits into the isolated engine
sandbox. Both engines retain their offline source layout and existing checks.
The wheel is not automatically loaded by serving processes.

Use the Evolith guide `docs/evokernels.md` for the baseline check, automatic
campaigns and reviewing returned patches. The library never approves a winner.
