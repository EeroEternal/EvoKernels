# EvoKernels

A standalone Python library for inference operators shared across engine projects.
The SM120 package contains the CUDA, Triton and FlashInfer integration sources
from XEngine at `d25cfd58ebf1122b942fe3ec723d7cb0c1bf741c`. XEngine's MIT notices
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
python -m pip install --no-index --no-deps dist/evokernels-0.2.10-py3-none-any.whl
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
- Run `python scripts/check_local_top2.py` in the offline SM120 runtime.
  It checks that the Split-V vectorized BF16 Top-2 reduction matches exact
  `(val DESC, idx ASC)` tie-breaking across aligned, unaligned and CUDA Graph
  replays.
- Run `python scripts/check_reserved_slots.py` in the offline SM120 runtime.
  It checks that padded QSA rows and grouped GDN verification leave the
  reserved slot unchanged while matching independent per-row scratch storage.
- Run `python scripts/check_sm120.py` inside the offline SM120 runtime with
  the wheel installed. This synthetic smoke test compares signed unit inputs
  against a PyTorch reference and checks output buffer reuse.

The smoke script also checks Triton RMSNorm quantization and CUDA NVFP4 K/V
packing, scales and QK correction. It does not certify every operator or measure
throughput.

## Evolith integration

The XEngine SM120 worker installs a pinned
wheel offline and imports `evokernels.sm120` directly. See the
[historical 0.2.0 validation report](docs/sm120-wheel-validation.md) for artifact identities,
test coverage and the unresolved GDN accuracy gate.

Evolith projects reviewed kernel edits into the candidate wheel before
measurement. Correctness, independent measurements and admission remain
in the coordinator. Running services require a separate deployment decision.

For planned multi-backend onboarding (`sm90`, `sm100`, `dcu`, `ascend`, `sail`),
see [docs/multi-backend-layout.md](docs/multi-backend-layout.md) and
`evokernels.BACKEND_LAYOUTS` / `evokernels.installed_backends()`.

## SM120 row order in compressed AllReduce

For TP8 prefill on PXB hosts, construct `HostMappedShmAllReduce` with
`enable_pxb_p2p=True, enable_pxb_bfp=1, blocks=8, stable_bfp_rows=True`
on **every rank**. Pass the same two-dimensional shape on all ranks.
This option defaults to false. It applies to the two-shot compressed
`all_reduce` path for contiguous BF16 matrices with 2048 columns. The existing
small-message path, uncompressed size window and fused operators are unchanged.

The usual flat partition can assign a column to a different reducing rank
when the row moves. Local and remote operands are rounded differently.
The optional layout assigns each 256-column stripe to a fixed owner on
every row, without an extra transpose buffer or collective launch. This
changes the rounding pattern relative to the default. It does not guarantee
identical model outputs across batch sizes or equivalence to uncompressed BF16.

To compare with an explicit transpose and check row permutations, run
`torchrun --nproc-per-node=8 scripts/check_stable_bfp_rows.py` in the offline
GPU environment with the candidate wheel installed and sufficient shared memory.

### SM120 GDN decode parity

Run `python scripts/check_gdn_decode.py` against an installed wheel on SM120
with Triton 3.8. It compares the four-value-head CUDA paths with the Triton
fallback on identical initial state, including inactive rows and both gate
functions. The dot-product contraction order follows the generated SM120
instructions. Recheck this assumption after compiler updates. These finite
tests do not guarantee identical results for all inputs or other targets.

### Wheel version check

Fetch the latest main branch before running Linux CI on a PR. CI compares
wheel inputs with local `origin/main` and requires a higher numeric X.Y.Z
version when they change. Set `EVOKERNELS_BASE_REF` to a fetched base
commit for an offline checkout. Recheck after another release merges.
