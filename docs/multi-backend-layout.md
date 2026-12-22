# Multi-Backend Subpackage Layout

EvoKernels organizes self-contained L1 operator implementations by hardware backend
while sharing backend-agnostic helpers at top level (`env_config`, `kv_lossless_codec`,
`mxfp8`, `numa_pin`, `backends`).

## Canonical Directory & Projection Mapping

| Backend | Status | EvoKernels Package | XEngine Projection | Allowed `csrc/` Subdirs & Extensions |
| --- | --- | --- | --- | --- |
| `sm120` | `active` | `src/evokernels/sm120/` | `worker/xengine_worker/kernels_sm120/` | `csrc/*.{cpp,cu,cuh}` |
| `sm90` | `planned` | `src/evokernels/sm90/` | `worker/xengine_worker/kernels_sm90/` | `csrc/*.{cpp,cu,cuh}` |
| `sm100` | `planned` | `src/evokernels/sm100/` | `worker/xengine_worker/kernels_sm100/` | `csrc/*.{cpp,cu,cuh}` |
| `dcu` | `planned` | `src/evokernels/dcu/` | `worker/xengine_worker/kernels_dcu/` | `csrc/*.{cpp,hip,cu,cuh,h,hpp}` |
| `ascend` | `planned` | `src/evokernels/ascend/` | `worker/xengine_worker/kernels_ascend/` | `csrc/*.{cpp,h,hpp}` |
| `sail` | `planned` | `src/evokernels/sail/` | `worker/xengine_worker/kernels_sail/` | `csrc/*.{cpp,cu,cuh,h,hpp}`, `csrc/kernels/*.{cpp,cu,cuh,h,hpp}` |

All backends additionally allow `<name>.py` at the backend root and `primitives/<name>.py`.

## Progressive Onboarding Rules

1. **No empty placeholder subpackages in the wheel**: A planned backend directory
   (`src/evokernels/<backend>/`) is only created and marked `status="active"` in
   `src/evokernels/backends.py` once its portable L1 operators are migrated from XEngine
   with verified source parity. Shipping empty placeholder directories would cause
   `evolith evokernels-check` and `frozen_wheel()` to detect inventory drift against
   XEngine checkouts that do not yet consume that backend from the wheel.
2. **Strict L1 portability**: Every Python module under `src/evokernels/<backend>/` must
   pass AST import verification (`validate_backend_tree`) with zero `xengine_worker` /
   `zstep_worker` imports and zero relative imports escaping into non-portable engine
   modules (such as `xengine_worker.dcu_config` or `xengine_worker.runtime_loop`).
   Engine-coupled orchestration remains in XEngine; never strip required engine
   dependencies merely to force portability.
3. **Offline wheel verification**:
   - Run `./scripts/ci_linux.sh` in `EvoKernels` on intranet Linux to build the wheel and
     verify installed-wheel layout, portability, and unit tests.
   - Run `evolith evokernels-check ../EvoKernels ../XEngine --backend <backend>` (or
     `--backend auto`) from `Evolith` to confirm exact inventory and reversible
     identifier parity before pinning a new wheel version in XEngine.
   - Run operator smoke tests and full XEngine end-to-end serving verification inside
     the compatible offline hardware container before deployment approval.
