# SM120 wheel migration validation

The local integration branches use the same offline wheel in both workers.
Production promotion remains blocked by the Qwen GDN parity gate.

| Artifact | Revision or digest |
| --- | --- |
| XEngine | `b2460d6ac5f4cc639515f906c87e021765b39e9d` |
| zstep | `58fcddeeaf504f446f201b043b9be8a438436641` |
| EvoKernels package source | `d0c3eb3` |
| evokernels-0.2.0-py3-none-any.whl SHA-256 | `e44b06d691e50715a4828899e0645011bdfbcef2e9001eb21e371e13939302f8` |

The worker packages exclude the local SM120 source tree. Models import
`evokernels.sm120`. The reviewed source tree is retained for static checks
and source evolution. Both engine CI scripts and Dockerfiles verify the
bundled artifact before installing it offline.

## Environment and scope

NVIDIA RTX 6000D, SM120, Linux, Python 3.12, preloaded vLLM 0.34.0 base,
network disabled, no image pulls, 32 GiB shared memory. The historical
0.31.0 reference image was unavailable. Results are operator and integration
checks with synthetic inputs. No throughput or end-to-end quality claim follows.

| Check | XEngine | zstep |
| --- | --- | --- |
| Intranet Linux CI | Passed | Passed |
| Installed worker, wheel, CUDA Graph and NVFP4 checks | 10 passed | 10 passed |
| DeepSeek native operator tests | 9 passed | 9 passed |
| Eight-GPU extended suite | 61 passed, 4 failed, 9 skipped | 61 passed, 4 failed, 9 skipped |

The installed worker check verified the legacy SM120 package was absent
from the installed worker, the model functions resolved to the wheel and
the captured graph handled fresh inputs. The extended suite ran before
the final worker packaging exclusion and backend initialization guard.
Test groups overlap and should not be summed.

## GDN failure

`test_gdn_vk_decode_modes_zero_ulp_vs_triton` at 64 rows, 61 active,
exceeded the 1 BF16 ULP tolerance. Each of split_3op, split_2op, cluster2
and auto measured 2 ULP. The original XEngine revision `c48a075` reproduced
all four failures on the same image. The tolerance remains unchanged.

A separate same-device comparison used the test's input generation and
seed formula with five row pairs across all four modes. Convolution state,
SSM state, gated CUDA output and gated Triton reference each matched their
pre-migration source counterpart exactly in all 20 comparisons.

| Rows | Active | Maximum CUDA vs Triton BF16 ULP |
| ---: | ---: | ---: |
| 1 | 1 | 0 |
| 8 | 8 | 0 |
| 16 | 13 | 1 |
| 64 | 61 | 2 |
| 97 | 94 | 3 |

The last case was an additional diagnostic. The skipped tests require a
Qwen3.5-35B-A3B checkpoint (one) or Hygon DCU hardware (eight).

## Reproduction

From either engine checkout in the offline GPU container, use the vendor
wheel from that checkout and run the following groups. For the installed
worker check, use an isolated working directory outside the checkout and
remove the source tree from PYTHONPATH.

```bash
(cd worker/third_party && sha256sum -c evokernels.sha256 && \
 python3 -m pip install --no-index --no-deps --force-reinstall evokernels-0.2.0-py3-none-any.whl)
python3 -m pip install --no-index --no-build-isolation --no-deps ./worker
tests="$PWD/worker/tests"
(cd /tmp && env -u PYTHONPATH python3 -m pytest --import-mode=importlib -q \
 "$tests/test_evokernels_wheel.py" "$tests/test_sm120_attn_register_recycling.py")
python3 -m pytest -q worker/tests/test_dsv41_sm120_native_ops.py
python3 -m pytest -q -rs worker/tests/test_dram_kv_tier.py \
 worker/tests/test_topk_canon.py worker/tests/phase0 worker/tests/phase2 worker/tests/phase3
```
