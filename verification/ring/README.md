# TP8 stable BFP ring reuse experiment

Can a dedicated mode-3 channel reuse its PXB buffers without exchanging a separate completion flag for every peer? This directory contains a synthetic experiment for EvoKernels 0.2.10 at bc90874. The optional overlay lives in a temporary source copy. The installed package and default dispatch are unchanged.

## Ordering argument

Use a single serialized stream on each rank, with whole kernels completing before the next launch on that channel. Each step must use the same eight ranks, eight CTAs, stable BFP mode and matching payload shape across ranks. Shapes may change between steps. Start with fresh channels and assume successful transfers, correct system-scope release/acquire semantics, coherent peer mappings, successful CTA barriers, monotonically increasing counters without wrap, and no abort or reset.

Consider a writer on rank d at step t+2 and an arbitrary reader s at step t.

1. At t+1, rank r = 2 floor(s/2) + (d mod 2) either is s or waits for its partner s to publish its PXB input. That publication follows completion of step t on s.
2. At t+1, rank d either is r or waits for r in the same-parity exchange. Each rank publishes to that group after its partner exchange and CTA synchronization.
3. Consequently d has a dependency on all eight previous kernels before it can start t+2. The PXB slot alternates every step. Four-slot host storage has an even longer reuse distance.

Whole-kernel serialization is important when a different CTA covers a given address at the next use. A dedicated channel is also essential. A subsequent ordinary launch could otherwise wait forever for a completion flag that this experiment never writes. The experiment retains both data exchanges, the subsequent result exchanges, and all their barriers and fences.

## What the checks cover

- Rattle checks the relay formula and the two-slot step arithmetic. It does not model CUDA execution.
- The hand-written ZeroLang leaves compute the adjacent-pair mask and the union of four masks. The host checks all 64 rank pairs and eight missing-pair controls.
- The Python partial-order model checks four steps. It assumes each represented exchange supplies its stated dependencies. Removing serialization or using only one slot loses the reuse guarantee. Removing either early exchange invalidates the two-phase argument. This is a check of sufficient conditions, not a demonstration of a GPU race.
- The source overlay checks the complete CUDA file digest before specializing only the completion wait and final notification in the experimental path. The topology model is hand-authored. There is no compiler-equivalence, liveness, failure-recovery or GPU memory-model proof here.

## Source revision

The host check regenerates the CUDA overlay in a temporary directory before
running the model checks. The source pin covers the entire 0.2.10 translation
unit. The changes since 0.2.7 are in the MHC path. The ring overlay retains
those upstream edits outside the modified protocol.

## Replay

From this directory, set ZERO_ROOT to a ZeroLang checkout (tested with 0.13.0), RATTLE_ROOT to the Rattle Bazel module, and run the following on Linux x86-64 with Node, Python and Bazel 9.3.1. The host checks also recompute the medians and win counts from ring.log and ring-0210.log.

```bash
./verify.sh
```

Run the GPU experiment only inside an offline test container with a CUDA development toolchain, PyTorch, Triton, Gloo, host-mapped shared memory, and eight idle SM120 GPUs with PXB peer access. Allow at least 16 GiB shared memory, unlimited locked memory and a writable temporary directory. Do not mix other collectives, streams, overlap, cancellation or recovery with this experimental protocol.

```bash
./gpu.sh
```

The script builds two template instantiations in a private extension cache. Separate channel objects capture reference and candidate graphs. The second process group reverses channel allocation. For each process group we vary input values and row counts over 32 steps, delay a rotating rank, and compare every output as BF16 bits. Independent timing rotates A/B order, discards two warm-up pairs, and records 12 pairs of 40 graph replays per shape. Each sample uses the slowest of eight ranks. Values below are median microseconds per collective on eight RTX 6000D GPUs.

### 0.2.10 replay (ring-0210.log)

Both 32-step runs were bitwise exact across all eight ranks. The candidate won all 12 pairs for each shape in each channel order.

| Rows | A | B | Change | A reversed | B reversed | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 81 | 35.28 | 33.18 | -5.950% | 35.20 | 33.59 | -4.578% |
| 296 | 66.68 | 64.81 | -2.809% | 66.50 | 64.83 | -2.503% |
| 641 | 105.50 | 103.73 | -1.674% | 105.51 | 103.69 | -1.723% |
| 1337 | 196.06 | 194.24 | -0.927% | 196.03 | 194.28 | -0.895% |

### Historical 0.2.7 replay (ring.log)

| Rows | A | B | Change | A reversed | B reversed | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 81 | 35.00 | 32.87 | −6.08% | 34.87 | 33.10 | −5.06% |
| 296 | 65.27 | 63.49 | −2.73% | 65.38 | 63.68 | −2.60% |
| 641 | 102.27 | 100.36 | −1.87% | 102.22 | 100.40 | −1.78% |
| 1337 | 188.72 | 186.92 | −0.96% | 188.84 | 186.92 | −1.02% |

All eight ranks had zero different output elements in both runs. These measurements compare two builds of the same algorithm within the experiment. They give no estimate of inference TPS or performance against an independently measured workload incumbent. Production use would require enforcing the channel lifetime contract and separately validating abort handling, mixed dispatch and scheduling.
