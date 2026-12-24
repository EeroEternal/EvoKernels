# Eight-row TP8 BFP reduction and HC normalization experiment

This directory holds an optional SM120 experiment for Qwen4-shaped decode. No installed API or dispatch changes. The fixed inputs are BF16 local projections [8, 2048], hyper and normalization output [8, 8192], injection logits [8, 4], and weights [8192]. It requires eight PXB ranks, eight blocks, 256 threads, and mode 1. Use only the included synthetic driver.

## Method

The reference calls HostMappedShmAllReduce.all_reduce and hc_combine_and_grouped_rmsnorm in a CUDA graph. The candidate keeps the BFP one-shot exchange, including packet quantization, accumulation and completion flags. It stages the reduced row in 4096 bytes of shared memory in place of writing the intermediate tensor. Each block's first 128 threads produce two uint4 packs each. After the barrier all 256 threads read one pack each and process four HC branches in groups of 1, 2 or 4.

The epilogue rounds the sigmoid scale and updated hyper to BF16 before computing the sum of squares. Within each eight-element pack it pairs (0,2), (1,3), (4,6), (5,7), then combines the even and odd pairs separately. The two XOR reduction stages use masks 16/8/4/2/1 and 4/2/1. This order was derived from the Triton 3.8 reference on SM120. Other compiler versions need separate checks.

The CUDA generator pins the full upstream file by digest. The static variant fetches the four pair packets in ascending order and unrolls the loops. It preserves the original ascending accumulation order. The early variant additionally loads hyper and weights before the exchange. For the four-branch configuration ptxas reported 64 bytes of stack per thread in the original variant, zero in static and early, and 72, 72 and 96 registers respectively.

## Synthetic evidence

Only the first row uses 0.2.10. The remaining rows are historical 0.2.7 measurements.

Eight RTX 6000D GPUs. Each row compares to the original two kernels in the same run. Median microseconds per graph replay across 12 alternating rounds, each with 80 replays after warm-up. Each sample uses the slowest rank. The final column gives the number of paired wins for group 4.

| Variant | Inputs | Reference | Group 1 | Group 2 | Group 4 | Wins |
|---|---:|---:|---:|---:|---:|---:|
| static 0.2.10 (static-0210.log) | 128 | 16.3866 | 16.9882 | 16.3998 | 15.8366 | 12/12 |
| original (base.log) | 32 | 16.4004 | 17.1686 | 16.4884 | 16.1182 | 12/12 |
| static | 32 | 16.4638 | 17.1044 | 16.4260 | 16.0152 | 12/12 |
| early | 128 | 16.4130 | 16.6690 | 16.3862 | 16.2956 | 12/12 |
| static (clean rebuild) | 128 | 16.4134 | 17.0450 | 16.4004 | 15.9400 | 12/12 |

All three group sizes in each run matched the reference bitwise for updated hyper and normalization output. The harness varies rank-local inputs, injection logits, weights and residuals. Each comparison starts from the same initial hyper. This is a synthetic measurement, separate from workload admission.

## Source revision

The host check regenerates the CUDA overlay in a temporary directory before
running the model checks. The source pin covers the entire 0.2.10 translation
unit. The changes since 0.2.7 are in the MHC path. The static fusion output
is byte-identical to the one generated from 0.2.7.

## Replay and limits

Run from this directory with Python 3 on Linux x86-64. For the optional host checks set ZERO_ROOT to a ZeroLang checkout (tested with 0.13.0) and RATTLE_ROOT to the Rattle Bazel module directory. Use Node with TypeScript support and Bazel 9.3.1.

```bash
./verify.sh
```

Rattle checks a mathematical model of the pack indices and their inverse, including the producer-to-consumer mapping. ZeroLang executes a hand-written offset leaf on all 64 row/branch endpoints. report.py checks the saved timing data. The checks do not establish compiler equivalence, peer memory ordering, abort safety or floating-point equivalence on arbitrary inputs.

Use an offline, dedicated eight-GPU container with CUDA development tools, PyTorch, Triton, Gloo, peer access, sufficient mapped host memory and a writable temporary directory. The script uses a private extension cache and temporary shared library.

```bash
./gpu.sh static
ARHC_CASES=128 ./gpu.sh static
./gpu.sh original
ARHC_CASES=128 ./gpu.sh early
```

The raw launch interface is private to this experiment. It assumes contiguous tensors on the current rank, the exact shapes above and a live channel with the original ring layout. It does not support other sizes, topologies, PLE boundaries, standalone HC combine or alternative communication algorithms. The intermediate AllReduce output is not materialized. A caller that observes this buffer cannot substitute the candidate.
