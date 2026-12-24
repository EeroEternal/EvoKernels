# Qwen4 HC Split-K scratch

Run from the repository root on Linux with Bazel 9.3.1, a Rattle source
checkout, Python 3.10+ and a working ZeroLang Node CLI with isolated leaf
execution. The first Rattle build can be expensive.

```sh
export RATTLE_ROOT=/path/to/rattle/rattle
export ZERO_ROOT=/path/to/zerolang
verification/hc_splitk/verify.sh
```

For just the source and boundary checks run
`python3 verification/hc_splitk/screen.py`. For the separate GPU differential
test run `python3 scripts/check_hc_mix.py` with the matching wheel installed.

## Model and assumptions

In `qwen4_ops.py`, the fast path sends rows 1–3 to GEMV. Split-K uses
M = 4–64 rows, N = 256 or 260 columns and eight K splits. In units of
FP32 elements the masked store and both reduction reads use
`(split * M + row) * N + column`. Injection reads columns 256–259.
The Rattle contracts allow the entire interval 256–260.

* `plane`, `index` and `unique` bound live accesses and prove distinct
  coordinates have distinct indices within one layout. `injection` checks
  the injection read formula. `k_lane` recovers the split, step and lane
  from the input K index for eight steps of 128 elements.
* `start` and `end` assume an FP32-aligned storage base, a nonnegative
  signed 64-bit BF16 storage offset and a contiguous 2-D slice of width
  at least 8192. Skipping one BF16 for odd offsets aligns the view.
  Its exclusive end is at most `1 + 4160 * M` BF16 elements, within
  `8192 * M`. Narrowing to the even count avoids depending on the parity
  of the full slice length. For example, 7 rows of width 8193 have odd
  length even at offset zero.
* The handwritten ZeroLang leaf reads seven little-endian bytes
  (M, split, row, injection flag, two-byte column, offset low byte).
  It returns the exclusive BF16 end relative to the slice. Only offset
  parity matters. The host compares 140 cases with a pitch-based oracle
  and checks masked row and column ranges for all 122 dispatched shapes.

The source guard pins three reviewed function bodies including decorators.
It must reject edits to padding, producer pitch and injection indexing.
Review any drift against the model before updating hashes. To exercise
the proof independently, replace the body of `start` with `0` in a
disposable copy and rebuild. The alignment contract must fail.

The pins detect source changes. The correspondence from Triton to Rattle
is manually reviewed. This does not prove compiled GPU code, floating-point
results, buffer lifetimes, disjoint caller allocations or launch ordering.
