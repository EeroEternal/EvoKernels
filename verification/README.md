# SM120 router and grouping checks

These checks cover two kernels in the 0.2.10 wheel. They are optional and run
outside the installed runtime. The Linux CI entry point checks the wheel it just
built, including uncommitted edits. Source drift in either extracted function
fails before compilation and needs review.

## Offline IR checks

Use Python 3.12, Clang 23.1.3 with NVPTX and the dependencies in
`equiv/requirements.txt`. From the repository root run

```sh
python3.12 -m venv verification/equiv/.venv
verification/equiv/.venv/bin/python -m pip install -r verification/equiv/requirements.txt
EVOKERNELS_VERIFY_SM120=1 ./scripts/ci_linux.sh
```

For a specific wheel or Git commit, run one of

```sh
verification/equiv/verify.sh ir --wheel dist/evokernels-0.2.10-py3-none-any.whl
verification/equiv/verify.sh ir --ref HEAD
```

Without arguments the IR runner reads HEAD. The result in
`verification/equiv/out/result.json` records the wheel digest or commit,
compiler versions, 35 replayed queries and negative controls. Each query checks
that its assumptions are satisfiable before looking for a counterexample.
Unknown results and timeouts fail the run. The command-line replay uses the
same Z3 version. Use a separate absolute `--out` directory per concurrent run.

## Model checks

For the additional model checks, point ZERO_ROOT at a ZeroLang checkout
with its CLI dependencies installed and RATTLE_ROOT at the Rattle Bazel
module directory. The sample checks require Node with TypeScript support and
a Linux environment supporting ZeroLang guest isolation. With Bazel 9.3.1
and the Rattle toolchain available, run

```sh
verification/equiv/verify.sh all --ref HEAD
```

The model projects compare ZeroLang samples and generated bindings, then
build the Rattle contracts with AnTT. The IR-only path parses a restricted
arithmetic subset of the pinned Rattle functions. It does not rebuild the
proofs. Review the contracts, instructions and assumptions before changing
any digest or compiler version.

## Scope

* Router, 17 integer checks. For 256 experts with nonnegative FP32
  probability encodings from positive zero to one, the packed key is positive
  and sorts by score then ascending ID. The verifier follows the unrolled
  TTIR for seven mask updates and eight outputs. The argument that each
  signed maximum selects a remaining key is by induction.
* Floating point, four checks. For the same range, compare IEEE ordering
  with unsigned bit order. Follow the PTX weight conversion and store.
  Under IEEE nearest-even conversion the BF16 result has encoding distance
  at most 32768 FP32 steps and absolute error at most 1/512. This assumes
  the quotient lies in range. Softmax, division accuracy and hardware
  handling of subnormals are outside the proof.
* Grouping, five integer checks. A reviewed Clang device IR template with
  stand-in declarations for CUDA builtins binds 19 operands. Check input
  bounds, tile count, each prefix contribution, padding and slot arithmetic.
* Concurrency, nine checks. In one 256-thread block with 64 routes, check
  five producer-consumer dependencies by barrier phase, increment size,
  disjoint slots and full-warp mask coverage. Assume uniform barriers,
  visibility, linearizable atomics returning the old count, ordered tile
  intervals, correct ballot/popcount semantics and valid disjoint buffers.
  This abstraction does not enumerate all CUDA executions.

Negative controls recompile edited kernels and check for expected failures.
The rounding control mutates PTX text directly. Neither the model nor
the digest checks verify dispatch, the whole wheel, SASS or performance.

## Qwen4 HC Split-K scratch

The separate [HC checks](hc_splitk/README.md) cover index arithmetic,
alignment and capacity in the 0.2.10 down projection.
