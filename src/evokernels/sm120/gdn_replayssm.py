# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""GDN ReplaySSM Verify Kernel, Scaled `hi+lo` FP16 Math, and `uint2` State IO for SM120.

Implements the vLLM 0.36 Gated DeltaNet (GDN) ReplaySSM speculative-verify contract:
1. Checkpoint + ring buffer `(d_cache, k_cache, g_cache)` of length `R = B + 1 + T`,
   with per-slot `(ring_start, num_committed)` trackers and in-place checkpoint flush
   whenever `num_committed + q > B`.
2. Scaled `hi + lo` FP16 split-dot accumulation (`LO_SCALE = 2048.0`,
   `LO_UNSCALE = 1.0 / 2048.0`) keeping ~22-bit FP32-like accuracy without FP16
   residual underflow down to `|x| = 2^-14`.
3. Vectorized 64-bit `uint2` (4xBF16 / 4xFP16) state load/store helpers and SM120
   alignment guards mirroring vLLM PR #72290 (`load_state4` / `store_state4`).

Pure-Python reference routines use only the Python standard library so CPU-only CI
validates mathematical equivalence, tracker rollback/commit, and ring wraparound
without requiring NumPy, PyTorch, or CUDA. GPU Triton kernels are lazy-loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Any, Sequence

# Scaled `hi + lo` FP16 split constants: multiplying the FP32 residual by 2^11
# keeps it a normal FP16 down to |x| = 2^-14 (unscaled underflows below 2^-3).
LO_SCALE: float = 2048.0
LO_UNSCALE: float = 1.0 / 2048.0
NULL_SLOT_ID: int = -1
MAX_REPLAYSSM_QUERY_LEN: int = 8
UINT2_ALIGNMENT_BYTES: int = 8
UINT2_STATE_ELEMENTS: int = 4

# Reference CUDA C++ device helpers (mirroring vLLM #72290) for 64-bit uint2
# vectorized 4xBF16 / 4xFP16 state IO and 16-byte-aligned shared state tiles.
UINT2_STATE4_CUDA_SOURCE: str = r"""
template <typename StateT>
__device__ __forceinline__ float4 load_state4(const StateT* state);

template <>
__device__ __forceinline__ float4
load_state4<__nv_bfloat16>(const __nv_bfloat16* state) {
  const uint2 raw = *reinterpret_cast<const uint2*>(state);
  const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
  const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
  return make_float4(__bfloat162float(lo.x), __bfloat162float(lo.y),
                     __bfloat162float(hi.x), __bfloat162float(hi.y));
}

template <>
__device__ __forceinline__ float4 load_state4<__half>(const __half* state) {
  const uint2 raw = *reinterpret_cast<const uint2*>(state);
  const __half2 lo = *reinterpret_cast<const __half2*>(&raw.x);
  const __half2 hi = *reinterpret_cast<const __half2*>(&raw.y);
  return make_float4(__half2float(lo.x), __half2float(lo.y),
                     __half2float(hi.x), __half2float(hi.y));
}

template <typename StateT>
__device__ __forceinline__ void store_state4(StateT* state, float4 value);

template <>
__device__ __forceinline__ void store_state4<__nv_bfloat16>(
    __nv_bfloat16* state, float4 value) {
  const __nv_bfloat162 lo = __floats2bfloat162_rn(value.x, value.y);
  const __nv_bfloat162 hi = __floats2bfloat162_rn(value.z, value.w);
  uint2 raw;
  raw.x = *reinterpret_cast<const uint32_t*>(&lo);
  raw.y = *reinterpret_cast<const uint32_t*>(&hi);
  *reinterpret_cast<uint2*>(state) = raw;
}

template <>
__device__ __forceinline__ void store_state4<__half>(
    __half* state, float4 value) {
  const __half2 lo = __floats2half2_rn(value.x, value.y);
  const __half2 hi = __floats2half2_rn(value.z, value.w);
  uint2 raw;
  raw.x = *reinterpret_cast<const uint32_t*>(&lo);
  raw.y = *reinterpret_cast<const uint32_t*>(&hi);
  *reinterpret_cast<uint2*>(state) = raw;
}
""".strip()


def _round_fp32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def round_fp16(value: float) -> float:
    """Round a scalar to IEEE-754 float16 (RNE), clamping finite overflow to +/-65504."""
    f = float(value)
    if math.isnan(f) or math.isinf(f):
        return f
    if f > 65504.0:
        return 65504.0
    if f < -65504.0:
        return -65504.0
    return struct.unpack("<e", struct.pack("<e", f))[0]


def round_bf16(value: float) -> float:
    """Round a scalar to IEEE-754 bfloat16 (round-to-nearest-even)."""
    bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000:
        out_bits = (bits & 0xFFFF_0000) | 0x0040_0000
    else:
        lsb = (bits >> 16) & 1
        out_bits = (bits + 0x7FFF + lsb) & 0xFFFF_0000
    return struct.unpack("<f", struct.pack("<I", out_bits))[0]


def split_hi_lo_fp16(value: float) -> tuple[float, float]:
    """Split an FP32 scalar into `(hi, lo)` FP16 pair such that `value ~= hi + lo * LO_UNSCALE`."""
    x = _round_fp32(value)
    hi = round_fp16(x)
    lo = round_fp16(_round_fp32((x - hi) * LO_SCALE))
    return hi, lo


def split_hi_lo_dot_fp16(lhs: Sequence[float], rhs: Sequence[float]) -> float:
    """Compute a dot product using scaled `hi + lo` FP16 splitting with FP32 accumulation.

    Matches `tl.dot(a_hi, b_hi, (tl.dot(a_lo, b_hi) + tl.dot(a_hi, b_lo)) * LO_UNSCALE)`.
    """
    if len(lhs) != len(rhs):
        raise ValueError(f"Vector length mismatch: {len(lhs)} vs {len(rhs)}")
    hi_hi = 0.0
    hi_lo = 0.0
    lo_hi = 0.0
    for a_val, b_val in zip(lhs, rhs):
        a_hi, a_lo = split_hi_lo_fp16(a_val)
        b_hi, b_lo = split_hi_lo_fp16(b_val)
        hi_hi = _round_fp32(hi_hi + a_hi * b_hi)
        hi_lo = _round_fp32(hi_lo + a_hi * b_lo)
        lo_hi = _round_fp32(lo_hi + a_lo * b_hi)
    return _round_fp32(hi_hi + _round_fp32((hi_lo + lo_hi) * LO_UNSCALE))


def _softplus(x: float, threshold: float = 20.0) -> float:
    return math.log1p(math.exp(x)) if x <= threshold else x


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _l2_normalize(vec: Sequence[float], scale: float = 1.0, eps: float = 1e-6) -> list[float]:
    norm_sq = sum(float(v) * float(v) for v in vec)
    inv = scale / math.sqrt(norm_sq + eps)
    return [float(v) * inv for v in vec]


def check_uint2_state4_alignment(
    data_ptr: int,
    head_k_dim: int,
    *,
    element_size: int = 2,
    row_stride_elems: int | None = None,
) -> None:
    """Validate 64-bit `uint2` (4x16-bit) state load/store alignment preconditions."""
    if element_size != 2:
        raise ValueError(
            f"uint2 load_state4/store_state4 requires 16-bit BF16/FP16 state "
            f"(element_size=2), got element_size={element_size}"
        )
    if head_k_dim <= 0 or (head_k_dim % UINT2_STATE_ELEMENTS) != 0:
        raise ValueError(
            f"uint2 state IO requires head_k_dim divisible by {UINT2_STATE_ELEMENTS}, "
            f"got head_k_dim={head_k_dim}"
        )
    if data_ptr < 0 or (data_ptr % UINT2_ALIGNMENT_BYTES) != 0:
        raise ValueError(
            f"uint2 state IO requires {UINT2_ALIGNMENT_BYTES}-byte aligned base pointer, "
            f"got data_ptr={data_ptr:#x}"
        )
    if row_stride_elems is not None and (row_stride_elems % UINT2_STATE_ELEMENTS) != 0:
        raise ValueError(
            f"uint2 state IO requires row_stride_elems divisible by {UINT2_STATE_ELEMENTS}, "
            f"got row_stride_elems={row_stride_elems}"
        )


def pack_uint2_bf16_state4(values: Sequence[float]) -> tuple[int, int]:
    """Pack 4 FP32 values as a 64-bit `uint2` `(x, y)` holding 4 RNE-rounded BF16 lanes."""
    if len(values) != UINT2_STATE_ELEMENTS:
        raise ValueError(f"Expected {UINT2_STATE_ELEMENTS} values, got {len(values)}")
    u16 = [
        (struct.unpack("<I", struct.pack("<f", round_bf16(v)))[0] >> 16) & 0xFFFF
        for v in values
    ]
    return (u16[0] | (u16[1] << 16), u16[2] | (u16[3] << 16))


def unpack_uint2_bf16_state4(raw: tuple[int, int]) -> tuple[float, float, float, float]:
    """Unpack a 64-bit `uint2` `(x, y)` of 4 BF16 lanes into 4 FP32 floats."""
    x_word, y_word = int(raw[0]) & 0xFFFF_FFFF, int(raw[1]) & 0xFFFF_FFFF
    lanes = (
        x_word & 0xFFFF,
        (x_word >> 16) & 0xFFFF,
        y_word & 0xFFFF,
        (y_word >> 16) & 0xFFFF,
    )
    vals = tuple(
        struct.unpack("<f", struct.pack("<I", lane << 16))[0] for lane in lanes
    )
    return (vals[0], vals[1], vals[2], vals[3])


def pack_uint2_fp16_state4(values: Sequence[float]) -> tuple[int, int]:
    """Pack 4 FP32 values as a 64-bit `uint2` `(x, y)` holding 4 RNE-rounded FP16 lanes."""
    if len(values) != UINT2_STATE_ELEMENTS:
        raise ValueError(f"Expected {UINT2_STATE_ELEMENTS} values, got {len(values)}")
    u16 = [
        struct.unpack("<H", struct.pack("<e", round_fp16(v)))[0] for v in values
    ]
    return (u16[0] | (u16[1] << 16), u16[2] | (u16[3] << 16))


def unpack_uint2_fp16_state4(raw: tuple[int, int]) -> tuple[float, float, float, float]:
    """Unpack a 64-bit `uint2` `(x, y)` of 4 FP16 lanes into 4 FP32 floats."""
    x_word, y_word = int(raw[0]) & 0xFFFF_FFFF, int(raw[1]) & 0xFFFF_FFFF
    lanes = (
        x_word & 0xFFFF,
        (x_word >> 16) & 0xFFFF,
        y_word & 0xFFFF,
        (y_word >> 16) & 0xFFFF,
    )
    vals = tuple(
        struct.unpack("<e", struct.pack("<H", lane))[0] for lane in lanes
    )
    return (vals[0], vals[1], vals[2], vals[3])


@dataclass(frozen=True)
class ReplaySsmRingConfig:
    """Ring sizing contract `R = B + 1 + T` for GDN ReplaySSM."""

    logical_window: int
    max_query_len: int

    def __post_init__(self) -> None:
        if not 1 <= self.max_query_len <= MAX_REPLAYSSM_QUERY_LEN:
            raise ValueError(
                f"max_query_len must be in [1, {MAX_REPLAYSSM_QUERY_LEN}], "
                f"got {self.max_query_len}"
            )
        if self.logical_window < self.max_query_len:
            raise ValueError(
                f"logical_window ({self.logical_window}) must be >= "
                f"max_query_len ({self.max_query_len})"
            )

    @property
    def ring_size(self) -> int:
        return self.logical_window + 1 + self.max_query_len


@dataclass(frozen=True)
class ReplaySsmTracker:
    """Per-slot ReplaySSM ring state tracker."""

    ring_start: int = 0
    num_committed: int = 0
    flushed: bool = False


def advance_replayssm_trackers(
    ring_start: int,
    num_committed: int,
    *,
    query_len: int,
    num_accepted: int,
    logical_window: int,
    ring_size: int,
) -> ReplaySsmTracker:
    """Advance `(ring_start, num_committed)` after rejection sampling.

    Matches vLLM's `_postprocess_replayssm_kernel` contract:
    - When `num_committed + query_len > logical_window`, the verify kernel flushed
      the `num_committed` history rows into `h0` and stored this step's `q` rows
      relative to the new checkpoint at `(ring_start + num_committed + t) % R`.
      The new `ring_start` is `(ring_start + num_committed) % R` and
      `num_committed` becomes `num_accepted` (discarding trailing rejected drafts).
    - Otherwise `ring_start` stays fixed and `num_committed += num_accepted`.
    """
    if query_len < 1:
        raise ValueError(f"query_len must be >= 1, got {query_len}")
    if not 1 <= num_accepted <= query_len:
        raise ValueError(
            f"num_accepted ({num_accepted}) must be in [1, query_len={query_len}]"
        )
    if logical_window < query_len:
        raise ValueError(
            f"logical_window ({logical_window}) must be >= query_len ({query_len})"
        )
    if ring_size < logical_window + 1 + query_len:
        raise ValueError(
            f"ring_size ({ring_size}) must be >= B + 1 + T = "
            f"{logical_window + 1 + query_len}"
        )
    if not 0 <= ring_start < ring_size:
        raise ValueError(f"ring_start ({ring_start}) out of [0, {ring_size})")
    if not 0 <= num_committed <= logical_window:
        raise ValueError(
            f"num_committed ({num_committed}) out of [0, {logical_window}]"
        )

    flushed = (num_committed + query_len) > logical_window
    if flushed:
        next_start = (ring_start + num_committed) % ring_size
        next_committed = num_accepted
    else:
        next_start = ring_start
        next_committed = num_committed + num_accepted
    return ReplaySsmTracker(
        ring_start=next_start,
        num_committed=next_committed,
        flushed=flushed,
    )


@dataclass
class ReplaySsmSlotState:
    """Pure-Python single-slot ReplaySSM state (`h0` checkpoint + ring + trackers).

    Shapes:
      h0: `[HV][V][K]` float32 (matching vLLM's `[HV, V, K]` layout)
      d_cache: `[HV][R][V]` float32
      k_cache: `[H][R][K]` float32
      g_cache: `[HV][R]` float32
    """

    h0: list[list[list[float]]]
    d_cache: list[list[list[float]]]
    k_cache: list[list[list[float]]]
    g_cache: list[list[float]]
    ring_start: int = 0
    num_committed: int = 0

    @classmethod
    def zeros(
        cls,
        *,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        ring_size: int,
    ) -> "ReplaySsmSlotState":
        return cls(
            h0=[
                [[0.0 for _ in range(head_k_dim)] for _ in range(head_v_dim)]
                for _ in range(num_v_heads)
            ],
            d_cache=[
                [[0.0 for _ in range(head_v_dim)] for _ in range(ring_size)]
                for _ in range(num_v_heads)
            ],
            k_cache=[
                [[0.0 for _ in range(head_k_dim)] for _ in range(ring_size)]
                for _ in range(num_k_heads)
            ],
            g_cache=[[0.0 for _ in range(ring_size)] for _ in range(num_v_heads)],
            ring_start=0,
            num_committed=0,
        )


def _dot(lhs: Sequence[float], rhs: Sequence[float], *, use_hi_lo_fp16: bool) -> float:
    if use_hi_lo_fp16:
        return split_hi_lo_dot_fp16(lhs, rhs)
    acc = 0.0
    for a_val, b_val in zip(lhs, rhs):
        acc += float(a_val) * float(b_val)
    return acc


def gdn_replayssm_materialize_reference(
    slot: ReplaySsmSlotState,
    *,
    prefix_len: int | None = None,
    use_hi_lo_fp16: bool = True,
) -> list[list[list[float]]]:
    """Fold `prefix_len` (default `slot.num_committed`) ring rows into a copy of `h0`.

    Computes `h_n = exp(G[n-1]) * h0 + sum_{j<n} exp(G[n-1] - G[j]) * d_j k_j^T`
    stored in `[HV][V][K]` layout.
    """
    n_hv = len(slot.h0)
    n_h = len(slot.k_cache)
    head_ratio = n_hv // n_h
    r_len = len(slot.g_cache[0])
    v_dim = len(slot.h0[0])
    k_dim = len(slot.h0[0][0])
    n_rows = slot.num_committed if prefix_len is None else int(prefix_len)
    if n_rows < 0 or n_rows > r_len:
        raise ValueError(f"prefix_len ({n_rows}) out of [0, {r_len}]")
    if n_rows == 0:
        return [[[slot.h0[hv][v][k] for k in range(k_dim)] for v in range(v_dim)] for hv in range(n_hv)]

    rows = [(slot.ring_start + j) % r_len for j in range(n_rows)]
    out: list[list[list[float]]] = []
    for hv in range(n_hv):
        h_idx = hv // head_ratio
        g_hist = [slot.g_cache[hv][r] for r in rows]
        g_last = g_hist[-1]
        h0_decay = math.exp(g_last)
        decays = [math.exp(g_last - g_val) for g_val in g_hist]
        # Build [n_rows][V] scaled d and [n_rows][K] keys.
        d_scaled = [
            [slot.d_cache[hv][rows[j]][v] * decays[j] for v in range(v_dim)]
            for j in range(n_rows)
        ]
        k_hist = [slot.k_cache[h_idx][rows[j]] for j in range(n_rows)]
        mat: list[list[float]] = []
        for v in range(v_dim):
            d_col = [d_scaled[j][v] for j in range(n_rows)]
            row_out: list[float] = []
            for k in range(k_dim):
                k_col = [k_hist[j][k] for j in range(n_rows)]
                update = _dot(k_col, d_col, use_hi_lo_fp16=use_hi_lo_fp16)
                row_out.append(slot.h0[hv][v][k] * h0_decay + update)
            mat.append(row_out)
        out.append(mat)
    return out


def gdn_replayssm_verify_reference(
    *,
    q: Sequence[Sequence[Sequence[float]]],
    k: Sequence[Sequence[Sequence[float]]],
    v: Sequence[Sequence[Sequence[float]]],
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
    a_log: Sequence[float],
    dt_bias: Sequence[float],
    slot: ReplaySsmSlotState,
    logical_window: int,
    scale: float | None = None,
    use_hi_lo_fp16: bool = True,
) -> tuple[list[list[list[float]]], bool]:
    """Pure-Python reference for GDN ReplaySSM verify step on one slot.

    Shapes:
      q, k: `[q_len][H][K]`
      v: `[q_len][HV][V]`
      a, b: `[q_len][HV]`
      a_log, dt_bias: `[HV]`

    Updates `slot.d_cache`, `slot.k_cache`, `slot.g_cache` in place (appending at
    `(ring_start + num_committed + t) % R`) and folds committed history into
    `slot.h0` in place when `num_committed + q_len > logical_window`.
    Does NOT advance `(ring_start, num_committed)`; callers call
    `advance_replayssm_trackers` after rejection sampling so verification and
    rollback remain strictly decoupled (matching vLLM's contract).

    Returns `(outputs [q_len][HV][V], flushed: bool)`.
    """
    q_len = len(q)
    if q_len == 0:
        return [], False
    n_h = len(q[0])
    k_dim = len(q[0][0])
    n_hv = len(v[0])
    v_dim = len(v[0][0])
    head_ratio = n_hv // n_h
    r_len = len(slot.g_cache[0])
    if logical_window + q_len > r_len:
        raise ValueError(
            f"Ring size R={r_len} too small for logical_window={logical_window} + q={q_len}"
        )
    q_scale = (k_dim**-0.5) if scale is None else float(scale)

    start = slot.ring_start
    committed = slot.num_committed
    flush = (committed + q_len) > logical_window
    hist_rows = [(start + j) % r_len for j in range(committed)]
    write_rows = [(start + committed + t) % r_len for t in range(q_len)]

    kn_new: list[list[list[float]]] = [
        [_l2_normalize(k[t][h_idx], scale=1.0) for h_idx in range(n_h)]
        for t in range(q_len)
    ]
    qn_new: list[list[list[float]]] = [
        [_l2_normalize(q[t][h_idx], scale=q_scale) for h_idx in range(n_h)]
        for t in range(q_len)
    ]

    # Snapshot pre-flush state if we need to fold h0 in place.
    flushed_h0 = (
        gdn_replayssm_materialize_reference(
            slot, prefix_len=committed, use_hi_lo_fp16=use_hi_lo_fp16
        )
        if flush
        else None
    )

    outputs: list[list[list[float]]] = [
        [[0.0 for _ in range(v_dim)] for _ in range(n_hv)] for _ in range(q_len)
    ]

    for hv in range(n_hv):
        h_idx = hv // head_ratio
        neg_a = -math.exp(float(a_log[hv]))
        bias = float(dt_bias[hv])

        g_step = [neg_a * _softplus(float(a[t][hv]) + bias) for t in range(q_len)]
        beta_step = [_sigmoid(float(b[t][hv])) for t in range(q_len)]

        g_hist = [slot.g_cache[hv][r] for r in hist_rows]
        g_start = g_hist[-1] if committed > 0 else 0.0

        g_local: list[float] = []
        acc_g = 0.0
        for g_val in g_step:
            acc_g += g_val
            g_local.append(acc_g)
        g_total = [g_start + g_val for g_val in g_local]

        k_hist = [slot.k_cache[h_idx][r] for r in hist_rows]
        d_hist = [slot.d_cache[hv][r] for r in hist_rows]
        h0_hv = slot.h0[hv]  # [V][K]

        # 1) Projections against checkpoint h0: k_t @ h0^T and q_t @ h0^T -> [q_len][V]
        kh0 = [
            [_dot(kn_new[t][h_idx], h0_hv[vi], use_hi_lo_fp16=use_hi_lo_fp16) for vi in range(v_dim)]
            for t in range(q_len)
        ]
        qh0 = [
            [_dot(qn_new[t][h_idx], h0_hv[vi], use_hi_lo_fp16=use_hi_lo_fp16) for vi in range(v_dim)]
            for t in range(q_len)
        ]

        # 2) Projections against committed ring history.
        k_hist_out = [[0.0 for _ in range(v_dim)] for _ in range(q_len)]
        q_hist_out = [[0.0 for _ in range(v_dim)] for _ in range(q_len)]
        if committed > 0:
            for t in range(q_len):
                k_coeffs = [
                    _dot(kn_new[t][h_idx], k_hist[j], use_hi_lo_fp16=use_hi_lo_fp16)
                    * math.exp(g_total[t] - g_hist[j])
                    for j in range(committed)
                ]
                q_coeffs = [
                    _dot(qn_new[t][h_idx], k_hist[j], use_hi_lo_fp16=use_hi_lo_fp16)
                    * math.exp(g_total[t] - g_hist[j])
                    for j in range(committed)
                ]
                for vi in range(v_dim):
                    d_col = [d_hist[j][vi] for j in range(committed)]
                    k_hist_out[t][vi] = _dot(k_coeffs, d_col, use_hi_lo_fp16=use_hi_lo_fp16)
                    q_hist_out[t][vi] = _dot(q_coeffs, d_col, use_hi_lo_fp16=use_hi_lo_fp16)

        # 3) Forward substitution for solved updates d_0..d_{q-1}.
        d_new: list[list[float]] = [[0.0 for _ in range(v_dim)] for _ in range(q_len)]
        for t in range(q_len):
            decay_h0 = math.exp(g_total[t])
            rhs_t = [
                beta_step[t] * (float(v[t][hv][vi]) - decay_h0 * kh0[t][vi] - k_hist_out[t][vi])
                for vi in range(v_dim)
            ]
            for s in range(t):
                a_ts = (
                    beta_step[t]
                    * _dot(kn_new[t][h_idx], kn_new[s][h_idx], use_hi_lo_fp16=use_hi_lo_fp16)
                    * math.exp(g_total[t] - g_total[s])
                )
                for vi in range(v_dim):
                    rhs_t[vi] -= a_ts * d_new[s][vi]
            d_new[t] = rhs_t

        # 4) Outputs o_t = exp(G_t) * (q_t @ h0) + q_hist_out + sum_{s<=t} exp(G_t - G_s) (q_t . k_s) d_s
        for t in range(q_len):
            decay_h0 = math.exp(g_total[t])
            out_t = [decay_h0 * qh0[t][vi] + q_hist_out[t][vi] for vi in range(v_dim)]
            for s in range(t + 1):
                coeff = (
                    _dot(qn_new[t][h_idx], kn_new[s][h_idx], use_hi_lo_fp16=use_hi_lo_fp16)
                    * math.exp(g_total[t] - g_total[s])
                )
                for vi in range(v_dim):
                    out_t[vi] += coeff * d_new[s][vi]
            outputs[t][hv] = out_t

        # 5) Append new rows to ring; on flush, store local cumulative decay G_local.
        g_to_store = g_local if flush else g_total
        for t in range(q_len):
            w_row = write_rows[t]
            slot.d_cache[hv][w_row] = list(d_new[t])
            slot.g_cache[hv][w_row] = g_to_store[t]
            if hv % head_ratio == 0:
                slot.k_cache[h_idx][w_row] = list(kn_new[t][h_idx])

    if flushed_h0 is not None:
        slot.h0 = flushed_h0

    return outputs, flush


def gdn_sequential_reference(
    *,
    q: Sequence[Sequence[Sequence[float]]],
    k: Sequence[Sequence[Sequence[float]]],
    v: Sequence[Sequence[Sequence[float]]],
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
    a_log: Sequence[float],
    dt_bias: Sequence[float],
    h0: Sequence[Sequence[Sequence[float]]],
    scale: float | None = None,
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    """Ground-truth sequential GDN recurrence in FP64/FP32 (`h` layout `[HV][V][K]`)."""
    seq_len = len(q)
    n_h = len(q[0])
    k_dim = len(q[0][0])
    n_hv = len(v[0])
    v_dim = len(v[0][0])
    head_ratio = n_hv // n_h
    q_scale = (k_dim**-0.5) if scale is None else float(scale)

    state = [
        [[float(h0[hv][vi][ki]) for ki in range(k_dim)] for vi in range(v_dim)]
        for hv in range(n_hv)
    ]
    outputs: list[list[list[float]]] = [
        [[0.0 for _ in range(v_dim)] for _ in range(n_hv)] for _ in range(seq_len)
    ]

    for t in range(seq_len):
        kn = [_l2_normalize(k[t][h_idx], scale=1.0) for h_idx in range(n_h)]
        qn = [_l2_normalize(q[t][h_idx], scale=q_scale) for h_idx in range(n_h)]
        for hv in range(n_hv):
            h_idx = hv // head_ratio
            g_val = -math.exp(float(a_log[hv])) * _softplus(
                float(a[t][hv]) + float(dt_bias[hv])
            )
            beta = _sigmoid(float(b[t][hv]))
            decay = math.exp(g_val)
            h_mat = state[hv]
            for vi in range(v_dim):
                for ki in range(k_dim):
                    h_mat[vi][ki] *= decay
            kv_mem = [
                sum(h_mat[vi][ki] * kn[h_idx][ki] for ki in range(k_dim))
                for vi in range(v_dim)
            ]
            delta = [beta * (float(v[t][hv][vi]) - kv_mem[vi]) for vi in range(v_dim)]
            for vi in range(v_dim):
                d_vi = delta[vi]
                for ki in range(k_dim):
                    h_mat[vi][ki] += d_vi * kn[h_idx][ki]
            outputs[t][hv] = [
                sum(h_mat[vi][ki] * qn[h_idx][ki] for ki in range(k_dim))
                for vi in range(v_dim)
            ]
    return outputs, state


# ---------------------------------------------------------------------------
# Lazy-imported SM120 Triton kernels (CUDA-Graph safe, zero specialization drift)
# ---------------------------------------------------------------------------

_REPLAYSSM_KERNELS: dict[str, Any] | None = None


def _load_gdn_replayssm_kernels() -> dict[str, Any]:
    global _REPLAYSSM_KERNELS
    if _REPLAYSSM_KERNELS is not None:
        return _REPLAYSSM_KERNELS

    import triton
    import triton.language as tl

    _LO_SCALE = tl.constexpr(2048.0)
    _LO_UNSCALE = tl.constexpr(1.0 / 2048.0)

    @triton.jit
    def _split_hi_lo(x, DOT_DTYPE: tl.constexpr):
        hi = x.to(DOT_DTYPE)
        lo = ((x - hi.to(tl.float32)) * _LO_SCALE).to(DOT_DTYPE)
        return hi, lo

    @triton.jit(
        do_not_specialize=[
            "stride_slot_indices",
            "stride_ring_start",
            "stride_num_committed",
            "stride_qkv_row",
            "stride_b_row",
            "stride_a_row",
            "stride_state_slot",
            "stride_d_slot",
            "stride_k_slot",
            "stride_g_slot",
            "num_reqs",
        ]
    )
    def _gdn_replayssm_verify_kernel(
        mixed_qkv,
        b,
        a,
        A_log,
        dt_bias,
        state,
        d_cache,
        k_cache,
        g_cache,
        ring_start,
        num_committed,
        slot_indices,
        cu_seqlens,
        out,
        stride_slot_indices,
        stride_ring_start,
        stride_num_committed,
        stride_qkv_row,
        stride_b_row,
        stride_a_row,
        stride_state_slot,
        stride_d_slot,
        stride_k_slot,
        stride_g_slot,
        num_reqs,
        scale,
        T: tl.constexpr,
        LOGICAL_WINDOW: tl.constexpr,
        R: tl.constexpr,
        BT: tl.constexpr,
        BH: tl.constexpr,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BV: tl.constexpr,
        DOT_DTYPE: tl.constexpr,
        STATE_FP32: tl.constexpr,
        STATE_BF16: tl.constexpr,
        RING_FP32: tl.constexpr,
        PAD_SLOT_ID: tl.constexpr,
    ):
        NV: tl.constexpr = V // BV
        i_nh, i_v = tl.program_id(0) // NV, tl.program_id(0) % NV
        i_n, i_hv = i_nh // HV, i_nh % HV
        if i_n >= num_reqs:
            return
        i_h = i_hv // (HV // H)

        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        slot = tl.load(slot_indices + i_n * stride_slot_indices).to(tl.int64)
        n_tok = eos - bos
        if n_tok <= 0:
            return
        o_k = tl.arange(0, K)
        o_v = i_v * BV + tl.arange(0, BV)
        o_t = tl.arange(0, BT)
        o_hist = tl.arange(0, BH)
        mask_t = o_t < n_tok
        p_out = out + ((bos + o_t[:, None]) * HV + i_hv) * V + o_v[None, :]

        if slot == PAD_SLOT_ID:
            tl.store(
                p_out,
                tl.zeros([BT, BV], dtype=out.dtype.element_ty),
                mask=mask_t[:, None],
            )
            return

        start = tl.load(ring_start + slot * stride_ring_start)
        committed = tl.load(num_committed + slot * stride_num_committed)
        p_h0 = (
            state
            + slot * stride_state_slot
            + i_hv * V * K
            + o_k[:, None]
            + o_v[None, :] * K
        )
        if STATE_FP32 and BV > 32:
            b_h = tl.load(p_h0)

        rows = bos + o_t
        p_qkv = mixed_qkv + rows[:, None] * stride_qkv_row
        b_q = tl.load(p_qkv + i_h * K + o_k[None, :], mask=mask_t[:, None], other=0)
        b_k = tl.load(
            p_qkv + (H + i_h) * K + o_k[None, :], mask=mask_t[:, None], other=0
        )
        b_v = tl.load(
            p_qkv + 2 * H * K + i_hv * V + o_v[None, :],
            mask=mask_t[:, None],
            other=0,
        ).to(tl.float32)
        x = tl.load(a + rows * stride_a_row + i_hv, mask=mask_t, other=0.0).to(
            tl.float32
        )
        x += tl.load(dt_bias + i_hv).to(tl.float32)
        softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        neg_A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
        b_g = tl.where(mask_t, neg_A * softplus, 0.0)
        b_beta = tl.load(b + rows * stride_b_row + i_hv, mask=mask_t, other=0.0)
        b_beta = tl.where(mask_t, tl.sigmoid(b_beta.to(tl.float32)), 0.0)

        flush = (committed + n_tok) > LOGICAL_WINDOW
        is_hist = o_hist < committed
        hist_rows = ((start + o_hist) % R).to(tl.int64)

        d_base = d_cache + slot * stride_d_slot + i_hv * R * V
        k_base = k_cache + slot * stride_k_slot + i_h * R * K
        g_base = g_cache + slot * stride_g_slot + i_hv * R

        b_kh = tl.load(
            k_base + hist_rows[:, None] * K + o_k[None, :],
            mask=is_hist[:, None],
            other=0.0,
        )
        b_dh = tl.load(
            d_base + hist_rows[:, None] * V + o_v[None, :],
            mask=is_hist[:, None],
            other=0.0,
        )
        b_Gh = tl.load(g_base + hist_rows, mask=is_hist, other=0.0)
        g_start = tl.sum(tl.where(o_hist == committed - 1, b_Gh, 0.0), 0)

        b_kf = b_k.to(tl.float32)
        b_qf = b_q.to(tl.float32)
        b_kf = b_kf * tl.rsqrt(tl.sum(b_kf * b_kf, 1) + 1e-6)[:, None]
        b_qf = b_qf * (tl.rsqrt(tl.sum(b_qf * b_qf, 1) + 1e-6) * scale)[:, None]
        b_kn, b_kn_lo = _split_hi_lo(b_kf, DOT_DTYPE)
        b_qn = b_qf.to(DOT_DTYPE)

        b_G_local = tl.cumsum(b_g, 0)
        b_G = g_start + b_G_local

        if not (STATE_FP32 and BV > 32):
            b_h = tl.load(p_h0)
        if STATE_FP32:
            b_h_hi, b_h_lo = _split_hi_lo(b_h, DOT_DTYPE)
            b_kh0 = tl.dot(b_kn_lo, b_h_hi, tl.dot(b_kn, b_h_lo))
            b_kh0 = tl.dot(b_kn, b_h_hi, b_kh0 * _LO_UNSCALE)
            b_qh0 = tl.dot(b_qn, b_h_hi, tl.dot(b_qn, b_h_lo) * _LO_UNSCALE)
        elif STATE_BF16:
            b_kh0 = tl.dot(b_kf.to(tl.bfloat16), b_h)
            b_qh0 = tl.dot(b_qf.to(tl.bfloat16), b_h)
        else:
            b_kh0 = tl.dot(b_kf.to(b_h.dtype), b_h)
            b_qh0 = tl.dot(b_qf.to(b_h.dtype), b_h)

        hist_decay = tl.exp(
            tl.where(is_hist[None, :], b_G[:, None] - b_Gh[None, :], 0.0)
        )
        if RING_FP32:
            b_kh_hi, b_kh_lo = _split_hi_lo(b_kh, DOT_DTYPE)
            b_dh_hi, b_dh_lo = _split_hi_lo(b_dh, DOT_DTYPE)
            b_kk_hist = tl.dot(
                b_kn_lo, tl.trans(b_kh_hi), tl.dot(b_kn, tl.trans(b_kh_lo))
            )
            b_kk_hist = tl.dot(b_kn, tl.trans(b_kh_hi), b_kk_hist * _LO_UNSCALE)
        else:
            b_kh_hi, b_dh_hi = b_kh, b_dh
            b_kk_hist = tl.dot(b_kn, tl.trans(b_kh))

        if STATE_FP32 and flush:
            b_Dc = (
                b_dh.to(tl.float32)
                * tl.where(
                    is_hist,
                    tl.exp(tl.where(is_hist, g_start - b_Gh, 0.0)),
                    0.0,
                )[:, None]
            )
            b_Dc_hi, b_Dc_lo = _split_hi_lo(b_Dc, DOT_DTYPE)
            b_kht = tl.trans(b_kh_hi)
            b_hc = tl.load(p_h0).to(tl.float32) * (tl.exp(g_start) * _LO_SCALE)
            b_hc = tl.dot(b_kht, b_Dc_lo, b_hc)
            if RING_FP32:
                b_hc = tl.dot(tl.trans(b_kh_lo), b_Dc_hi, b_hc)
            b_hc = tl.dot(b_kht, b_Dc_hi, b_hc * _LO_UNSCALE)
            tl.store(p_h0, b_hc.to(p_h0.dtype.element_ty))

        b_k_hist_coeff = tl.where(is_hist[None, :], b_kk_hist * hist_decay, 0.0)
        b_q_hist_coeff = tl.where(
            is_hist[None, :], tl.dot(b_qn, tl.trans(b_kh_hi)) * hist_decay, 0.0
        )
        if RING_FP32:
            b_c_hi, b_c_lo = _split_hi_lo(b_k_hist_coeff, DOT_DTYPE)
            b_k_hist = tl.dot(b_c_lo, b_dh_hi, tl.dot(b_c_hi, b_dh_lo))
            b_k_hist = tl.dot(b_c_hi, b_dh_hi, b_k_hist * _LO_UNSCALE)
        else:
            b_k_hist = tl.dot(b_k_hist_coeff.to(DOT_DTYPE), b_dh)
        b_q_hist = tl.dot(b_q_hist_coeff.to(DOT_DTYPE), b_dh_hi)

        b_rhs = b_beta[:, None] * (b_v - tl.exp(b_G)[:, None] * b_kh0 - b_k_hist)
        new_decay = tl.exp(
            tl.where(o_t[:, None] >= o_t[None, :], b_G[:, None] - b_G[None, :], 0.0)
        )
        if RING_FP32:
            b_kk = tl.dot(b_kn_lo, tl.trans(b_kn), tl.dot(b_kn, tl.trans(b_kn_lo)))
            b_kk = tl.dot(b_kn, tl.trans(b_kn), b_kk * _LO_UNSCALE)
        else:
            b_kk = tl.dot(b_kn, tl.trans(b_kn))
        b_A = tl.where(
            o_t[:, None] > o_t[None, :],
            b_beta[:, None] * b_kk * new_decay,
            0.0,
        )
        b_D = tl.zeros([BT, BV], dtype=tl.float32)
        for row in range(T):
            row_mask = o_t == row
            rhs_row = tl.sum(tl.where(row_mask[:, None], b_rhs, 0.0), axis=0)
            a_row = tl.sum(tl.where(row_mask[:, None], b_A, 0.0), axis=0)
            d_row = rhs_row - tl.sum(a_row[:, None] * b_D, axis=0)
            b_D += tl.where(row_mask[:, None], d_row[None, :], 0.0)

        b_q_new_coeff = tl.where(
            o_t[:, None] >= o_t[None, :],
            tl.dot(b_qn, tl.trans(b_kn)) * new_decay,
            0.0,
        )
        b_q_new = tl.zeros([BT, BV], dtype=tl.float32)
        for row in range(T):
            row_mask = o_t == row
            coeff_row = tl.sum(tl.where(row_mask[:, None], b_q_new_coeff, 0.0), axis=0)
            q_new_row = tl.sum(coeff_row[:, None] * b_D, axis=0)
            b_q_new += tl.where(row_mask[:, None], q_new_row[None, :], 0.0)
        b_o = tl.exp(b_G)[:, None] * b_qh0 + b_q_hist + b_q_new
        tl.store(p_out, b_o.to(out.dtype.element_ty), mask=mask_t[:, None])

        w_rows = ((start + committed + o_t) % R).to(tl.int64)
        tl.store(
            d_base + w_rows[:, None] * V + o_v[None, :],
            b_D.to(d_cache.dtype.element_ty),
            mask=mask_t[:, None],
        )
        if i_v == 0:
            tl.store(g_base + w_rows, tl.where(flush, b_G_local, b_G), mask=mask_t)
            if i_hv % (HV // H) == 0:
                tl.store(
                    k_base + w_rows[:, None] * K + o_k[None, :],
                    b_kf.to(k_cache.dtype.element_ty),
                    mask=mask_t[:, None],
                )

        if not STATE_FP32 and flush:
            b_Dc = (
                b_dh.to(tl.float32)
                * tl.where(
                    is_hist,
                    tl.exp(tl.where(is_hist, g_start - b_Gh, 0.0)),
                    0.0,
                )[:, None]
            )
            b_Dc_hi = b_Dc.to(DOT_DTYPE)
            b_Dc_lo = (b_Dc - b_Dc_hi.to(tl.float32)).to(DOT_DTYPE)
            b_kht = tl.trans(b_kh_hi)
            b_hc = (
                b_h.to(tl.float32) * tl.exp(g_start)
                + tl.dot(b_kht, b_Dc_hi)
                + tl.dot(b_kht, b_Dc_lo)
            )
            if RING_FP32:
                b_hc += tl.dot(tl.trans(b_kh_lo), b_Dc_hi) * _LO_UNSCALE
            tl.store(p_h0, b_hc.to(p_h0.dtype.element_ty))

    @triton.jit(
        do_not_specialize=[
            "num_reqs",
            "stride_src_slot",
            "stride_dst_slot",
            "stride_src_indices",
            "stride_dst_indices",
        ]
    )
    def _gdn_decode_state_uint2_copy_kernel(
        src_state_u64,
        dst_state_u64,
        src_slot_indices,
        dst_slot_indices,
        num_reqs,
        stride_src_slot,
        stride_dst_slot,
        stride_src_indices,
        stride_dst_indices,
        U64_PER_SLOT: tl.constexpr,
        BLOCK_U64: tl.constexpr,
        PAD_SLOT_ID: tl.constexpr,
    ):
        """Vectorized 64-bit (`uint2` = 4xBF16/FP16) GDN state copy/move kernel."""
        req = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1)
        if req >= num_reqs:
            return
        src_slot = tl.load(src_slot_indices + req * stride_src_indices).to(tl.int64)
        dst_slot = tl.load(dst_slot_indices + req * stride_dst_indices).to(tl.int64)
        if (src_slot == PAD_SLOT_ID) | (dst_slot == PAD_SLOT_ID):
            return
        offs = tile * BLOCK_U64 + tl.arange(0, BLOCK_U64)
        mask = offs < U64_PER_SLOT
        val = tl.load(
            src_state_u64 + src_slot * stride_src_slot + offs,
            mask=mask,
            other=0,
        )
        tl.store(
            dst_state_u64 + dst_slot * stride_dst_slot + offs,
            val,
            mask=mask,
        )

    _REPLAYSSM_KERNELS = {
        "split_hi_lo": _split_hi_lo,
        "verify": _gdn_replayssm_verify_kernel,
        "uint2_state_copy": _gdn_decode_state_uint2_copy_kernel,
    }
    return _REPLAYSSM_KERNELS


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def gdn_replayssm_verify(
    mixed_qkv: Any,
    a: Any,
    b: Any,
    a_log: Any,
    dt_bias: Any,
    state: Any,
    d_cache: Any,
    k_cache: Any,
    g_cache: Any,
    ring_start: Any,
    num_committed: Any,
    slot_indices: Any,
    cu_seqlens: Any,
    out: Any,
    *,
    max_query_len: int,
    logical_window: int,
    scale: float,
    pad_slot_id: int = NULL_SLOT_ID,
) -> None:
    """Launch SM120 Triton GDN ReplaySSM verify kernel on CUDA tensors."""
    import torch
    import triton
    import triton.language as tl

    if cu_seqlens.ndim != 1 or int(cu_seqlens.stride(0)) != 1:
        raise ValueError("cu_seqlens must be a contiguous 1D tensor")
    if slot_indices.ndim != 1 or ring_start.ndim != 1 or num_committed.ndim != 1:
        raise ValueError("slot_indices, ring_start, and num_committed must be 1D tensors")
    if a_log.ndim != 1 or dt_bias.ndim != 1 or int(a_log.stride(0)) != 1 or int(dt_bias.stride(0)) != 1:
        raise ValueError("a_log and dt_bias must be contiguous 1D tensors")
    if mixed_qkv.ndim != 2 or a.ndim != 2 or b.ndim != 2 or out.ndim != 3:
        raise ValueError("mixed_qkv/a/b must be 2D and out must be 3D [total_tokens, HV, V]")
    if state.ndim != 4 or d_cache.ndim != 4 or k_cache.ndim != 4 or g_cache.ndim != 3:
        raise ValueError("state/d_cache/k_cache must be 4D and g_cache must be 3D")

    num_requests = int(cu_seqlens.numel()) - 1
    hv_dim, v_dim = int(out.shape[-2]), int(out.shape[-1])
    k_dim = int(state.shape[-1])
    h_dim = int(k_cache.shape[1])
    r_len = int(d_cache.shape[2])
    cfg = ReplaySsmRingConfig(logical_window=logical_window, max_query_len=max_query_len)
    if r_len < cfg.ring_size:
        raise ValueError(
            f"d_cache ring length {r_len} < required R = B + 1 + T = {cfg.ring_size}"
        )
    if h_dim <= 0 or hv_dim <= 0 or (hv_dim % h_dim) != 0:
        raise ValueError(f"HV ({hv_dim}) must be a positive multiple of H ({h_dim})")
    if not _is_power_of_two(k_dim) or k_dim < 16:
        raise ValueError(f"gdn_replayssm_verify requires power-of-2 K >= 16, got K={k_dim}")
    if v_dim < 16 or (v_dim % 16) != 0:
        raise ValueError(f"gdn_replayssm_verify requires V >= 16 and divisible by 16, got V={v_dim}")
    if tuple(state.shape[1:]) != (hv_dim, v_dim, k_dim) or tuple(state.stride()[1:]) != (
        v_dim * k_dim,
        k_dim,
        1,
    ):
        raise ValueError(
            f"state must have shape [slots, {hv_dim}, {v_dim}, {k_dim}] with contiguous inner dims"
        )
    if tuple(d_cache.shape[1:]) != (hv_dim, r_len, v_dim) or tuple(d_cache.stride()[1:]) != (
        r_len * v_dim,
        v_dim,
        1,
    ):
        raise ValueError(
            f"d_cache must have shape [slots, {hv_dim}, {r_len}, {v_dim}] with contiguous inner dims"
        )
    if tuple(k_cache.shape[1:]) != (h_dim, r_len, k_dim) or tuple(k_cache.stride()[1:]) != (
        r_len * k_dim,
        k_dim,
        1,
    ):
        raise ValueError(
            f"k_cache must have shape [slots, {h_dim}, {r_len}, {k_dim}] with contiguous inner dims"
        )
    if tuple(g_cache.shape[1:]) != (hv_dim, r_len) or tuple(g_cache.stride()[1:]) != (r_len, 1):
        raise ValueError(
            f"g_cache must have shape [slots, {hv_dim}, {r_len}] with contiguous inner dims"
        )
    expected_qkv_width = 2 * h_dim * k_dim + hv_dim * v_dim
    if int(mixed_qkv.shape[1]) != expected_qkv_width or int(mixed_qkv.stride(1)) != 1:
        raise ValueError(
            f"mixed_qkv must have contiguous width {expected_qkv_width}, got shape {tuple(mixed_qkv.shape)}"
        )
    if (
        int(a.shape[1]) != hv_dim
        or int(b.shape[1]) != hv_dim
        or int(a.stride(1)) != 1
        or int(b.stride(1)) != 1
        or int(a_log.shape[0]) != hv_dim
        or int(dt_bias.shape[0]) != hv_dim
    ):
        raise ValueError(f"a, b, a_log, dt_bias must match HV={hv_dim} with contiguous last dim")
    if not out.is_contiguous():
        raise ValueError("out must be contiguous [total_tokens, HV, V]")
    if int(slot_indices.shape[0]) < max(num_requests, 0):
        raise ValueError(
            f"slot_indices length ({int(slot_indices.shape[0])}) < num_requests ({num_requests})"
        )

    dtype_map = {
        torch.float32: tl.float32,
        torch.float16: tl.float16,
        torch.bfloat16: tl.bfloat16,
    }
    if state.dtype not in dtype_map or d_cache.dtype not in dtype_map:
        raise ValueError(f"Unsupported state/ring dtype: state={state.dtype}, d_cache={d_cache.dtype}")
    if k_cache.dtype != d_cache.dtype:
        raise ValueError(f"k_cache.dtype ({k_cache.dtype}) must match d_cache.dtype ({d_cache.dtype})")
    if g_cache.dtype != torch.float32:
        raise ValueError(f"g_cache.dtype must be float32, got {g_cache.dtype}")
    if num_requests <= 0:
        return

    state_fp32 = state.dtype == torch.float32
    ring_fp32 = d_cache.dtype == torch.float32
    if (v_dim % 64) == 0 and num_requests * hv_dim > 64:
        block_v = 64
    elif (v_dim % 32) == 0:
        block_v = 32
    else:
        block_v = 16
    kernels = _load_gdn_replayssm_kernels()
    kernels["verify"][(num_requests * hv_dim * (v_dim // block_v),)](
        mixed_qkv,
        b,
        a,
        a_log,
        dt_bias,
        state,
        d_cache,
        k_cache,
        g_cache,
        ring_start,
        num_committed,
        slot_indices,
        cu_seqlens,
        out,
        slot_indices.stride(0),
        ring_start.stride(0),
        num_committed.stride(0),
        mixed_qkv.stride(0),
        b.stride(0),
        a.stride(0),
        state.stride(0),
        d_cache.stride(0),
        k_cache.stride(0),
        g_cache.stride(0),
        num_requests,
        float(scale),
        T=max_query_len,
        LOGICAL_WINDOW=logical_window,
        R=r_len,
        BT=max(triton.next_power_of_2(max_query_len), 16),
        BH=max(triton.next_power_of_2(logical_window), 16),
        H=h_dim,
        HV=hv_dim,
        K=k_dim,
        V=v_dim,
        BV=block_v,
        DOT_DTYPE=tl.float16 if ring_fp32 else dtype_map[d_cache.dtype],
        STATE_FP32=state_fp32,
        STATE_BF16=state.dtype == torch.bfloat16,
        RING_FP32=ring_fp32,
        PAD_SLOT_ID=pad_slot_id,
        num_warps=4,
        num_stages=1,
    )


def gdn_decode_state_uint2_copy(
    src_state: Any,
    dst_state: Any,
    src_slot_indices: Any,
    dst_slot_indices: Any,
    *,
    pad_slot_id: int = NULL_SLOT_ID,
) -> None:
    """Copy BF16/FP16 GDN state slots using aligned 64-bit (`uint2` = 4x16-bit) loads/stores."""
    import torch

    if src_state.ndim < 2 or dst_state.ndim != src_state.ndim:
        raise ValueError(
            f"src_state and dst_state must have matching ndim >= 2, got {src_state.ndim} and {dst_state.ndim}"
        )
    if tuple(src_state.shape[1:]) != tuple(dst_state.shape[1:]):
        raise ValueError(
            f"Per-slot state shape mismatch: {tuple(src_state.shape[1:])} != {tuple(dst_state.shape[1:])}"
        )
    if src_slot_indices.ndim != 1 or dst_slot_indices.ndim != 1:
        raise ValueError("src_slot_indices and dst_slot_indices must be 1D tensors")
    if tuple(src_slot_indices.shape) != tuple(dst_slot_indices.shape):
        raise ValueError(
            f"Slot index shape mismatch: {tuple(src_slot_indices.shape)} != {tuple(dst_slot_indices.shape)}"
        )
    if src_state.dtype not in (torch.bfloat16, torch.float16) or dst_state.dtype != src_state.dtype:
        raise ValueError("gdn_decode_state_uint2_copy requires matching BF16/FP16 tensors")
    check_uint2_state4_alignment(
        int(src_state.data_ptr()),
        int(src_state.shape[-1]),
        element_size=int(src_state.element_size()),
        row_stride_elems=int(src_state.stride(0)),
    )
    check_uint2_state4_alignment(
        int(dst_state.data_ptr()),
        int(dst_state.shape[-1]),
        element_size=int(dst_state.element_size()),
        row_stride_elems=int(dst_state.stride(0)),
    )
    num_reqs = int(src_slot_indices.numel())
    if num_reqs <= 0:
        return
    if int(src_state.shape[0]) == 0 or int(dst_state.shape[0]) == 0:
        raise ValueError("src_state and dst_state must have at least 1 slot when num_reqs > 0")
    if not src_state[0].is_contiguous() or not dst_state[0].is_contiguous():
        raise ValueError("Each slot in src_state and dst_state must be contiguous for uint2 copy")
    slot_elems = int(src_state[0].numel())
    if (slot_elems % UINT2_STATE_ELEMENTS) != 0:
        raise ValueError(f"Per-slot element count ({slot_elems}) must be divisible by {UINT2_STATE_ELEMENTS}")

    u64_per_slot = slot_elems // UINT2_STATE_ELEMENTS
    src_u64 = torch.as_strided(
        src_state.view(torch.int64),
        (int(src_state.shape[0]), u64_per_slot),
        (int(src_state.stride(0)) // UINT2_STATE_ELEMENTS, 1),
    )
    dst_u64 = torch.as_strided(
        dst_state.view(torch.int64),
        (int(dst_state.shape[0]), u64_per_slot),
        (int(dst_state.stride(0)) // UINT2_STATE_ELEMENTS, 1),
    )
    block_u64 = 256
    grid = (num_reqs, (u64_per_slot + block_u64 - 1) // block_u64)
    kernels = _load_gdn_replayssm_kernels()
    kernels["uint2_state_copy"][grid](
        src_u64,
        dst_u64,
        src_slot_indices,
        dst_slot_indices,
        num_reqs,
        src_u64.stride(0),
        dst_u64.stride(0),
        src_slot_indices.stride(0),
        dst_slot_indices.stride(0),
        U64_PER_SLOT=u64_per_slot,
        BLOCK_U64=block_u64,
        PAD_SLOT_ID=pad_slot_id,
        num_warps=4,
    )


__all__ = [
    "LO_SCALE",
    "LO_UNSCALE",
    "MAX_REPLAYSSM_QUERY_LEN",
    "NULL_SLOT_ID",
    "ReplaySsmRingConfig",
    "ReplaySsmSlotState",
    "ReplaySsmTracker",
    "UINT2_ALIGNMENT_BYTES",
    "UINT2_STATE4_CUDA_SOURCE",
    "UINT2_STATE_ELEMENTS",
    "advance_replayssm_trackers",
    "check_uint2_state4_alignment",
    "gdn_decode_state_uint2_copy",
    "gdn_replayssm_materialize_reference",
    "gdn_replayssm_verify",
    "gdn_replayssm_verify_reference",
    "gdn_sequential_reference",
    "pack_uint2_bf16_state4",
    "pack_uint2_fp16_state4",
    "round_bf16",
    "round_fp16",
    "split_hi_lo_dot_fp16",
    "split_hi_lo_fp16",
    "unpack_uint2_bf16_state4",
    "unpack_uint2_fp16_state4",
]
