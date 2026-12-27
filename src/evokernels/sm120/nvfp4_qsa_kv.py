# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Canonical NVFP4 E2M1 Block-16 QSA KV Cache Codec & Draft `lm_head` Quantization for SM120.

Mirrors vLLM 0.36's SM11x-12x NVFP4 QSA KV cache (`qsa_nvfp4.py`, `qsa_nvfp4_triton.py`,
PR #72087) and NVFP4 online draft `lm_head` quantization (`online/nvfp4.py`, PR #69574 / #73784):
1. Exact IEEE-style FP8 E4M3FN group-16 scale codec (no Inf, max 448.0, min subnormal 2^-9,
   round-to-nearest-even) and FP4 E2M1 nibble codec (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}` with
   exact RNE midpoint ties).
2. QSA KV cache row layout (`_store_qat_row` / `_load_qat_rows`):
   `[head_dim // 2 bytes packed E2M1 (low nibble = even dim, high nibble = odd dim)]`
   followed by `[head_dim // 16 bytes FP8 E4M3FN group-16 scales]`, total `9 * head_dim // 16`
   bytes per head row (plus optional FP32 tensor scale).
3. NVFP4 draft `lm_head` block-16 quantization with FP32 global tensor scale
   `global_scale = max(amax / (6.0 * 448.0), 1e-12)`, preserving the target BF16 `lm_head`
   for verification while accelerating MTP drafting on SM120.
4. Lazy-imported SM120 Triton kernels with explicit `do_not_specialize` on dynamic shapes
   and strides, plus native Blackwell PTX `cvt.rn.f16x2.e2m1x2` fast path.

All reference codecs and projections use only the Python standard library so CPU-only CI
verifies bit-exact packing/unpacking and quantization error bounds without CUDA/PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

NVFP4_GROUP_SIZE: int = 16
FP4_E2M1_MAX: float = 6.0
FP8_E4M3_MAX: float = 448.0
FP8_E4M3_MIN_SUBNORMAL: float = 2.0**-9  # 1 / 512
FP8_E4M3_NAN_BYTE: int = 0x7F
E2M1_MAGNITUDES: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _build_fp8_e4m3fn_table() -> tuple[float, ...]:
    table: list[float] = [0.0] * 256
    for byte in range(256):
        sign = -1.0 if (byte & 0x80) else 1.0
        exp = (byte >> 3) & 0x0F
        mant = byte & 0x07
        if exp == 15 and mant == 7:
            table[byte] = float("nan")
        elif exp == 0:
            # Subnormal: (-1)^s * 2^-6 * (mant / 8) = (-1)^s * mant * 2^-9
            table[byte] = math.copysign(mant * FP8_E4M3_MIN_SUBNORMAL, sign)
        else:
            val = (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
            table[byte] = math.copysign(val, sign)
    return tuple(table)


_FP8_E4M3FN_DECODE: tuple[float, ...] = _build_fp8_e4m3fn_table()
# Strictly ascending positive finite E4M3FN codes (0x00..0x7E) for exact RNE search.
_FP8_POS_FINITE_CODES: tuple[int, ...] = tuple(range(0x00, 0x7F))
_FP8_POS_FINITE_VALS: tuple[float, ...] = tuple(
    _FP8_E4M3FN_DECODE[c] for c in _FP8_POS_FINITE_CODES
)


def fp8_e4m3fn_to_float(byte: int) -> float:
    """Decode an unsigned byte (`0..255`) from FP8 E4M3FN to Python float."""
    if not 0 <= byte <= 255:
        raise ValueError(f"FP8 byte out of range [0, 255]: {byte}")
    return _FP8_E4M3FN_DECODE[byte]


def float_to_fp8_e4m3fn(value: float) -> int:
    """Encode a float to FP8 E4M3FN unsigned byte using exact round-to-nearest-even."""
    f = float(value)
    if math.isnan(f):
        return FP8_E4M3_NAN_BYTE
    sign_bit = 0x80 if math.copysign(1.0, f) < 0.0 else 0x00
    mag = abs(f)
    if mag >= FP8_E4M3_MAX:
        return sign_bit | 0x7E
    if mag == 0.0:
        return sign_bit

    # Binary search on the 127 sorted non-negative finite E4M3FN representable values.
    lo, hi = 0, len(_FP8_POS_FINITE_VALS) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if _FP8_POS_FINITE_VALS[mid] <= mag:
            lo = mid
        else:
            hi = mid

    lower_val = _FP8_POS_FINITE_VALS[lo]
    upper_val = _FP8_POS_FINITE_VALS[hi]
    diff_lo = mag - lower_val
    diff_hi = upper_val - mag
    if diff_lo < diff_hi:
        code = lo
    elif diff_hi < diff_lo:
        code = hi
    else:
        # Exact tie: round to even LSB of the E4M3 code.
        code = lo if (lo & 1) == 0 else hi
    return sign_bit | code


def decode_e2m1_nibble(nibble: int) -> float:
    """Decode a 4-bit FP4 E2M1 nibble (`0..15`) to float."""
    if not 0 <= nibble <= 15:
        raise ValueError(f"E2M1 nibble out of range [0, 15]: {nibble}")
    mag = E2M1_MAGNITUDES[nibble & 0x07]
    return -mag if (nibble & 0x08) else mag


def encode_e2m1_nibble(value: float, *, scale: float = 1.0) -> int:
    """Encode `value` quantized against positive `scale` to an E2M1 nibble (exact RNE).

    Uses scaled midpoint comparisons matching vLLM's `_store_qat_row` so division
    rounding never pushes an exact midpoint tie to the wrong side.
    """
    f = float(value)
    s = float(scale)
    if s <= 0.0 or not math.isfinite(s):
        raise ValueError(f"scale must be finite and > 0, got {scale}")
    sign = 1 if math.copysign(1.0, f) < 0.0 else 0
    abs_x = abs(f)
    code = (
        (1 if abs_x > 0.25 * s else 0)
        + (1 if abs_x >= 0.75 * s else 0)
        + (1 if abs_x > 1.25 * s else 0)
        + (1 if abs_x >= 1.75 * s else 0)
        + (1 if abs_x > 2.5 * s else 0)
        + (1 if abs_x >= 3.5 * s else 0)
        + (1 if abs_x > 5.0 * s else 0)
    )
    return code | (sign << 3)


def pack_e2m1_pair(lo_nibble: int, hi_nibble: int) -> int:
    """Pack low (even-dim) and high (odd-dim) E2M1 nibbles into one byte."""
    if not (0 <= lo_nibble <= 15 and 0 <= hi_nibble <= 15):
        raise ValueError(f"Nibbles must be in [0, 15], got ({lo_nibble}, {hi_nibble})")
    return (lo_nibble & 0x0F) | ((hi_nibble & 0x0F) << 4)


def unpack_e2m1_pair(byte: int) -> tuple[int, int]:
    """Unpack one byte into `(lo_nibble, hi_nibble)` E2M1 codes."""
    if not 0 <= byte <= 255:
        raise ValueError(f"Byte out of range [0, 255]: {byte}")
    return (byte & 0x0F, (byte >> 4) & 0x0F)


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def select_draft_lm_head_block_k(hidden_dim: int) -> int:
    """Select a power-of-2 Triton `BLOCK_K >= 32` for NVFP4 draft `lm_head`.

    Ensures `HALF_K = BLOCK_K // 2` (`16`, `32`, or `64`) and
    `GROUPS_PER_TILE = BLOCK_K // 16` (`2`, `4`, or `8`) are always powers of 2
    for `tl.arange(...)` and 4-byte Blackwell `cvt.rn.f16x2.e2m1x2` loads even
    when `hidden_dim` is a non-power-of-2 multiple of 16 (e.g. 16, 48, 96, 144).
    """
    if hidden_dim <= 0 or (hidden_dim % NVFP4_GROUP_SIZE) != 0:
        raise ValueError(
            f"hidden_dim must be a positive multiple of {NVFP4_GROUP_SIZE}, got {hidden_dim}"
        )
    if hidden_dim <= 32:
        return 32
    if hidden_dim <= 64:
        return 64
    return 128


def nvfp4_qsa_row_bytes(head_dim: int) -> int:
    """Total packed bytes per QSA NVFP4 KV head row: `head_dim // 2 + head_dim // 16`."""
    if head_dim <= 0 or (head_dim % NVFP4_GROUP_SIZE) != 0:
        raise ValueError(
            f"head_dim must be a positive multiple of {NVFP4_GROUP_SIZE}, got {head_dim}"
        )
    return head_dim // 2 + head_dim // NVFP4_GROUP_SIZE


def pack_nvfp4_qsa_kv_row(
    values: Sequence[float],
    *,
    tensor_scale: float = 1.0,
) -> bytes:
    """Pack one `[head_dim]` K or V vector into canonical QSA NVFP4 layout.

    Layout matches vLLM `_store_qat_row`:
      bytes `[0 : head_dim // 2]`                -> packed E2M1 pairs (even in lo, odd in hi)
      bytes `[head_dim // 2 : 9 * head_dim // 16]` -> FP8 E4M3FN group-16 scales
    """
    head_dim = len(values)
    if head_dim <= 0 or (head_dim % NVFP4_GROUP_SIZE) != 0:
        raise ValueError(
            f"Row length must be a positive multiple of {NVFP4_GROUP_SIZE}, got {head_dim}"
        )
    if tensor_scale <= 0.0 or not math.isfinite(tensor_scale):
        raise ValueError(f"tensor_scale must be finite and > 0, got {tensor_scale}")

    num_groups = head_dim // NVFP4_GROUP_SIZE
    packed_data = bytearray(head_dim // 2)
    packed_scales = bytearray(num_groups)
    inv_tensor_scale = 1.0 / float(tensor_scale)

    for g in range(num_groups):
        base = g * NVFP4_GROUP_SIZE
        group_vals = [float(values[base + i]) * inv_tensor_scale for i in range(NVFP4_GROUP_SIZE)]
        has_nonfinite = any(not math.isfinite(v) for v in group_vals)
        if has_nonfinite:
            scale_byte = FP8_E4M3_NAN_BYTE
            scale_f = 1.0
        else:
            amax = max(abs(v) for v in group_vals)
            raw_scale = min(max(amax / FP4_E2M1_MAX, FP8_E4M3_MIN_SUBNORMAL), FP8_E4M3_MAX)
            scale_byte = float_to_fp8_e4m3fn(raw_scale)
            scale_f = fp8_e4m3fn_to_float(scale_byte)
        packed_scales[g] = scale_byte
        for pair in range(NVFP4_GROUP_SIZE // 2):
            lo = encode_e2m1_nibble(group_vals[2 * pair], scale=scale_f)
            hi = encode_e2m1_nibble(group_vals[2 * pair + 1], scale=scale_f)
            packed_data[base // 2 + pair] = pack_e2m1_pair(lo, hi)

    return bytes(packed_data) + bytes(packed_scales)


def unpack_nvfp4_qsa_kv_row(
    row_bytes: bytes | bytearray | memoryview,
    head_dim: int,
    *,
    tensor_scale: float = 1.0,
) -> list[float]:
    """Unpack and dequantize one canonical QSA NVFP4 row to `[head_dim]` floats."""
    expected = nvfp4_qsa_row_bytes(head_dim)
    raw = bytes(row_bytes)
    if len(raw) != expected:
        raise ValueError(
            f"Expected {expected} bytes for head_dim={head_dim}, got {len(raw)}"
        )
    if tensor_scale <= 0.0 or not math.isfinite(tensor_scale):
        raise ValueError(f"tensor_scale must be finite and > 0, got {tensor_scale}")

    data_len = head_dim // 2
    num_groups = head_dim // NVFP4_GROUP_SIZE
    out: list[float] = [0.0] * head_dim
    for g in range(num_groups):
        group_scale = fp8_e4m3fn_to_float(raw[data_len + g]) * float(tensor_scale)
        base = g * NVFP4_GROUP_SIZE
        for pair in range(NVFP4_GROUP_SIZE // 2):
            lo, hi = unpack_e2m1_pair(raw[base // 2 + pair])
            out[base + 2 * pair] = decode_e2m1_nibble(lo) * group_scale
            out[base + 2 * pair + 1] = decode_e2m1_nibble(hi) * group_scale
    return out


def pack_nvfp4_qsa_kv_block(
    block: Sequence[Sequence[float]],
    *,
    tensor_scale: float = 1.0,
) -> list[bytes]:
    """Pack a `[num_tokens, head_dim]` QSA K or V block into NVFP4 rows."""
    return [pack_nvfp4_qsa_kv_row(row, tensor_scale=tensor_scale) for row in block]


def unpack_nvfp4_qsa_kv_block(
    packed_block: Sequence[bytes | bytearray],
    head_dim: int,
    *,
    tensor_scale: float = 1.0,
) -> list[list[float]]:
    """Unpack a `[num_tokens]` list of QSA NVFP4 rows into `[num_tokens, head_dim]` floats."""
    return [
        unpack_nvfp4_qsa_kv_row(row, head_dim, tensor_scale=tensor_scale)
        for row in packed_block
    ]


@dataclass(frozen=True)
class Nvfp4DraftLmHeadWeight:
    """NVFP4 block-16 quantized draft `lm_head` weight matching vLLM ModelOpt/online layout.

    Each output vocab row `v` stores:
      - `packed_weight[v]`: `hidden_size // 2` bytes of packed E2M1 pairs
      - `block_scales[v]`: `hidden_size // 16` bytes of FP8 E4M3FN group scales
    Shared across the tensor:
      - `global_scale`: FP32 dequantization scale `max(amax / (6.0 * 448.0), 1e-12)`
    """

    vocab_size: int
    hidden_size: int
    packed_weight: tuple[bytes, ...]
    block_scales: tuple[bytes, ...]
    global_scale: float

    @property
    def nbytes(self) -> int:
        return sum(len(r) for r in self.packed_weight) + sum(len(s) for s in self.block_scales) + 4


def quantize_nvfp4_draft_lm_head(
    weight: Sequence[Sequence[float]],
) -> Nvfp4DraftLmHeadWeight:
    """Quantize a `[V, K]` draft `lm_head` weight to NVFP4 block-16 (E2M1 + E4M3 + FP32 global scale)."""
    vocab_size = len(weight)
    if vocab_size == 0:
        raise ValueError("weight must have at least 1 vocab row")
    hidden_size = len(weight[0])
    if hidden_size <= 0 or (hidden_size % NVFP4_GROUP_SIZE) != 0:
        raise ValueError(
            f"hidden_size must be a positive multiple of {NVFP4_GROUP_SIZE}, got {hidden_size}"
        )
    for idx, row in enumerate(weight):
        if len(row) != hidden_size:
            raise ValueError(
                f"Inconsistent row width at row {idx}: {len(row)} != {hidden_size}"
            )

    amax = max(max(abs(float(x)) for x in row) for row in weight)
    global_scale = max(amax / (FP4_E2M1_MAX * FP8_E4M3_MAX), 1e-12)
    num_groups = hidden_size // NVFP4_GROUP_SIZE

    packed_rows: list[bytes] = []
    scale_rows: list[bytes] = []
    for row in weight:
        row_packed = bytearray(hidden_size // 2)
        row_scales = bytearray(num_groups)
        for g in range(num_groups):
            base = g * NVFP4_GROUP_SIZE
            group_vals = [float(row[base + i]) for i in range(NVFP4_GROUP_SIZE)]
            g_amax = max(abs(x) for x in group_vals)
            raw_s = min(
                max((g_amax / FP4_E2M1_MAX) / global_scale, FP8_E4M3_MIN_SUBNORMAL),
                FP8_E4M3_MAX,
            )
            scale_byte = float_to_fp8_e4m3fn(raw_s)
            row_scales[g] = scale_byte
            eff_scale = fp8_e4m3fn_to_float(scale_byte) * global_scale
            for pair in range(NVFP4_GROUP_SIZE // 2):
                lo = encode_e2m1_nibble(group_vals[2 * pair], scale=eff_scale)
                hi = encode_e2m1_nibble(group_vals[2 * pair + 1], scale=eff_scale)
                row_packed[base // 2 + pair] = pack_e2m1_pair(lo, hi)
        packed_rows.append(bytes(row_packed))
        scale_rows.append(bytes(row_scales))

    return Nvfp4DraftLmHeadWeight(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        packed_weight=tuple(packed_rows),
        block_scales=tuple(scale_rows),
        global_scale=global_scale,
    )


def dequantize_nvfp4_draft_lm_head(
    qweight: Nvfp4DraftLmHeadWeight,
) -> list[list[float]]:
    """Dequantize an `Nvfp4DraftLmHeadWeight` back to `[V, K]` float values."""
    num_groups = qweight.hidden_size // NVFP4_GROUP_SIZE
    out: list[list[float]] = []
    for v_idx in range(qweight.vocab_size):
        row_packed = qweight.packed_weight[v_idx]
        row_scales = qweight.block_scales[v_idx]
        vals = [0.0] * qweight.hidden_size
        for g in range(num_groups):
            eff_scale = fp8_e4m3fn_to_float(row_scales[g]) * qweight.global_scale
            base = g * NVFP4_GROUP_SIZE
            for pair in range(NVFP4_GROUP_SIZE // 2):
                lo, hi = unpack_e2m1_pair(row_packed[base // 2 + pair])
                vals[base + 2 * pair] = decode_e2m1_nibble(lo) * eff_scale
                vals[base + 2 * pair + 1] = decode_e2m1_nibble(hi) * eff_scale
        out.append(vals)
    return out


def nvfp4_draft_lm_head_forward_reference(
    hidden: Sequence[Sequence[float]],
    qweight: Nvfp4DraftLmHeadWeight,
) -> list[list[float]]:
    """Pure-Python reference projection `[M, K] @ dequant(W)^T -> [M, V]` for NVFP4 draft `lm_head`."""
    deq = dequantize_nvfp4_draft_lm_head(qweight)
    logits: list[list[float]] = []
    for r_idx, h_row in enumerate(hidden):
        if len(h_row) != qweight.hidden_size:
            raise ValueError(
                f"Hidden row {r_idx} width {len(h_row)} != weight hidden_size {qweight.hidden_size}"
            )
        h_f = [float(x) for x in h_row]
        logits.append(
            [
                sum(h_f[k] * w_row[k] for k in range(qweight.hidden_size))
                for w_row in deq
            ]
        )
    return logits


# ---------------------------------------------------------------------------
# Lazy-imported SM120 Triton kernels (QSA NVFP4 KV + NVFP4 draft lm_head)
# ---------------------------------------------------------------------------

_NVFP4_QSA_KERNELS: dict[str, Any] | None = None


def _load_nvfp4_qsa_kernels() -> dict[str, Any]:
    global _NVFP4_QSA_KERNELS
    if _NVFP4_QSA_KERNELS is not None:
        return _NVFP4_QSA_KERNELS

    import triton
    import triton.language as tl

    @triton.jit
    def _e2m1_to_fp16(packed):
        """Convert 4 packed E2M1 bytes into even/odd FP16 halves via Blackwell PTX."""
        return tl.inline_asm_elementwise(
            asm="""
            {
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 p0, p1, p2, p3;
            mov.b32 {b0, b1, b2, b3}, $4;
            cvt.rn.f16x2.e2m1x2 p0, b0;
            cvt.rn.f16x2.e2m1x2 p1, b1;
            cvt.rn.f16x2.e2m1x2 p2, b2;
            cvt.rn.f16x2.e2m1x2 p3, b3;
            prmt.b32 $0, p0, p1, 0x5410;
            prmt.b32 $1, p2, p3, 0x5410;
            prmt.b32 $2, p0, p1, 0x7632;
            prmt.b32 $3, p2, p3, 0x7632;
            }
            """,
            constraints="=r,=r,=r,=r,r",
            args=[packed],
            dtype=(tl.float16, tl.float16),
            is_pure=True,
            pack=4,
        )

    @triton.jit
    def _e2m1_nibble_to_fp16(nibble):
        exponent = (nibble >> 1) & 3
        half_mantissa = (nibble & 1).to(tl.float16) * 0.5
        magnitude = tl.where(
            exponent == 0,
            half_mantissa,
            (1 << tl.maximum(exponent - 1, 0)).to(tl.float16) * (1.0 + half_mantissa),
        )
        return tl.where((nibble & 8) != 0, -magnitude, magnitude)

    @triton.jit
    def _store_nvfp4_qsa_row(dst, x, HEAD_DIM: tl.constexpr):
        groups = tl.reshape(x, (HEAD_DIM // 16, 16))
        abs_x = tl.abs(groups)
        amax = tl.max(tl.where(abs_x == abs_x, abs_x, float("inf")), axis=1)
        scale = tl.clamp(amax * (1.0 / 6.0), 2.0**-9, 448.0)
        fp8 = scale.to(tl.float8e4nv)
        bits = fp8.to(tl.uint8, bitcast=True)
        s = fp8.to(tl.float32)[:, None]
        scale_bytes = tl.where(amax < float("inf"), bits, 0x7F).to(tl.uint8)
        code = (
            (abs_x > 0.25 * s).to(tl.int32)
            + (abs_x >= 0.75 * s).to(tl.int32)
            + (abs_x > 1.25 * s).to(tl.int32)
            + (abs_x >= 1.75 * s).to(tl.int32)
            + (abs_x > 2.5 * s).to(tl.int32)
            + (abs_x >= 3.5 * s).to(tl.int32)
            + (abs_x > 5.0 * s).to(tl.int32)
        )
        sign = (groups.to(tl.int32, bitcast=True) >> 31) & 1
        lo, hi = tl.split(tl.reshape(code | (sign << 3), (HEAD_DIM // 2, 2)))
        tl.store(dst + tl.arange(0, HEAD_DIM // 2), (lo | (hi << 4)).to(tl.uint8))
        tl.store(dst + HEAD_DIM // 2 + tl.arange(0, HEAD_DIM // 16), scale_bytes)

    @triton.jit
    def _load_nvfp4_qsa_rows(
        rows, valid, HEAD_DIM: tl.constexpr, NATIVE_E2M1: tl.constexpr
    ):
        pairs = tl.arange(0, HEAD_DIM // 2)
        packed = tl.load(rows[:, None] + pairs[None, :], mask=valid[:, None], other=0)
        scales = tl.load(
            rows[:, None] + HEAD_DIM // 2 + tl.arange(0, HEAD_DIM // 16)[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.float8e4nv, bitcast=True)
        scales = tl.reshape(
            tl.broadcast_to(
                scales.to(tl.float16)[:, :, None],
                (rows.shape[0], HEAD_DIM // 16, 8),
            ),
            (rows.shape[0], HEAD_DIM // 2),
        )
        if NATIVE_E2M1:
            even, odd = _e2m1_to_fp16(packed)
        else:
            even = _e2m1_nibble_to_fp16(packed & 0xF)
            odd = _e2m1_nibble_to_fp16(packed >> 4)
        return even * scales, odd * scales

    @triton.jit(
        do_not_specialize=[
            "num_blocks",
            "stride_block",
            "stride_token",
            "stride_head",
            "stride_row",
            "stride_row_head",
            "stride_row_dim",
        ]
    )
    def _store_nvfp4_qsa_kv_kernel(
        cache,
        slots,
        rows,
        stride_block,
        stride_token,
        stride_head,
        stride_row,
        stride_row_head,
        stride_row_dim,
        num_blocks,
        PAGE_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        slot = tl.load(slots + row).to(tl.int64)
        page = slot // PAGE_SIZE
        if slot < 0 or page >= num_blocks:
            return
        dims = tl.arange(0, HEAD_DIM)
        x = tl.load(
            rows
            + row * stride_row
            + head * stride_row_head
            + dims * stride_row_dim
        ).to(tl.float32)
        dst = (
            cache
            + page * stride_block
            + (slot % PAGE_SIZE) * stride_token
            + head * stride_head
        )
        _store_nvfp4_qsa_row(dst, x, HEAD_DIM)

    @triton.jit(
        do_not_specialize=[
            "num_rows",
            "num_cache_blocks",
            "num_requests",
            "stride_q_row",
            "stride_q_head",
            "stride_kv_block",
            "stride_kv_token",
            "stride_kv_head",
            "stride_indices_row",
            "stride_table_req",
            "stride_output_row",
            "stride_output_head",
        ]
    )
    def _qsa_nvfp4_decode_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        selected_tokens_ptr,
        block_table_ptr,
        token_to_req_ptr,
        output_ptr,
        softmax_scale,
        stride_q_row,
        stride_q_head,
        stride_kv_block,
        stride_kv_token,
        stride_kv_head,
        stride_indices_row,
        stride_table_req,
        stride_output_row,
        stride_output_head,
        num_rows,
        num_cache_blocks,
        num_requests,
        NUM_SELECTED: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        PAGE_TABLE_WIDTH: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NATIVE_E2M1: tl.constexpr,
    ):
        HALF: tl.constexpr = HEAD_DIM // 2
        row = tl.program_id(0).to(tl.int64)
        kv_head = tl.program_id(1).to(tl.int64)
        if row >= num_rows:
            return
        request = tl.load(token_to_req_ptr + row)
        safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1).to(tl.int64)

        head_offsets = tl.arange(0, BLOCK_M)
        pair_offsets = tl.arange(0, HALF)
        col_offsets = tl.arange(0, BLOCK_N)
        first_head = kv_head * GROUP_SIZE
        head_mask = head_offsets[:, None] < GROUP_SIZE

        q_even_ptrs = (
            q_ptr
            + row * stride_q_row
            + (first_head + head_offsets[:, None].to(tl.int64)) * stride_q_head
            + 2 * pair_offsets[None, :]
        )
        q_even = tl.load(q_even_ptrs, mask=head_mask, other=0.0).to(tl.float16)
        q_odd = tl.load(q_even_ptrs + 1, mask=head_mask, other=0.0).to(tl.float16)
        score_scale = softmax_scale * 1.4426950408889634

        max_val = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
        norm = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc_even = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
        acc_odd = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)

        k_head_ptr = k_cache_ptr + kv_head * stride_kv_head
        v_head_ptr = v_cache_ptr + kv_head * stride_kv_head
        for tile in range(0, tl.cdiv(NUM_SELECTED, BLOCK_N)):
            cols = tile * BLOCK_N + col_offsets
            in_bounds = cols < NUM_SELECTED
            tok = tl.load(
                selected_tokens_ptr + row * stride_indices_row + cols,
                mask=in_bounds,
                other=-1,
            )
            safe_tok = tl.maximum(tok, 0)
            valid = in_bounds & (request >= 0) & (request < num_requests) & (tok >= 0)
            page = safe_tok // PAGE_SIZE
            page_off = safe_tok % PAGE_SIZE
            valid &= page < PAGE_TABLE_WIDTH
            phys_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(page, PAGE_TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            )
            valid &= (phys_page >= 0) & (phys_page < num_cache_blocks)
            tok_off = (
                tl.maximum(phys_page, 0).to(tl.int64) * stride_kv_block
                + page_off * stride_kv_token
            )
            k_even, k_odd = _load_nvfp4_qsa_rows(
                k_head_ptr + tok_off, valid, HEAD_DIM, NATIVE_E2M1
            )
            v_even, v_odd = _load_nvfp4_qsa_rows(
                v_head_ptr + tok_off, valid, HEAD_DIM, NATIVE_E2M1
            )
            scores = tl.dot(q_even, tl.trans(k_even)) + tl.dot(q_odd, tl.trans(k_odd))
            scores = tl.where(valid[None, :], scores * score_scale, -1.0e20)
            next_max = tl.maximum(max_val, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_val - next_max)
            probs = tl.where(
                valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
            )
            probs_fp16 = probs.to(tl.float16)
            acc_even = tl.dot(probs_fp16, v_even, acc=acc_even * alpha[:, None])
            acc_odd = tl.dot(probs_fp16, v_odd, acc=acc_odd * alpha[:, None])
            norm = norm * alpha + tl.sum(probs, axis=1)
            max_val = next_max

        has_vals = norm > 0
        inv_norm = 1.0 / tl.maximum(norm, 1.0e-20)
        out_even = tl.where(has_vals[:, None], acc_even * inv_norm[:, None], 0.0)
        out_odd = tl.where(has_vals[:, None], acc_odd * inv_norm[:, None], 0.0)
        out_joined = tl.reshape(tl.join(out_even, out_odd), (BLOCK_M, HEAD_DIM))
        dim_offsets = tl.arange(0, HEAD_DIM)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None].to(tl.int64)) * stride_output_head
            + dim_offsets[None, :],
            out_joined.to(output_ptr.dtype.element_ty),
            mask=head_mask,
        )

    @triton.jit(
        do_not_specialize=[
            "num_rows",
            "vocab_size",
            "stride_x_row",
            "stride_w_row",
            "stride_s_row",
            "stride_out_row",
        ]
    )
    def _nvfp4_draft_lm_head_gemv_kernel(
        x_ptr,
        w_packed_ptr,
        w_scale_ptr,
        global_scale,
        out_ptr,
        num_rows,
        vocab_size,
        stride_x_row,
        stride_w_row,
        stride_s_row,
        stride_out_row,
        HIDDEN_DIM: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
        NATIVE_E2M1: tl.constexpr,
    ):
        """W4A16 NVFP4 draft `lm_head` projection kernel (`[M, K] x [V, K]^T -> [M, V]`)."""
        row = tl.program_id(0).to(tl.int64)
        v_tile = tl.program_id(1)
        if row >= num_rows:
            return
        v_offs = v_tile * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask = v_offs < vocab_size
        v_offs_i64 = v_offs.to(tl.int64)
        acc = tl.zeros((BLOCK_V,), dtype=tl.float32)

        half_bk: tl.constexpr = BLOCK_K // 2
        groups_bk: tl.constexpr = BLOCK_K // 16
        half_hidden: tl.constexpr = HIDDEN_DIM // 2
        num_scale_groups: tl.constexpr = HIDDEN_DIM // 16
        pair_offs = tl.arange(0, half_bk)
        group_offs = tl.arange(0, groups_bk)

        for k_tile in range(0, tl.cdiv(HIDDEN_DIM, BLOCK_K)):
            k_base = k_tile * BLOCK_K
            k_even_offs = k_base + 2 * pair_offs
            k_odd_offs = k_even_offs + 1
            mask_even = k_even_offs < HIDDEN_DIM
            mask_odd = k_odd_offs < HIDDEN_DIM
            pack_offs = (k_base // 2) + pair_offs
            mask_pack = pack_offs < half_hidden
            scale_group_offs = (k_base // 16) + group_offs
            mask_scale = scale_group_offs < num_scale_groups

            x_even = tl.load(
                x_ptr + row * stride_x_row + k_even_offs,
                mask=mask_even,
                other=0.0,
            ).to(tl.float32)
            x_odd = tl.load(
                x_ptr + row * stride_x_row + k_odd_offs,
                mask=mask_odd,
                other=0.0,
            ).to(tl.float32)
            packed = tl.load(
                w_packed_ptr + v_offs_i64[:, None] * stride_w_row + pack_offs[None, :],
                mask=v_mask[:, None] & mask_pack[None, :],
                other=0,
            )
            scales = tl.load(
                w_scale_ptr + v_offs_i64[:, None] * stride_s_row + scale_group_offs[None, :],
                mask=v_mask[:, None] & mask_scale[None, :],
                other=0,
            ).to(tl.float8e4nv, bitcast=True)
            scales_f = tl.reshape(
                tl.broadcast_to(
                    scales.to(tl.float32)[:, :, None],
                    (BLOCK_V, groups_bk, 8),
                ),
                (BLOCK_V, half_bk),
            )
            if NATIVE_E2M1:
                w_even, w_odd = _e2m1_to_fp16(packed)
            else:
                w_even = _e2m1_nibble_to_fp16(packed & 0xF)
                w_odd = _e2m1_nibble_to_fp16(packed >> 4)
            w_even_f = w_even.to(tl.float32) * scales_f
            w_odd_f = w_odd.to(tl.float32) * scales_f
            acc += tl.sum(w_even_f * x_even[None, :] + w_odd_f * x_odd[None, :], axis=1)

        tl.store(
            out_ptr + row * stride_out_row + v_offs_i64,
            (acc * global_scale).to(out_ptr.dtype.element_ty),
            mask=v_mask,
        )

    _NVFP4_QSA_KERNELS = {
        "store_kv": _store_nvfp4_qsa_kv_kernel,
        "decode": _qsa_nvfp4_decode_kernel,
        "draft_lm_head": _nvfp4_draft_lm_head_gemv_kernel,
    }
    return _NVFP4_QSA_KERNELS


def qsa_store_nvfp4_kv_sm120(
    cache: Any,
    slot_mapping: Any,
    rows: Any,
) -> None:
    """Store post-RoPE K or V rows into a paged NVFP4 QSA cache on SM120."""
    import torch

    if cache.ndim != 4:
        raise ValueError(f"cache must be 4D [num_blocks, page_size, kv_heads, row_bytes], got {cache.ndim}D")
    if rows.ndim != 3:
        raise ValueError(f"rows must be 3D [num_tokens, kv_heads, head_dim], got {rows.ndim}D")
    if slot_mapping.ndim != 1:
        raise ValueError(f"slot_mapping must be 1D [num_tokens], got {slot_mapping.ndim}D")
    if int(slot_mapping.shape[0]) != int(rows.shape[0]):
        raise ValueError(
            f"slot_mapping length ({int(slot_mapping.shape[0])}) != rows.shape[0] ({int(rows.shape[0])})"
        )
    if int(cache.shape[2]) != int(rows.shape[1]):
        raise ValueError(
            f"cache kv_heads ({int(cache.shape[2])}) != rows kv_heads ({int(rows.shape[1])})"
        )
    page_size = int(cache.shape[1])
    head_dim = int(rows.shape[2])
    if page_size <= 0:
        raise ValueError(f"cache page_size must be > 0, got {page_size}")
    if not _is_power_of_two(head_dim) or head_dim < NVFP4_GROUP_SIZE:
        raise ValueError(
            f"qsa_store_nvfp4_kv_sm120 requires power-of-2 head_dim >= {NVFP4_GROUP_SIZE}, got {head_dim}"
        )
    expected_row_bytes = nvfp4_qsa_row_bytes(head_dim)
    if int(cache.shape[3]) != expected_row_bytes:
        raise ValueError(
            f"cache row_bytes ({int(cache.shape[3])}) != expected {expected_row_bytes} for head_dim={head_dim}"
        )
    if cache.dtype != torch.uint8:
        raise ValueError(f"cache must have dtype torch.uint8, got {cache.dtype}")
    if rows.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"rows must be fp16/bf16/fp32, got {rows.dtype}")
    if int(cache.stride(3)) != 1:
        raise ValueError(f"cache last dim must be contiguous (stride=1), got stride(3)={int(cache.stride(3))}")
    if int(slot_mapping.stride(0)) != 1:
        raise ValueError(f"slot_mapping must be contiguous (stride=1), got stride(0)={int(slot_mapping.stride(0))}")

    if int(slot_mapping.numel()) == 0:
        return
    kernels = _load_nvfp4_qsa_kernels()
    kernels["store_kv"][(int(slot_mapping.numel()), int(rows.shape[1]))](
        cache,
        slot_mapping,
        rows,
        *cache.stride()[:3],
        *rows.stride(),
        int(cache.shape[0]),
        PAGE_SIZE=page_size,
        HEAD_DIM=head_dim,
        num_warps=4,
    )


def qsa_nvfp4_decode_sm120(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    selected_tokens: Any,
    block_table: Any,
    token_to_req: Any,
    out: Any,
    *,
    softmax_scale: float | None = None,
    native_e2m1: bool = True,
) -> None:
    """Launch SM120 Triton QSA NVFP4 decode attention kernel."""
    import torch
    import triton

    if q.ndim != 3 or out.ndim != 3:
        raise ValueError(f"q and out must be 3D [num_rows, q_heads, head_dim], got {q.ndim}D and {out.ndim}D")
    if tuple(out.shape) != tuple(q.shape):
        raise ValueError(f"out.shape {tuple(out.shape)} != q.shape {tuple(q.shape)}")
    if k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError("k_cache and v_cache must be 4D [num_blocks, page_size, kv_heads, row_bytes]")
    if tuple(k_cache.shape) != tuple(v_cache.shape):
        raise ValueError(f"k_cache.shape {tuple(k_cache.shape)} != v_cache.shape {tuple(v_cache.shape)}")
    if selected_tokens.ndim != 2 or block_table.ndim != 2 or token_to_req.ndim != 1:
        raise ValueError("selected_tokens and block_table must be 2D; token_to_req must be 1D")

    num_rows, num_q_heads, head_dim = (
        int(q.shape[0]),
        int(q.shape[1]),
        int(q.shape[2]),
    )
    num_cache_blocks = int(k_cache.shape[0])
    page_size = int(k_cache.shape[1])
    num_kv_heads = int(k_cache.shape[2])
    num_requests = int(block_table.shape[0])
    page_table_width = int(block_table.shape[1])
    num_selected = int(selected_tokens.shape[1])

    if not _is_power_of_two(head_dim) or head_dim < 32:
        raise ValueError(
            f"qsa_nvfp4_decode_sm120 requires power-of-2 head_dim >= 32, got {head_dim}"
        )
    if num_kv_heads <= 0 or num_q_heads <= 0 or (num_q_heads % num_kv_heads) != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be a positive multiple of num_kv_heads ({num_kv_heads})"
        )
    expected_row_bytes = nvfp4_qsa_row_bytes(head_dim)
    if int(k_cache.shape[3]) != expected_row_bytes:
        raise ValueError(
            f"k_cache row_bytes ({int(k_cache.shape[3])}) != expected {expected_row_bytes} for head_dim={head_dim}"
        )
    if num_cache_blocks <= 0 or page_size <= 0 or num_requests <= 0 or page_table_width <= 0:
        raise ValueError(
            f"cache/block_table dimensions must be > 0, got blocks={num_cache_blocks}, "
            f"page_size={page_size}, num_requests={num_requests}, table_width={page_table_width}"
        )
    if int(selected_tokens.shape[0]) != num_rows or int(token_to_req.shape[0]) != num_rows:
        raise ValueError(
            f"selected_tokens.shape[0] ({int(selected_tokens.shape[0])}) and "
            f"token_to_req.shape[0] ({int(token_to_req.shape[0])}) must match num_rows ({num_rows})"
        )
    if k_cache.dtype != torch.uint8 or v_cache.dtype != torch.uint8:
        raise ValueError(f"k_cache/v_cache must have dtype torch.uint8, got {k_cache.dtype}/{v_cache.dtype}")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"q must be fp16/bf16/fp32, got {q.dtype}")
    if out.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"out must be fp16/bf16/fp32, got {out.dtype}")
    if (
        int(q.stride(2)) != 1
        or int(out.stride(2)) != 1
        or int(k_cache.stride(3)) != 1
        or int(v_cache.stride(3)) != 1
        or tuple(k_cache.stride()[:3]) != tuple(v_cache.stride()[:3])
        or int(selected_tokens.stride(1)) != 1
        or int(block_table.stride(1)) != 1
        or int(token_to_req.stride(0)) != 1
    ):
        raise ValueError(
            "qsa_nvfp4_decode_sm120 requires contiguous last dimensions and matching k_cache/v_cache strides"
        )

    if num_rows == 0:
        return
    if num_selected == 0:
        out.zero_()
        return

    group_size = num_q_heads // num_kv_heads
    scale = (head_dim**-0.5) if softmax_scale is None else float(softmax_scale)
    kernels = _load_nvfp4_qsa_kernels()
    kernels["decode"][(num_rows, num_kv_heads)](
        q,
        k_cache,
        v_cache,
        selected_tokens,
        block_table,
        token_to_req,
        out,
        scale,
        q.stride(0),
        q.stride(1),
        *k_cache.stride()[:3],
        selected_tokens.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        num_rows,
        num_cache_blocks,
        num_requests,
        NUM_SELECTED=num_selected,
        PAGE_SIZE=page_size,
        PAGE_TABLE_WIDTH=page_table_width,
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        BLOCK_M=max(triton.next_power_of_2(group_size), 16),
        BLOCK_N=32,
        NATIVE_E2M1=native_e2m1,
        num_warps=4,
        num_stages=2,
    )


def nvfp4_draft_lm_head_sm120(
    hidden: Any,
    packed_weight: Any,
    block_scales: Any,
    global_scale: float,
    out: Any,
    *,
    native_e2m1: bool = True,
) -> None:
    """Launch SM120 Triton NVFP4 W4A16 draft `lm_head` projection kernel."""
    import torch

    if hidden.ndim != 2 or packed_weight.ndim != 2 or block_scales.ndim != 2 or out.ndim != 2:
        raise ValueError(
            "nvfp4_draft_lm_head_sm120 requires 2D tensors: hidden [M, K], "
            "packed_weight [V, K//2], block_scales [V, K//16], out [M, V]"
        )
    num_rows, hidden_dim = int(hidden.shape[0]), int(hidden.shape[1])
    block_k = select_draft_lm_head_block_k(hidden_dim)
    vocab_size = int(packed_weight.shape[0])
    if tuple(packed_weight.shape) != (vocab_size, hidden_dim // 2):
        raise ValueError(
            f"packed_weight.shape {tuple(packed_weight.shape)} != ({vocab_size}, {hidden_dim // 2})"
        )
    if tuple(block_scales.shape) != (vocab_size, hidden_dim // NVFP4_GROUP_SIZE):
        raise ValueError(
            f"block_scales.shape {tuple(block_scales.shape)} != "
            f"({vocab_size}, {hidden_dim // NVFP4_GROUP_SIZE})"
        )
    if tuple(out.shape) != (num_rows, vocab_size):
        raise ValueError(f"out.shape {tuple(out.shape)} != ({num_rows}, {vocab_size})")
    if packed_weight.dtype != torch.uint8:
        raise ValueError(f"packed_weight must have dtype torch.uint8, got {packed_weight.dtype}")
    if block_scales.dtype == torch.float8_e4m3fn:
        scales_u8 = block_scales.view(torch.uint8)
    elif block_scales.dtype == torch.uint8:
        scales_u8 = block_scales
    else:
        raise ValueError(
            f"block_scales must have dtype torch.uint8 or torch.float8_e4m3fn, got {block_scales.dtype}"
        )
    if hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"hidden must be fp16/bf16/fp32, got {hidden.dtype}")
    if out.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"out must be fp16/bf16/fp32, got {out.dtype}")
    if (
        int(hidden.stride(1)) != 1
        or int(packed_weight.stride(1)) != 1
        or int(scales_u8.stride(1)) != 1
        or int(out.stride(1)) != 1
    ):
        raise ValueError("nvfp4_draft_lm_head_sm120 requires contiguous last dimensions (stride(1) == 1)")
    gs = float(global_scale)
    if not math.isfinite(gs) or gs <= 0.0:
        raise ValueError(f"global_scale must be finite and > 0, got {global_scale}")

    if num_rows == 0 or vocab_size == 0:
        return
    block_v = 32
    grid = (num_rows, (vocab_size + block_v - 1) // block_v)
    kernels = _load_nvfp4_qsa_kernels()
    kernels["draft_lm_head"][grid](
        hidden,
        packed_weight,
        scales_u8,
        gs,
        out,
        num_rows,
        vocab_size,
        hidden.stride(0),
        packed_weight.stride(0),
        scales_u8.stride(0),
        out.stride(0),
        HIDDEN_DIM=hidden_dim,
        BLOCK_V=block_v,
        BLOCK_K=block_k,
        NATIVE_E2M1=native_e2m1,
        num_warps=4,
    )


__all__ = [
    "E2M1_MAGNITUDES",
    "FP4_E2M1_MAX",
    "FP8_E4M3_MAX",
    "FP8_E4M3_MIN_SUBNORMAL",
    "FP8_E4M3_NAN_BYTE",
    "NVFP4_GROUP_SIZE",
    "Nvfp4DraftLmHeadWeight",
    "decode_e2m1_nibble",
    "dequantize_nvfp4_draft_lm_head",
    "encode_e2m1_nibble",
    "float_to_fp8_e4m3fn",
    "fp8_e4m3fn_to_float",
    "nvfp4_draft_lm_head_forward_reference",
    "nvfp4_draft_lm_head_sm120",
    "nvfp4_qsa_row_bytes",
    "pack_e2m1_pair",
    "pack_nvfp4_qsa_kv_block",
    "pack_nvfp4_qsa_kv_row",
    "qsa_nvfp4_decode_sm120",
    "qsa_store_nvfp4_kv_sm120",
    "quantize_nvfp4_draft_lm_head",
    "select_draft_lm_head_block_k",
    "unpack_e2m1_pair",
    "unpack_nvfp4_qsa_kv_block",
    "unpack_nvfp4_qsa_kv_row",
]
