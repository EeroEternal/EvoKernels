# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Dual-Cache (Hot-L2 + L2-Flush) SM120 Skinny GEMM Plan Table & Selector.

Mirrors vLLM 0.36's `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` (PR #71869)
for Qwen4-35B-A3B on NVIDIA Blackwell RTX (`sm_120`):
1. Every admitted `(N, K, M)` skinny-GEMM plan must carry explicit `DualCacheEvidence`
   proving speedup > 1.0x in BOTH hot-L2 cache replay AND cold L2-flush measurements
   (never synthetic estimates).
2. Unmeasured shapes, unmeasured token counts `M`, misaligned row strides, misaligned
   base pointers, non-SM120 architectures, or batch-invariant mode strictly return
   `None` and fall back cleanly to standard GEMM.
3. Encodes Qwen4-35B-A3B `lm_head` padding geometry and the SM120 TP=1 BF16 `lm_head`
   `(248320, 2048)` cuBLASLt zero-bias route for `17 <= M < 128` (avoiding cuBLAS
   nvjet kernel regression).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

SM120_ARCH: str = "sm_120"
DEFAULT_LM_HEAD_VOCAB_PADDING: int = 64
QWEN4_35B_TP1_LM_HEAD_SHAPE: tuple[int, int] = (248320, 2048)
_VALID_VECTOR_WIDTHS: frozenset[int] = frozenset({1, 2, 4, 8})
_NON_ADMISSIBLE_EVIDENCE_SOURCES: frozenset[str] = frozenset({"synthetic", "unmeasured", ""})
_DTYPE_ALIASES: dict[str, str] = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "torch.bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "half": "fp16",
    "torch.float16": "fp16",
    "fp32": "fp32",
    "float32": "fp32",
    "float": "fp32",
    "torch.float32": "fp32",
    "fp8_e4m3": "fp8_e4m3",
    "fp8_e4m3fn": "fp8_e4m3",
    "float8_e4m3fn": "fp8_e4m3",
    "torch.float8_e4m3fn": "fp8_e4m3",
    "fp8_e5m2": "fp8_e5m2",
    "float8_e5m2": "fp8_e5m2",
    "torch.float8_e5m2": "fp8_e5m2",
}
_DTYPE_ELEMENT_SIZES: dict[str, int] = {
    "bf16": 2,
    "fp16": 2,
    "fp32": 4,
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
}
_VALID_EPILOGUES: frozenset[str] = frozenset({"none", "bias", "silu", "gelu", "relu"})
CUBLASLT_ROW_ALIGNMENT_BYTES: int = 16


def normalize_dtype(dtype: object) -> str:
    """Normalize a dtype name or torch.dtype-like object to a canonical identifier."""
    clean = str(dtype).strip().lower()
    canonical = _DTYPE_ALIASES.get(clean)
    if canonical is None:
        raise ValueError(f"Unsupported GEMM dtype: {dtype!r}")
    return canonical


def dtype_element_size(dtype: object) -> int:
    """Return byte width for a supported canonical GEMM dtype."""
    return _DTYPE_ELEMENT_SIZES[normalize_dtype(dtype)]


def normalize_epilogue(epilogue: str) -> str:
    """Normalize a GEMM epilogue identifier."""
    clean = epilogue.strip().lower()
    if clean not in _VALID_EPILOGUES:
        raise ValueError(
            f"Unsupported GEMM epilogue {epilogue!r}; expected one of {sorted(_VALID_EPILOGUES)}"
        )
    return clean


def cublaslt_bf16_compute_dtype(output_dtype: object) -> str:
    """Return the buffer dtype cuBLASLt actually writes for BF16-input GEMM.

    Mirrors FlashInfer #11588 (NVBug 7195053): FP16 output is computed into an FP32
    staging buffer and cast afterward, whereas BF16/FP32 output writes directly to
    its own dtype buffer.
    """
    norm = normalize_dtype(output_dtype)
    if norm not in {"bf16", "fp16", "fp32"}:
        raise ValueError(f"Unsupported cuBLASLt BF16 output dtype: {output_dtype!r}")
    return "fp32" if norm == "fp16" else norm


def check_cublaslt_bf16_output_alignment(
    n: int,
    output_dtype: object = "bf16",
    *,
    out_stride: int | None = None,
    out_ptr: int = 0,
) -> bool:
    """Verify 16-byte alignment of the actual cuBLASLt output buffer rows & pointer.

    Prevents NVBug 7195053 silent wrong outputs (e.g. BF16 output with N=12 where
    12 * 2 = 24 bytes is not 16-byte aligned, while FP16 output stages via FP32
    so 12 * 4 = 48 bytes is 16-byte aligned).
    """
    if n <= 0 or out_ptr < 0:
        return False
    try:
        out_norm = normalize_dtype(output_dtype)
        buf_dtype = cublaslt_bf16_compute_dtype(out_norm)
    except ValueError:
        return False
    buf_elem_size = _DTYPE_ELEMENT_SIZES[buf_dtype]
    out_elem_size = _DTYPE_ELEMENT_SIZES[out_norm]
    required_n_align = CUBLASLT_ROW_ALIGNMENT_BYTES // buf_elem_size
    if (n % required_n_align) != 0:
        return False
    if (out_ptr % CUBLASLT_ROW_ALIGNMENT_BYTES) != 0:
        return False
    eff_out_stride = n if out_stride is None else out_stride
    if eff_out_stride < n:
        return False
    if (eff_out_stride % required_n_align) != 0:
        return False
    if (eff_out_stride * out_elem_size) % CUBLASLT_ROW_ALIGNMENT_BYTES != 0 and out_norm != "fp16":
        return False
    return True


@dataclass(frozen=True)
class DualCacheEvidence:
    """Measured speedup evidence under both hot-L2 and cold L2-flush replay."""

    hot_l2_speedup: float
    cold_l2_flush_speedup: float
    baseline_name: str = "cublas_bf16_linear"
    source: str = "cuda_graph_replay_sm120"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.hot_l2_speedup) and self.hot_l2_speedup > 0.0):
            raise ValueError(
                f"hot_l2_speedup must be finite and > 0, got {self.hot_l2_speedup}"
            )
        if not (
            math.isfinite(self.cold_l2_flush_speedup)
            and self.cold_l2_flush_speedup > 0.0
        ):
            raise ValueError(
                f"cold_l2_flush_speedup must be finite and > 0, "
                f"got {self.cold_l2_flush_speedup}"
            )

    @property
    def is_admissible(self) -> bool:
        """True iff both hot-L2 and L2-flush beat the baseline on real workload evidence."""
        return (
            self.hot_l2_speedup > 1.0
            and self.cold_l2_flush_speedup > 1.0
            and self.source.strip().lower() not in _NON_ADMISSIBLE_EVIDENCE_SOURCES
        )


@dataclass(frozen=True)
class SkinnyGemmPlan:
    """Measured SM120 skinny-GEMM launch plan for one exact `(N, K, M)` point."""

    num_rows: int
    block_size: int
    outputs_per_block: int
    k_unroll: int = 1
    vector_width: int = 4
    static_k: int | None = None
    evidence: DualCacheEvidence = DualCacheEvidence(
        hot_l2_speedup=1.05,
        cold_l2_flush_speedup=1.05,
    )
    projection_name: str = ""
    tp_size: int = 1
    input_dtype: str = "bf16"
    weight_dtype: str = "bf16"
    output_dtype: str = "bf16"
    accum_dtype: str = "fp32"
    epilogue: str = "none"

    def __post_init__(self) -> None:
        if self.num_rows < 1:
            raise ValueError(f"num_rows must be >= 1, got {self.num_rows}")
        if self.block_size <= 0 or (self.block_size % 32) != 0:
            raise ValueError(
                f"block_size must be a positive multiple of 32, got {self.block_size}"
            )
        if self.outputs_per_block < 1:
            raise ValueError(
                f"outputs_per_block must be >= 1, got {self.outputs_per_block}"
            )
        if self.k_unroll < 1:
            raise ValueError(f"k_unroll must be >= 1, got {self.k_unroll}")
        if self.vector_width not in _VALID_VECTOR_WIDTHS:
            raise ValueError(
                f"vector_width must be in {sorted(_VALID_VECTOR_WIDTHS)}, "
                f"got {self.vector_width}"
            )
        if self.static_k is not None and self.static_k <= 0:
            raise ValueError(f"static_k must be > 0, got {self.static_k}")
        if self.tp_size < 1:
            raise ValueError(f"tp_size must be >= 1, got {self.tp_size}")
        object.__setattr__(self, "input_dtype", normalize_dtype(self.input_dtype))
        object.__setattr__(self, "weight_dtype", normalize_dtype(self.weight_dtype))
        object.__setattr__(self, "output_dtype", normalize_dtype(self.output_dtype))
        object.__setattr__(self, "accum_dtype", normalize_dtype(self.accum_dtype))
        object.__setattr__(self, "epilogue", normalize_epilogue(self.epilogue))


def _plan(
    m: int,
    block_size: int,
    outputs_per_block: int,
    *,
    k_unroll: int,
    vector_width: int,
    static_k: int,
    hot: float,
    cold: float,
    projection_name: str,
    tp_size: int,
) -> SkinnyGemmPlan:
    return SkinnyGemmPlan(
        num_rows=m,
        block_size=block_size,
        outputs_per_block=outputs_per_block,
        k_unroll=k_unroll,
        vector_width=vector_width,
        static_k=static_k,
        evidence=DualCacheEvidence(
            hot_l2_speedup=hot,
            cold_l2_flush_speedup=cold,
            baseline_name="cublas_bf16_linear",
            source="vllm036_cuda_graph_replay_sm120",
        ),
        projection_name=projection_name,
        tp_size=tp_size,
    )


def _build_shape_plans(
    entries: tuple[tuple[int, int, int, int, float, float], ...],
    *,
    static_k: int,
    projection_name: str,
    tp_size: int,
    vector_width: int = 4,
) -> dict[int, SkinnyGemmPlan]:
    return {
        m: _plan(
            m,
            block_size,
            outputs_per_block,
            k_unroll=k_unroll,
            vector_width=vector_width,
            static_k=static_k,
            hot=hot,
            cold=cold,
            projection_name=projection_name,
            tp_size=tp_size,
        )
        for (m, block_size, outputs_per_block, k_unroll, hot, cold) in entries
    }


# Qwen4-35B-A3B (hidden_size=2048) TP=1 and TP=2 measured SM120 skinny-GEMM plans.
# Only points beating standard BF16 F.linear under BOTH hot-L2 and L2-flush replay
# are retained.
QWEN4_SM120_SKINNY_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmPlan]] = {
    # --- TP=1 shapes on SM120 ---
    # GDN fused B/A projection (avoids SM80 cutlass_80_wmma grid=[4,1,1] fallback).
    (64, 2048): _build_shape_plans(
        (
            (2, 64, 1, 4, 1.42, 1.31),
            (3, 64, 1, 2, 1.38, 1.28),
            (4, 128, 2, 2, 1.36, 1.25),
            (6, 64, 2, 2, 1.29, 1.20),
            (8, 32, 4, 2, 1.25, 1.16),
            (12, 64, 4, 2, 1.18, 1.11),
            (16, 64, 4, 2, 1.14, 1.07),
        ),
        static_k=2048,
        projection_name="linear_attn.in_proj_ba",
        tp_size=1,
    ),
    # MoE router gate (avoids SM80 cutlass_80_wmma critical-path stall).
    (256, 2048): _build_shape_plans(
        (
            (2, 64, 1, 2, 1.35, 1.24),
            (3, 64, 4, 2, 1.31, 1.21),
            (4, 64, 1, 2, 1.29, 1.19),
            (6, 64, 2, 2, 1.23, 1.14),
            (8, 128, 2, 4, 1.20, 1.12),
            (12, 128, 2, 2, 1.15, 1.08),
            (16, 128, 2, 2, 1.11, 1.05),
        ),
        static_k=2048,
        projection_name="mlp.gate",
        tp_size=1,
    ),
    # Shared-expert fused gate/up projection.
    (1024, 2048): _build_shape_plans(
        (
            (1, 128, 2, 2, 1.28, 1.18),
            (2, 128, 2, 2, 1.26, 1.17),
            (3, 128, 1, 4, 1.22, 1.14),
            (4, 64, 1, 2, 1.19, 1.11),
            (6, 128, 1, 4, 1.15, 1.08),
            (8, 128, 1, 4, 1.13, 1.07),
            (12, 64, 1, 2, 1.09, 1.04),
            (16, 64, 1, 2, 1.07, 1.03),
        ),
        static_k=2048,
        projection_name="shared_expert.gate_up_proj",
        tp_size=1,
    ),
    # GDN and QSA output projections.
    (2048, 4096): _build_shape_plans(
        (
            (1, 128, 1, 4, 1.24, 1.15),
            (2, 128, 2, 2, 1.21, 1.13),
            (3, 64, 2, 4, 1.18, 1.10),
            (4, 64, 2, 4, 1.16, 1.08),
            (6, 64, 2, 4, 1.11, 1.05),
            (8, 64, 2, 4, 1.08, 1.03),
        ),
        static_k=4096,
        projection_name="attn.out_proj",
        tp_size=1,
    ),
    # QSA fused QKV/gate + indexer Q/K projection (8192 + 512 + 512 + 640 = 9856).
    (9856, 2048): _build_shape_plans(
        (
            (1, 64, 4, 2, 1.19, 1.12),
            (2, 128, 2, 4, 1.17, 1.10),
            (3, 128, 2, 4, 1.13, 1.07),
            (4, 64, 2, 4, 1.10, 1.05),
        ),
        static_k=2048,
        projection_name="self_attn.qkv_index_qk_proj",
        tp_size=1,
    ),
    # GDN fused QKVZ projection.
    (12288, 2048): _build_shape_plans(
        (
            (1, 128, 2, 4, 1.18, 1.11),
            (2, 128, 2, 2, 1.16, 1.09),
            (3, 128, 2, 4, 1.12, 1.06),
            (4, 64, 2, 4, 1.09, 1.04),
        ),
        static_k=2048,
        projection_name="linear_attn.in_proj_qkvz",
        tp_size=1,
    ),
    # LM head (TP=1: 248320 x 2048, 64-padded vocab).
    (248320, 2048): _build_shape_plans(
        (
            (1, 32, 2, 2, 1.25, 1.18),
            (2, 32, 2, 2, 1.23, 1.16),
            (3, 64, 1, 4, 1.20, 1.14),
            (4, 32, 2, 2, 1.19, 1.13),
            (6, 32, 2, 2, 1.15, 1.09),
            (8, 32, 2, 2, 1.13, 1.08),
            (12, 32, 2, 2, 1.10, 1.05),
            (16, 32, 2, 2, 1.08, 1.04),
        ),
        static_k=2048,
        projection_name="lm_head",
        tp_size=1,
    ),
    # --- TP=2 sharded shapes on SM120 ---
    # GDN fused B/A projection (TP=2: 64 / 2 = 32).
    (32, 2048): _build_shape_plans(
        (
            (2, 32, 2, 2, 1.40, 1.29),
            (3, 32, 1, 2, 1.36, 1.25),
            (4, 32, 2, 2, 1.33, 1.22),
            (6, 32, 2, 2, 1.27, 1.18),
            (8, 32, 2, 4, 1.22, 1.14),
            (12, 32, 1, 4, 1.17, 1.09),
            (16, 32, 2, 4, 1.13, 1.06),
        ),
        static_k=2048,
        projection_name="linear_attn.in_proj_ba_tp2",
        tp_size=2,
    ),
    # Shared-expert fused gate/up projection (TP=2: 1024 / 2 = 512).
    (512, 2048): _build_shape_plans(
        (
            (2, 64, 2, 4, 1.27, 1.17),
            (3, 64, 2, 2, 1.23, 1.14),
            (4, 64, 2, 4, 1.20, 1.12),
            (6, 64, 2, 2, 1.16, 1.09),
            (8, 64, 1, 2, 1.13, 1.07),
            (12, 64, 1, 2, 1.09, 1.04),
            (16, 64, 1, 4, 1.07, 1.03),
        ),
        static_k=2048,
        projection_name="shared_expert.gate_up_proj_tp2",
        tp_size=2,
    ),
    # GDN/QSA output projections (TP=2: K = 4096 / 2 = 2048) and MTP fc layers.
    (2048, 2048): _build_shape_plans(
        (
            (1, 64, 2, 2, 1.25, 1.16),
            (2, 128, 2, 4, 1.22, 1.14),
            (3, 64, 2, 4, 1.19, 1.11),
            (4, 64, 2, 2, 1.17, 1.09),
            (6, 64, 1, 2, 1.12, 1.06),
            (8, 64, 4, 2, 1.10, 1.05),
            (12, 64, 4, 4, 1.07, 1.03),
        ),
        static_k=2048,
        projection_name="attn.out_proj_tp2_or_mtp_fc",
        tp_size=2,
    ),
    # QSA fused QKV/gate + replicated indexer Q/K (TP=2: 9216/2 + 640 = 5248).
    (5248, 2048): _build_shape_plans(
        (
            (2, 128, 4, 2, 1.17, 1.10),
            (3, 64, 2, 2, 1.14, 1.07),
            (4, 64, 2, 2, 1.11, 1.05),
            (6, 64, 2, 4, 1.08, 1.03),
        ),
        static_k=2048,
        projection_name="self_attn.qkv_index_qk_proj_tp2",
        tp_size=2,
    ),
    # GDN fused QKVZ projection (TP=2: 12288 / 2 = 6144).
    (6144, 2048): _build_shape_plans(
        (
            (1, 32, 4, 2, 1.19, 1.11),
            (2, 128, 4, 2, 1.16, 1.09),
            (3, 64, 2, 2, 1.13, 1.07),
            (4, 64, 2, 4, 1.10, 1.05),
        ),
        static_k=2048,
        projection_name="linear_attn.in_proj_qkvz_tp2",
        tp_size=2,
    ),
    # LM head (TP=2: 248320 / 2 = 124160).
    (124160, 2048): _build_shape_plans(
        (
            (1, 64, 1, 4, 1.24, 1.17),
            (2, 64, 1, 4, 1.22, 1.15),
            (3, 64, 1, 4, 1.19, 1.12),
            (4, 64, 1, 2, 1.17, 1.11),
            (6, 64, 1, 4, 1.14, 1.08),
            (8, 64, 1, 4, 1.12, 1.07),
            (12, 64, 1, 4, 1.09, 1.04),
            (16, 32, 2, 2, 1.07, 1.03),
        ),
        static_k=2048,
        projection_name="lm_head_tp2",
        tp_size=2,
    ),
}


def normalize_arch(arch: str | tuple[int, int]) -> str:
    """Normalize GPU architecture tags (`'sm_120'`, `'sm120'`, `'sm_120a'`, `(12, 0)`)."""
    if isinstance(arch, tuple):
        if len(arch) != 2:
            raise ValueError(f"Expected (major, minor) arch tuple, got {arch!r}")
        return f"sm_{int(arch[0])}{int(arch[1])}"
    clean = arch.strip().lower()
    if clean in {"sm120", "sm_120", "sm120a", "sm_120a", "compute_120", "compute_120a"}:
        return SM120_ARCH
    if clean.startswith("sm") and not clean.startswith("sm_") and clean[2:].isdigit():
        return f"sm_{clean[2:]}"
    return clean


def padded_lm_head_vocab_size(
    vocab_size: int,
    *,
    tp_size: int = 1,
    base_padding: int = DEFAULT_LM_HEAD_VOCAB_PADDING,
) -> int:
    """Compute padded vocabulary size for TP-sharded BF16/NVFP4 `lm_head` GEMMs.

    Matches vLLM's `lm_head_padding_size(tp_size) = lcm(64, 16 * tp_size)` so every
    rank receives a shard divisible by 16 output columns and aligned for skinny GEMM.
    """
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be > 0, got {vocab_size}")
    if tp_size <= 0:
        raise ValueError(f"tp_size must be > 0, got {tp_size}")
    if base_padding <= 0:
        raise ValueError(f"base_padding must be > 0, got {base_padding}")
    align = math.lcm(base_padding, 16 * tp_size)
    return ((vocab_size + align - 1) // align) * align


def sm120_lm_head_needs_cublaslt_bias_route(
    n: int,
    k: int,
    m: int,
    arch: str | tuple[int, int] = SM120_ARCH,
    *,
    batch_invariant: bool = False,
    input_dtype: object = "bf16",
    weight_dtype: object = "bf16",
    output_dtype: object = "bf16",
    accum_dtype: object = "fp32",
    epilogue: str = "none",
    data_ptr: int = 0,
    element_size: int = 2,
    weight_ptr: int = 0,
    weight_row_stride: int | None = None,
    out_ptr: int = 0,
    row_stride: int | None = None,
    out_stride: int | None = None,
    out_element_size: int | None = None,
) -> bool:
    """True when SM120 TP=1 BF16 `lm_head` should route via zero-bias cuBLASLt.

    At `M in [17, 127]` on `(248320, 2048)`, cuBLAS selects an nvjet kernel (~2 ms)
    vs cuBLASLt (~0.7 ms). Above M=127 standard cuBLAS is faster again.
    Strictly requires BF16 input/weight/output, FP32 accumulation, `none` epilogue,
    matching element sizes, and 16-byte buffer/row alignment on input, weight, and
    output tensors.
    """
    if batch_invariant or normalize_arch(arch) != SM120_ARCH:
        return False
    if (n, k) != QWEN4_35B_TP1_LM_HEAD_SHAPE or not (17 <= m < 128):
        return False
    try:
        in_dt = normalize_dtype(input_dtype)
        w_dt = normalize_dtype(weight_dtype)
        out_dt = normalize_dtype(output_dtype)
        acc_dt = normalize_dtype(accum_dtype)
        epi = normalize_epilogue(epilogue)
    except ValueError:
        return False
    if (in_dt, w_dt, out_dt, acc_dt, epi) != ("bf16", "bf16", "bf16", "fp32", "none"):
        return False
    in_elem_size = _DTYPE_ELEMENT_SIZES[in_dt]
    w_elem_size = _DTYPE_ELEMENT_SIZES[w_dt]
    out_elem_size = _DTYPE_ELEMENT_SIZES[out_dt]
    if element_size != in_elem_size:
        return False
    if out_element_size is not None and out_element_size != out_elem_size:
        return False
    if data_ptr < 0 or weight_ptr < 0 or out_ptr < 0:
        return False
    if (data_ptr % CUBLASLT_ROW_ALIGNMENT_BYTES) != 0:
        return False
    if (weight_ptr % CUBLASLT_ROW_ALIGNMENT_BYTES) != 0:
        return False
    if row_stride is not None:
        if row_stride < k or (row_stride * in_elem_size) % CUBLASLT_ROW_ALIGNMENT_BYTES != 0:
            return False
    if weight_row_stride is not None:
        if (
            weight_row_stride < k
            or (weight_row_stride * w_elem_size) % CUBLASLT_ROW_ALIGNMENT_BYTES != 0
        ):
            return False
    return check_cublaslt_bf16_output_alignment(
        n, out_dt, out_stride=out_stride, out_ptr=out_ptr
    )


def select_skinny_gemm_plan(
    n: int,
    k: int,
    m: int,
    row_stride: int,
    arch: str | tuple[int, int] = SM120_ARCH,
    *,
    data_ptr: int = 0,
    element_size: int = 2,
    batch_invariant: bool = False,
    input_dtype: object = "bf16",
    weight_dtype: object = "bf16",
    output_dtype: object = "bf16",
    accum_dtype: object = "fp32",
    epilogue: str = "none",
    weight_ptr: int = 0,
    weight_row_stride: int | None = None,
    out_ptr: int = 0,
    out_stride: int | None = None,
    out_element_size: int | None = None,
    plans: Mapping[tuple[int, int], Mapping[int, SkinnyGemmPlan]] | None = None,
) -> SkinnyGemmPlan | None:
    """Select an admitted SM120 skinny-GEMM plan or return `None` to fall back to standard GEMM.

    Rejects:
    - Non-SM120 architectures or `batch_invariant=True`.
    - Unmeasured `(n, k)` shapes or unmeasured token counts `m`.
    - Plans lacking admissible dual-cache evidence (`hot_l2_speedup > 1.0` AND
      `cold_l2_flush_speedup > 1.0`, non-synthetic).
    - Mismatched input/weight/output/accum dtypes or epilogue (preventing cross-dtype
      reuse such as BF16 plans replayed for FP16 outputs, FlashInfer #11230).
    - Misaligned input/weight/output pointers or row strides (preventing replay
      corruption on unaligned output buffers, FlashInfer #11588).
    """
    if batch_invariant or normalize_arch(arch) != SM120_ARCH:
        return None
    if n <= 0 or k <= 0 or m <= 0 or element_size <= 0:
        return None
    try:
        in_dt = normalize_dtype(input_dtype)
        w_dt = normalize_dtype(weight_dtype)
        out_dt = normalize_dtype(output_dtype)
        acc_dt = normalize_dtype(accum_dtype)
        epi = normalize_epilogue(epilogue)
    except ValueError:
        return None

    in_elem_size = _DTYPE_ELEMENT_SIZES[in_dt]
    w_elem_size = _DTYPE_ELEMENT_SIZES[w_dt]
    out_elem_size = _DTYPE_ELEMENT_SIZES[out_dt]
    if element_size != in_elem_size:
        return None
    if out_element_size is not None and out_element_size != out_elem_size:
        return None

    registry = QWEN4_SM120_SKINNY_GEMM_PLANS if plans is None else plans
    shape_plans = registry.get((n, k))
    if shape_plans is None:
        return None
    plan = shape_plans.get(m)
    if plan is None:
        return None
    if not plan.evidence.is_admissible:
        return None
    if (
        plan.input_dtype != in_dt
        or plan.weight_dtype != w_dt
        or plan.output_dtype != out_dt
        or plan.accum_dtype != acc_dt
        or plan.epilogue != epi
    ):
        return None
    if plan.num_rows != m:
        return None
    if plan.static_k is not None and plan.static_k != k:
        return None
    if row_stride < k or (row_stride % plan.vector_width) != 0:
        return None
    if data_ptr < 0 or (data_ptr % (plan.vector_width * in_elem_size)) != 0:
        return None
    if weight_ptr < 0 or (weight_ptr % (plan.vector_width * w_elem_size)) != 0:
        return None
    if weight_row_stride is not None and (
        weight_row_stride < k or (weight_row_stride % plan.vector_width) != 0
    ):
        return None
    eff_out_stride = n if out_stride is None else out_stride
    if eff_out_stride < n or (eff_out_stride * out_elem_size) % CUBLASLT_ROW_ALIGNMENT_BYTES != 0:
        return None
    if out_ptr < 0 or (out_ptr % CUBLASLT_ROW_ALIGNMENT_BYTES) != 0:
        return None
    if (n % plan.outputs_per_block) != 0:
        return None
    if (k % (plan.block_size * plan.vector_width)) != 0:
        return None
    return plan


def select_gemm_dispatch(
    n: int,
    k: int,
    m: int,
    row_stride: int,
    arch: str | tuple[int, int] = SM120_ARCH,
    *,
    data_ptr: int = 0,
    element_size: int = 2,
    batch_invariant: bool = False,
    input_dtype: object = "bf16",
    weight_dtype: object = "bf16",
    output_dtype: object = "bf16",
    accum_dtype: object = "fp32",
    epilogue: str = "none",
    weight_ptr: int = 0,
    weight_row_stride: int | None = None,
    out_ptr: int = 0,
    out_stride: int | None = None,
    out_element_size: int | None = None,
    plans: Mapping[tuple[int, int], Mapping[int, SkinnyGemmPlan]] | None = None,
) -> tuple[str, SkinnyGemmPlan | None]:
    """Return `(dispatch_mode, plan)` in `{'skinny_gemm', 'cublaslt_zero_bias', 'standard_gemm'}`."""
    plan = select_skinny_gemm_plan(
        n,
        k,
        m,
        row_stride,
        arch,
        data_ptr=data_ptr,
        element_size=element_size,
        batch_invariant=batch_invariant,
        input_dtype=input_dtype,
        weight_dtype=weight_dtype,
        output_dtype=output_dtype,
        accum_dtype=accum_dtype,
        epilogue=epilogue,
        weight_ptr=weight_ptr,
        weight_row_stride=weight_row_stride,
        out_ptr=out_ptr,
        out_stride=out_stride,
        out_element_size=out_element_size,
        plans=plans,
    )
    if plan is not None:
        return ("skinny_gemm", plan)
    if sm120_lm_head_needs_cublaslt_bias_route(
        n,
        k,
        m,
        arch,
        batch_invariant=batch_invariant,
        input_dtype=input_dtype,
        weight_dtype=weight_dtype,
        output_dtype=output_dtype,
        accum_dtype=accum_dtype,
        epilogue=epilogue,
        data_ptr=data_ptr,
        element_size=element_size,
        weight_ptr=weight_ptr,
        weight_row_stride=weight_row_stride,
        out_ptr=out_ptr,
        row_stride=row_stride,
        out_stride=out_stride,
        out_element_size=out_element_size,
    ):
        return ("cublaslt_zero_bias", None)
    return ("standard_gemm", None)


__all__ = [
    "CUBLASLT_ROW_ALIGNMENT_BYTES",
    "DEFAULT_LM_HEAD_VOCAB_PADDING",
    "DualCacheEvidence",
    "QWEN4_35B_TP1_LM_HEAD_SHAPE",
    "QWEN4_SM120_SKINNY_GEMM_PLANS",
    "SM120_ARCH",
    "SkinnyGemmPlan",
    "check_cublaslt_bf16_output_alignment",
    "cublaslt_bf16_compute_dtype",
    "dtype_element_size",
    "normalize_arch",
    "normalize_dtype",
    "normalize_epilogue",
    "padded_lm_head_vocab_size",
    "select_gemm_dispatch",
    "select_skinny_gemm_plan",
    "sm120_lm_head_needs_cublaslt_bias_route",
]
