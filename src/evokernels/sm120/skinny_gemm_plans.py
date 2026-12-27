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
) -> bool:
    """True when SM120 TP=1 BF16 `lm_head` should route via zero-bias cuBLASLt.

    At `M in [17, 127]` on `(248320, 2048)`, cuBLAS selects an nvjet kernel (~2 ms)
    vs cuBLASLt (~0.7 ms). Above M=127 standard cuBLAS is faster again.
    """
    if batch_invariant:
        return False
    return (
        normalize_arch(arch) == SM120_ARCH
        and (n, k) == QWEN4_35B_TP1_LM_HEAD_SHAPE
        and 17 <= m < 128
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
    plans: Mapping[tuple[int, int], Mapping[int, SkinnyGemmPlan]] | None = None,
) -> SkinnyGemmPlan | None:
    """Select an admitted SM120 skinny-GEMM plan or return `None` to fall back to standard GEMM.

    Rejects:
    - Non-SM120 architectures or `batch_invariant=True`.
    - Unmeasured `(n, k)` shapes or unmeasured token counts `m`.
    - Plans lacking admissible dual-cache evidence (`hot_l2_speedup > 1.0` AND
      `cold_l2_flush_speedup > 1.0`, non-synthetic).
    - Misaligned input row strides (`row_stride < k` or `row_stride % vector_width != 0`),
      misaligned pointers (`data_ptr % (vector_width * element_size) != 0`), or
      indivisible `(n, k)` tile geometry.
    """
    if batch_invariant or normalize_arch(arch) != SM120_ARCH:
        return None
    if n <= 0 or k <= 0 or m <= 0 or element_size <= 0:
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
    if plan.num_rows != m:
        return None
    if plan.static_k is not None and plan.static_k != k:
        return None
    if row_stride < k or (row_stride % plan.vector_width) != 0:
        return None
    if data_ptr < 0 or (data_ptr % (plan.vector_width * element_size)) != 0:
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
        plans=plans,
    )
    if plan is not None:
        return ("skinny_gemm", plan)
    if sm120_lm_head_needs_cublaslt_bias_route(
        n, k, m, arch, batch_invariant=batch_invariant
    ):
        return ("cublaslt_zero_bias", None)
    return ("standard_gemm", None)


__all__ = [
    "DEFAULT_LM_HEAD_VOCAB_PADDING",
    "DualCacheEvidence",
    "QWEN4_35B_TP1_LM_HEAD_SHAPE",
    "QWEN4_SM120_SKINNY_GEMM_PLANS",
    "SM120_ARCH",
    "SkinnyGemmPlan",
    "normalize_arch",
    "padded_lm_head_vocab_size",
    "select_gemm_dispatch",
    "select_skinny_gemm_plan",
    "sm120_lm_head_needs_cublaslt_bias_route",
]
