# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Bounded Persistent Monokernel Startup Refusal & Runtime Dispatch Contract.

Mirrors vLLM 0.36's `vllm/models/qwen4_exp/amd/specialized_decode/README.md` and
`runtime.py` contract, generalized for EvoKernels SM120 / multi-backend deployments:
1. `MonokernelSpec`: declares hard compile-time geometry and capability bounds
   (`max_rows`, `supported_arch`, `max_draft_tokens`, `max_model_len`,
   `allowed_quant_modes`, `disallowed_features`, `min_compute_units`, etc.).
2. `unsupported_reasons(deployment, spec) -> list[str]`: exhaustively validates a
   deployment at startup and lists EVERY incompatibility without short-circuiting.
3. `should_use_monokernel(num_rows, is_pure_decode_or_verify, is_full_graph, ...)`:
   bounded per-step dispatch gate that falls back cleanly to stock forward for
   prefill, mixed steps, piecewise graphs, or wider batches above `max_rows`
   (e.g. >16 rows in split mode or >20 rows in full mode).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


def _norm_arch(arch: str) -> str:
    clean = arch.strip().lower()
    if clean in {"sm120", "sm_120", "sm120a", "sm_120a"}:
        return "sm_120"
    if clean.startswith("sm") and not clean.startswith("sm_") and clean[2:].isdigit():
        return f"sm_{clean[2:]}"
    return clean


@dataclass(frozen=True)
class MonokernelSpec:
    """Hard capability envelope for a persistent specialized-decode monokernel."""

    name: str
    max_rows: int
    supported_arch: str
    max_draft_tokens: int
    max_model_len: int
    allowed_quant_modes: frozenset[str]
    disallowed_features: frozenset[str]
    min_compute_units: int = 1
    allowed_spec_methods: frozenset[str] = frozenset({"mtp"})
    allowed_dtypes: frozenset[str] = frozenset({"bfloat16"})
    require_mtp: bool = False
    required_kv_cache_dtypes: frozenset[str] = frozenset()
    required_model_shapes: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if self.max_rows <= 0:
            raise ValueError(f"max_rows must be > 0, got {self.max_rows}")
        if self.max_draft_tokens < 0:
            raise ValueError(
                f"max_draft_tokens must be >= 0, got {self.max_draft_tokens}"
            )
        if self.max_model_len <= 0:
            raise ValueError(f"max_model_len must be > 0, got {self.max_model_len}")
        if self.min_compute_units <= 0:
            raise ValueError(
                f"min_compute_units must be > 0, got {self.min_compute_units}"
            )


@dataclass(frozen=True)
class MonokernelDeployment:
    """Startup deployment configuration checked against a `MonokernelSpec`."""

    arch: str
    compute_units: int
    tp_size: int = 1
    pp_size: int = 1
    dp_size: int = 1
    enable_expert_parallel: bool = False
    use_sequence_parallel_hc: bool = False
    use_replayssm: bool = False
    spec_method: str | None = None
    num_speculative_tokens: int = 0
    max_model_len: int = 32768
    quant_mode: str = "bf16"
    model_dtype: str = "bfloat16"
    kv_cache_dtype: str = "bf16"
    enabled_features: frozenset[str] = frozenset()
    model_shapes: Mapping[str, int] = field(default_factory=dict)


QWEN4_35B_REQUIRED_SHAPES: tuple[tuple[str, int], ...] = (
    ("hidden_size", 2048),
    ("hc_count", 4),
    ("hc_lowrank", 256),
    ("linear_num_value_heads", 32),
    ("linear_num_key_heads", 16),
    ("linear_key_head_dim", 128),
    ("linear_value_head_dim", 128),
    ("linear_conv_kernel_dim", 4),
    ("num_experts", 256),
    ("num_experts_per_tok", 8),
    ("moe_intermediate_size", 512),
    ("shared_expert_intermediate_size", 512),
)

_DEFAULT_DISALLOWED_FEATURES: frozenset[str] = frozenset(
    {
        "replayssm",
        "expert_parallel",
        "sequence_parallel_hc",
        "lora",
        "piecewise_graph_only",
        "chunked_prefill_fused",
    }
)

QWEN4_35B_SM120_SPLIT_MONOKERNEL_SPEC = MonokernelSpec(
    name="qwen4_35b_sm120_split",
    max_rows=16,
    supported_arch="sm_120",
    max_draft_tokens=3,
    max_model_len=294912,
    allowed_quant_modes=frozenset({"bf16", "mxfp4", "nvfp4"}),
    disallowed_features=_DEFAULT_DISALLOWED_FEATURES,
    min_compute_units=128,
    allowed_spec_methods=frozenset({"mtp"}),
    allowed_dtypes=frozenset({"bfloat16"}),
    require_mtp=False,
    required_kv_cache_dtypes=frozenset(),
    required_model_shapes=QWEN4_35B_REQUIRED_SHAPES,
)

QWEN4_35B_SM120_FULL_MONOKERNEL_SPEC = MonokernelSpec(
    name="qwen4_35b_sm120_full",
    max_rows=20,
    supported_arch="sm_120",
    max_draft_tokens=3,
    max_model_len=294912,
    allowed_quant_modes=frozenset({"bf16", "mxfp4", "nvfp4"}),
    disallowed_features=_DEFAULT_DISALLOWED_FEATURES,
    min_compute_units=128,
    allowed_spec_methods=frozenset({"mtp"}),
    allowed_dtypes=frozenset({"bfloat16"}),
    require_mtp=True,
    required_kv_cache_dtypes=frozenset({"fp8", "nvfp4"}),
    required_model_shapes=QWEN4_35B_REQUIRED_SHAPES,
)

QWEN4_35B_GFX950_SPLIT_MONOKERNEL_SPEC = MonokernelSpec(
    name="qwen4_35b_gfx950_split",
    max_rows=16,
    supported_arch="gfx950",
    max_draft_tokens=3,
    max_model_len=294912,
    allowed_quant_modes=frozenset({"bf16", "mxfp4"}),
    disallowed_features=_DEFAULT_DISALLOWED_FEATURES,
    min_compute_units=256,
    allowed_spec_methods=frozenset({"mtp"}),
    allowed_dtypes=frozenset({"bfloat16"}),
    require_mtp=False,
    required_kv_cache_dtypes=frozenset(),
    required_model_shapes=QWEN4_35B_REQUIRED_SHAPES,
)


def unsupported_reasons(
    deployment: MonokernelDeployment,
    spec: MonokernelSpec = QWEN4_35B_SM120_SPLIT_MONOKERNEL_SPEC,
) -> list[str]:
    """Return every startup incompatibility preventing `deployment` from using `spec`.

    Empty list means the deployment is admissible. Never short-circuits so operators
    see every constraint violation in a single startup error.
    """
    reasons: list[str] = []

    got_arch = _norm_arch(deployment.arch)
    want_arch = _norm_arch(spec.supported_arch)
    if got_arch != want_arch:
        reasons.append(f"GPU arch {deployment.arch!r} ({spec.supported_arch} only)")

    if deployment.compute_units < spec.min_compute_units:
        reasons.append(
            f"{deployment.compute_units} compute units "
            f"(monokernel needs at least {spec.min_compute_units})"
        )

    for what, size in (
        ("tensor", deployment.tp_size),
        ("pipeline", deployment.pp_size),
        ("data", deployment.dp_size),
    ):
        if size != 1:
            reasons.append(f"{what} parallel size {size} (must be 1)")

    if deployment.enable_expert_parallel:
        reasons.append("expert parallelism is unsupported")
    if deployment.use_sequence_parallel_hc:
        reasons.append("sequence-parallel HC is unsupported")
    if deployment.use_replayssm:
        reasons.append("ReplaySSM is incompatible with persistent monokernel state layout")

    if deployment.spec_method is None:
        if spec.require_mtp:
            reasons.append("full monokernel mode requires MTP speculative decoding")
        elif deployment.num_speculative_tokens > 0:
            reasons.append(
                f"num_speculative_tokens={deployment.num_speculative_tokens} "
                "specified without a speculative method"
            )
    else:
        method = deployment.spec_method.strip().lower()
        if method not in spec.allowed_spec_methods:
            reasons.append(
                f"speculative method {deployment.spec_method!r} "
                f"(allowed: {sorted(spec.allowed_spec_methods)})"
            )
        if deployment.num_speculative_tokens < 0:
            reasons.append(
                f"negative num_speculative_tokens ({deployment.num_speculative_tokens})"
            )
        elif deployment.num_speculative_tokens > spec.max_draft_tokens:
            reasons.append(
                f"{deployment.num_speculative_tokens} draft tokens "
                f"(at most {spec.max_draft_tokens})"
            )

    if deployment.max_model_len > spec.max_model_len:
        reasons.append(
            f"max_model_len {deployment.max_model_len} exceeds limit {spec.max_model_len}"
        )

    quant_norm = deployment.quant_mode.strip().lower()
    if quant_norm not in spec.allowed_quant_modes:
        reasons.append(
            f"quant mode {deployment.quant_mode!r} "
            f"(allowed: {sorted(spec.allowed_quant_modes)})"
        )

    dtype_norm = deployment.model_dtype.strip().lower()
    if dtype_norm not in spec.allowed_dtypes:
        reasons.append(
            f"model dtype {deployment.model_dtype!r} "
            f"(allowed: {sorted(spec.allowed_dtypes)})"
        )

    if spec.required_kv_cache_dtypes:
        kv_norm = deployment.kv_cache_dtype.strip().lower()
        if kv_norm not in spec.required_kv_cache_dtypes:
            reasons.append(
                f"kv_cache_dtype {deployment.kv_cache_dtype!r} "
                f"(required one of: {sorted(spec.required_kv_cache_dtypes)})"
            )

    enabled_norm = {f.strip().lower() for f in deployment.enabled_features}
    forbidden_hit = sorted(enabled_norm & {f.lower() for f in spec.disallowed_features})
    for feat in forbidden_hit:
        reasons.append(f"disallowed feature enabled: {feat!r}")

    for shape_name, want_val in spec.required_model_shapes:
        got_val = deployment.model_shapes.get(shape_name)
        if got_val != want_val:
            reasons.append(
                f"model shape {shape_name}={got_val} (monokernel built for {want_val})"
            )

    return reasons


def assert_monokernel_supported(
    deployment: MonokernelDeployment,
    spec: MonokernelSpec = QWEN4_35B_SM120_SPLIT_MONOKERNEL_SPEC,
) -> None:
    """Fail fast at startup with every refusal reason if `deployment` violates `spec`."""
    reasons = unsupported_reasons(deployment, spec)
    if reasons:
        formatted = "; ".join(reasons)
        raise ValueError(
            f"Monokernel {spec.name!r} refused deployment ({len(reasons)} reasons): {formatted}"
        )


def should_use_monokernel(
    num_rows: int,
    is_pure_decode_or_verify: bool,
    is_full_graph: bool,
    *,
    spec: MonokernelSpec = QWEN4_35B_SM120_SPLIT_MONOKERNEL_SPEC,
    max_rows: int | None = None,
    allow_eager: bool = False,
) -> bool:
    """Decide whether a step should take the bounded monokernel or fall back to stock forward.

    Falls back cleanly (`False`) when:
    - `num_rows <= 0` or `num_rows > limit` (`max_rows` override or `spec.max_rows`, e.g. 16/20);
    - the step contains prefill or mixed prefill+decode (`not is_pure_decode_or_verify`);
    - the step runs under a piecewise graph (`not is_full_graph` unless `allow_eager=True`).
    """
    limit = spec.max_rows if max_rows is None else int(max_rows)
    if limit <= 0:
        raise ValueError(f"max_rows limit must be > 0, got {limit}")
    if num_rows <= 0 or num_rows > limit:
        return False
    if not is_pure_decode_or_verify:
        return False
    if not is_full_graph and not allow_eager:
        return False
    return True


__all__ = [
    "MonokernelDeployment",
    "MonokernelSpec",
    "QWEN4_35B_GFX950_SPLIT_MONOKERNEL_SPEC",
    "QWEN4_35B_REQUIRED_SHAPES",
    "QWEN4_35B_SM120_FULL_MONOKERNEL_SPEC",
    "QWEN4_35B_SM120_SPLIT_MONOKERNEL_SPEC",
    "assert_monokernel_supported",
    "should_use_monokernel",
    "unsupported_reasons",
]
