# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Standalone SM120 GDN launch configuration."""

from __future__ import annotations

from collections.abc import Mapping
import os

VALID_QWEN_GDN_DECODE_MODES: tuple[str, ...] = (
    "auto",
    "cluster2",
    "split_2op",
    "split_3op",
)
VALID_QWEN_GDN_PREFILL_MODES: tuple[str, ...] = (
    "auto",
    "flashinfer",
    "triton_wy",
    "recurrent",
)


def _flag(name: str, *, default: bool, environ: Mapping[str, str]) -> bool:
    raw = environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def parse_qwen_fused_gdn_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Return whether ``EVOKERNELS_QWEN_ENABLE_FUSED_GDN`` is enabled (default ``True``)."""
    env = os.environ if environ is None else environ
    return _flag("EVOKERNELS_QWEN_ENABLE_FUSED_GDN", default=True, environ=env)


def parse_qwen_gdn_decode_mode(environ: Mapping[str, str] | None = None) -> str:
    """Parse and validate ``EVOKERNELS_QWEN_GDN_DECODE_MODE``."""
    env = os.environ if environ is None else environ
    mode_cfg = env.get("EVOKERNELS_QWEN_GDN_DECODE_MODE", "auto").strip() or "auto"
    if mode_cfg not in VALID_QWEN_GDN_DECODE_MODES:
        raise ValueError(
            f"Unsupported EVOKERNELS_QWEN_GDN_DECODE_MODE={mode_cfg!r}; "
            f"expected one of {VALID_QWEN_GDN_DECODE_MODES!r}"
        )
    return mode_cfg


def parse_qwen_gdn_prefill_mode(environ: Mapping[str, str] | None = None) -> str:
    """Parse and validate ``EVOKERNELS_QWEN_GDN_PREFILL_MODE``."""
    env = os.environ if environ is None else environ
    mode_cfg = env.get("EVOKERNELS_QWEN_GDN_PREFILL_MODE", "auto").strip() or "auto"
    if mode_cfg not in VALID_QWEN_GDN_PREFILL_MODES:
        raise ValueError(
            f"Unsupported EVOKERNELS_QWEN_GDN_PREFILL_MODE={mode_cfg!r}; "
            f"expected one of {VALID_QWEN_GDN_PREFILL_MODES!r}"
        )
    return mode_cfg
