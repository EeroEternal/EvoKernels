"""FlashInfer MXFP8 linear operations with swizzled UE8M0 scales."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


class BackendUnavailable(RuntimeError):
    """A required backend module or operator is unavailable."""


def _operator(module: str, name: str):
    op = getattr(import_module(module), name, None)
    if not callable(op):
        raise BackendUnavailable(f"Missing callable {module}.{name}")
    return op


class FlashInferMXFP8:
    """Bind once at worker startup, before CUDA graph capture."""

    def __init__(self) -> None:
        try:
            torch = import_module("torch")
            self._bf16 = torch.bfloat16
            self._quantize = _operator("flashinfer.quantization", "mxfp8_quantize")
            self._gemm = _operator("flashinfer.gemm", "mm_mxfp8")
        except (ImportError, OSError, AttributeError) as exc:
            raise BackendUnavailable(f"Cannot load FlashInfer MXFP8 backend: {exc}") from exc

    def quantize(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Convert a BF16 [M, K] activation to E4M3 and swizzled scales."""
        if x.ndim != 2 or x.dtype != self._bf16:
            raise ValueError("expected a BF16 matrix")
        return self._quantize(x.contiguous(), is_sf_swizzled_layout=True)

    def linear_from_quant(
        self,
        x_fp8: Tensor,
        x_sf: Tensor,
        weight_fp8: Tensor,
        weight_sf: Tensor,
        *,
        out: Tensor | None = None,
    ) -> Tensor:
        """Apply [N, K] weights to [M, K] activations with swizzled scales."""
        if x_fp8.ndim != 2 or weight_fp8.ndim != 2 or x_fp8.shape[1] != weight_fp8.shape[1]:
            raise ValueError("expected [M, K] activations and [N, K] weights")
        if out is not None and (
            out.shape != (x_fp8.shape[0], weight_fp8.shape[0])
            or out.dtype != self._bf16
            or out.device != x_fp8.device
            or not out.is_contiguous()
        ):
            raise ValueError("out must be contiguous BF16 [M, N] on the activation device")
        return self._gemm(
            x_fp8, weight_fp8.T, x_sf, weight_sf, out_dtype=self._bf16, out=out
        )
