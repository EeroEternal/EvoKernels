"""Synthetic correctness smoke test for the offline SM120 runtime."""

import torch

from evokernels import FlashInferMXFP8


def check_migrated_operators() -> None:
    from evokernels.sm120.norm_quant import rmsnorm_quantize_mxfp8_group32
    from evokernels.sm120.nvfp4_attn_preprocess import (
        legacy_reference_quantize_qkv_sm120,
        quantize_nvfp4_qkv_sm120,
    )

    x = torch.randint(2, (7, 96), device="cuda").bfloat16().mul_(2).sub_(1)
    weight = torch.ones(96, device="cuda", dtype=x.dtype)
    values, scales = rmsnorm_quantize_mxfp8_group32(x, weight, eps=1e-6)
    torch.testing.assert_close(scales, torch.full_like(scales, 119), atol=0, rtol=0)
    torch.testing.assert_close(values.float(), x.float() * 256, atol=0, rtol=0)
    print("Triton RMSNorm and MXFP8 quantization passed")

    for dtype in (torch.float16, torch.bfloat16):
        q = torch.randn(1, 4, 193, 128, device="cuda", dtype=dtype)
        k = torch.randn(1, 2, 321, 128, device="cuda", dtype=dtype)
        v = torch.randn_like(k)
        for block in (True, False):
            expected = legacy_reference_quantize_qkv_sm120(
                q, k, v, per_block_mean=block
            )
            actual = quantize_nvfp4_qkv_sm120(q, k, v, per_block_mean=block)
            for i in (1, 2, 4, 5):
                torch.testing.assert_close(
                    actual[i].view(torch.uint8),
                    expected[i].view(torch.uint8),
                    atol=0,
                    rtol=0,
                )
            torch.testing.assert_close(actual[6], expected[6], atol=1e-3, rtol=1e-4)
    print("CUDA NVFP4 K/V packing, K/V scales and QK correction passed")


def main() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("Requires an SM120 GPU")
    backend = FlashInferMXFP8()
    torch.manual_seed(42)
    check_migrated_operators()
    for m, n, k in [(128, 256, 512), (256, 128, 1024)]:

        def signs(rows: int) -> torch.Tensor:
            return torch.randint(2, (rows, k), device="cuda").bfloat16().mul_(2).sub_(1)

        x, w = signs(m), signs(n)
        xq, xs = backend.quantize(x)
        wq, ws = backend.quantize(w)
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        result = backend.linear_from_quant(xq, xs, wq, ws, out=out)
        if result.data_ptr() != out.data_ptr():
            raise RuntimeError("Backend ignored the output buffer")
        torch.testing.assert_close(
            result, (x.float() @ w.float().T).bfloat16(), rtol=0, atol=0
        )
        print(f"SM120 signed-unit input parity passed for M={m}, N={n}, K={k}")


if __name__ == "__main__":
    main()
