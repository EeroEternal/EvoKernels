"""Verify full-chain HC mix (down GEMV/Split-K, SiLU, inject, and fused up) on SM120."""

import torch
from evokernels.sm120.qwen4_ops import (
    _hc_down_silu_split_kernel,
    _hc_up_gate_mean_kernel,
    hc_mix_from_normed,
    qwen4_projection,
)


def _reference_hc_mix(
    h: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    *,
    inject: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Independent BF16 reference using cuBLAS matmuls and unfused Triton epilogues."""
    rows = h.shape[0]
    ref_di = torch.matmul(h, down.t())
    ref_low = torch.empty((rows, 256), device=h.device, dtype=torch.bfloat16)
    ref_inj = torch.empty((rows, 4), device=h.device, dtype=torch.bfloat16) if inject else None
    dummy_inj = ref_low if ref_inj is None else ref_inj
    _hc_down_silu_split_kernel[(rows,)](
        ref_di,
        ref_low,
        dummy_inj,
        ref_di.stride(0),
        ref_low.stride(0),
        dummy_inj.stride(0),
        HAS_INJECT=inject,
        HC_LOWRANK=256,
        BLOCK_LR=256,
        num_warps=4,
    )
    ref_up = torch.matmul(ref_low, up.t())
    ref_out = torch.empty((rows, 2048), device=h.device, dtype=torch.bfloat16)
    _hc_up_gate_mean_kernel[(rows, 4)](
        ref_up, h, ref_out, ref_up.stride(0), h.stride(0), ref_out.stride(0), HIDDEN=2048, num_warps=4
    )
    return ref_low, ref_inj, ref_out


def check_exact_dyadic(rows: int, inject: bool) -> None:
    """Order-independent exact dyadic inputs verify full down->silu->split->up chain bitwise."""
    h = torch.zeros((rows, 8192), device="cuda", dtype=torch.bfloat16)
    down = torch.zeros((260 if inject else 256, 8192), device="cuda", dtype=torch.bfloat16)
    up = torch.zeros((8192, 256), device="cuda", dtype=torch.bfloat16)

    # Touch all 8 Split-K chunks (k = chunk*1024 + offset) with exact powers of two so FP32
    # accumulation is mathematically exact regardless of reduction order.
    for chunk in range(8):
        col = chunk * 1024 + (chunk * 17)
        h[:, col] = torch.tensor(
            [((r + chunk) % 4 - 1.5) * 0.5 for r in range(rows)],
            device="cuda",
            dtype=torch.bfloat16,
        )
        down[:, col] = torch.tensor(
            [((n + chunk) % 4 - 1.5) * 0.25 for n in range(down.shape[0])],
            device="cuda",
            dtype=torch.bfloat16,
        )
    for k in (0, 63, 128, 191, 255):
        up[:, k] = torch.tensor(
            [((n + k) % 4 - 1.5) * 0.25 for n in range(8192)],
            device="cuda",
            dtype=torch.bfloat16,
        )

    di = torch.full((rows, 260), float("nan"), device="cuda", dtype=torch.bfloat16)
    low = torch.full((rows, 256), float("nan"), device="cuda", dtype=torch.bfloat16)
    scratch = torch.full((rows, 8192), float("nan"), device="cuda", dtype=torch.bfloat16)
    inj = torch.full((rows, 4), float("nan"), device="cuda", dtype=torch.bfloat16) if inject else None
    result = torch.full((rows, 2048), float("nan"), device="cuda", dtype=torch.bfloat16)

    hc_mix_from_normed(
        h,
        down,
        up,
        down_inj_buf=di,
        low_buf=low,
        up_buf=scratch,
        mixed_out=result,
        inj_out=inj,
    )
    ref_low, ref_inj, ref_out = _reference_hc_mix(h, down, up, inject=inject)
    assert torch.equal(ref_low.view(torch.int16), low.view(torch.int16)), (
        f"exact dyadic down/silu mismatch at rows={rows} inject={inject}"
    )
    if inject:
        assert inj is not None and ref_inj is not None
        assert torch.equal(ref_inj.view(torch.int16), inj.view(torch.int16)), (
            f"exact dyadic inject mismatch at rows={rows}"
        )
        assert torch.equal(inj.view(torch.int16), di[:, 256:].view(torch.int16))
    assert torch.equal(ref_out.view(torch.int16), result.view(torch.int16)), (
        f"exact dyadic full-chain mismatch at rows={rows} inject={inject}"
    )


def check(rows: int, inject: bool, padded: bool = False) -> None:
    def rand(m: int, n: int) -> torch.Tensor:
        return torch.randn((m, n), device="cuda", dtype=torch.bfloat16)

    h = rand(rows, 8192)
    down = rand(260 if inject else 256, 8192)
    up = rand(8192, 256 + int(padded))[:, :256]
    di, low, scratch = rand(rows, 260), rand(rows, 256), rand(rows, 8192)
    inj = rand(rows, 4) if inject else None
    result, ref_up_stage = rand(rows, 2048), rand(rows, 2048)

    def run() -> None:
        hc_mix_from_normed(
            h,
            down,
            up,
            down_inj_buf=di,
            low_buf=low,
            up_buf=scratch,
            mixed_out=result,
            inj_out=inj,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        run()
    for i in range(32 if rows == 8 and not padded else 4):
        h.normal_()
        down.normal_(std=0.02)
        up.normal_(std=(0.0, 0.001, 0.1, 10.0)[i % 4])
        di.fill_(float("nan"))
        low.fill_(float("nan"))
        if inj is not None:
            inj.fill_(float("nan"))
        result.fill_(float("nan"))
        graph.replay()

        # 1. Independent full-chain BF16 reference (validates down GEMV/Split-K + SiLU + inject + up).
        up_std = (0.0, 0.001, 0.1, 10.0)[i % 4]
        ref_low, ref_inj, ref_full = _reference_hc_mix(h, down, up, inject=inject)
        torch.testing.assert_close(low, ref_low, rtol=2e-2, atol=2e-2)
        if inject:
            assert inj is not None and ref_inj is not None
            torch.testing.assert_close(inj, ref_inj, rtol=2e-2, atol=2e-2)
            assert torch.equal(inj.view(torch.int16), di[:, 256:].view(torch.int16))
        # At up_std=10.0, a 1-ULP BF16 down-projection rounding difference is amplified by
        # ~10*sqrt(256) before sigmoid; allow slightly wider tolerance on that stress scale only.
        out_tol = 6e-2 if up_std > 1.0 else 2e-2
        torch.testing.assert_close(result, ref_full, rtol=out_tol, atol=out_tol)

        # 2. Bitwise check on the fused up stage vs qwen4_projection + _hc_up_gate_mean_kernel.
        qwen4_projection(low, up, out=scratch)
        _hc_up_gate_mean_kernel[(rows, 4)](
            scratch, h, ref_up_stage, 8192, 8192, 2048, HIDDEN=2048, num_warps=4
        )
        assert torch.equal(ref_up_stage.view(torch.int16), result.view(torch.int16))


if __name__ == "__main__":
    torch.manual_seed(219)
    with torch.cuda.stream(torch.cuda.Stream()):
        for inject in (True, False):
            for rows in (1, 2, 3, 4, 7, 8, 9, 16, 32, 64):
                check_exact_dyadic(rows, inject)
                check(rows, inject)
            check(8, inject, padded=True)
    print("HC mix independent full-chain and bitwise checks passed")
