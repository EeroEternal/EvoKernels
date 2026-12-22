"""Compare SM120 four-head GDN decode with the Triton fallback on GPU."""

import os
from unittest.mock import patch

import torch
from evokernels.sm120.qwen35_ops import linear_attn_decode_step


def check(seed, rows, active, sigmoid):
    torch.manual_seed(seed)
    bf = torch.bfloat16

    def rand(*shape, dtype=bf):
        return torch.randn(*shape, device="cuda", dtype=dtype)

    x = rand(rows, 1544) * 0.25
    w = rand(1024, 4) * 0.2
    a = torch.empty(4, device="cuda").uniform_(0.5, 4.0).log()
    bias = rand(4) * 0.3
    norm = rand(128, dtype=torch.float32) * 0.1 + 1.0
    slots = torch.arange(rows, device="cuda", dtype=torch.int32)
    pos = slots % 5
    conv = rand(rows + 2, 1024, 3) * 0.2
    state = rand(rows + 2, 4, 128, 128, dtype=torch.float32) * 0.1

    def run(mode):
        c, s = conv.clone(), state.clone()
        out = x.new_full((rows, 512), -99.0)
        with patch.dict(
            os.environ,
            {
                "EVOKERNELS_QWEN_ENABLE_FUSED_GDN": "0" if mode is None else "1",
                "EVOKERNELS_QWEN_GDN_DECODE_MODE": mode or "auto",
            },
        ):
            linear_attn_decode_step(
                x,
                c,
                w,
                a,
                bias,
                s,
                norm,
                pos,
                slots,
                qkv_conv_buf=x.new_empty((rows, 1024)),
                raw_out_buf=torch.empty_like(out),
                gated_out_buf=out,
                num_active_rows=active,
                eps=1e-6,
                qk_norm_buf=state.new_empty((rows, 512)),
                use_sigmoid_gate=sigmoid,
            )
        return c, s, out

    ref = run(None)
    for mode in ("split_3op", "split_2op", "cluster2", "auto"):
        actual = run(mode)
        for name, got, want in zip(("conv", "state", "output"), actual, ref):
            torch.testing.assert_close(
                got,
                want,
                rtol=0,
                atol=0,
                msg=lambda detail: f"{mode} {seed=} {sigmoid=} {name}\n{detail}",
            )
        assert not actual[2][active:].count_nonzero()


if __name__ == "__main__":
    for rows, active in ((1, 1), (8, 8), (16, 13), (64, 61)):
        for i in range(16 if rows == 64 else 1):
            for sigmoid in (False, True):
                check(20261114 + rows * 7 + active + i, rows, active, sigmoid)
    print("GDN decode passed for both gates and all four modes")
