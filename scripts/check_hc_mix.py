"""Compare HC mix with the original two-stage up path on SM120."""

import torch
from evokernels.sm120.qwen4_ops import (
    _hc_up_gate_mean_kernel,
    hc_mix_from_normed,
    qwen4_projection,
)


def check(rows, inject, padded=False):
    def rand(m, n):
        return torch.randn((m, n), device="cuda", dtype=torch.bfloat16)

    h = rand(rows, 8192)
    down = rand(260 if inject else 256, 8192)
    up = rand(8192, 256 + int(padded))[:, :256]
    di, low, scratch = rand(rows, 260), rand(rows, 256), rand(rows, 8192)
    inj = rand(rows, 4) if inject else None
    result, ref = rand(rows, 2048), rand(rows, 2048)

    def run():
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
    for i in range(32 if rows == 8 and not padded else 2):
        h.normal_()
        down.normal_(std=0.02)
        up.normal_(std=(0.0, 0.001, 0.1, 10.0)[i % 4])
        result.fill_(float("nan"))
        graph.replay()
        qwen4_projection(low, up, out=scratch)
        _hc_up_gate_mean_kernel[(rows, 4)](
            scratch, h, ref, 8192, 8192, 2048, HIDDEN=2048, num_warps=4
        )
        assert torch.equal(ref.view(torch.int16), result.view(torch.int16))
        if inject:
            assert torch.equal(inj, di[:, 256:])


if __name__ == "__main__":
    torch.manual_seed(219)
    with torch.cuda.stream(torch.cuda.Stream()):
        for inject in (True, False):
            for rows in (1, 2, 3, 4, 7, 8, 9, 16, 32, 64):
                check(rows, inject)
            check(8, inject, padded=True)
    print("HC mix bitwise checks passed")
