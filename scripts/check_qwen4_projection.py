"""SM120 synthetic checks for Qwen4 projections in an offline GPU runtime."""

import torch

from evokernels.sm120.qwen4_ops import qwen4_projection


def check(rows, k, n, *, padded=False):
    def matrix(m, width):
        return torch.randn(m, width + int(padded), device="cuda", dtype=torch.bfloat16)[
            :, :width
        ]

    x, w, out = matrix(rows, k), matrix(n, k), matrix(rows, n)
    qwen4_projection(x, w, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        qwen4_projection(x, w, out=out)
    for _ in range(32 if rows == 8 and not padded and k != 64 else 2):
        x.normal_()
        w.normal_()
        expected = torch.empty_like(out)
        torch.matmul(x, w.t(), out=expected)
        graph.replay()
        torch.testing.assert_close(
            out.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
        )
    print(f"PASS {rows=} {k=} {n=} {padded=}")


if __name__ == "__main__":
    torch.manual_seed(219)
    with torch.cuda.stream(torch.cuda.Stream()):
        for k, n in [(256, 8192), (512, 2048)]:
            for rows in (1, 7, 8, 9):
                check(rows, k, n)
            check(8, k, n, padded=True)
        check(8, 64, 2048)
