"""Compare packed and reference top-8 routing on SM120 with CUDA graphs."""

from statistics import median

import torch

from evokernels.sm120.qwen35_ops import (
    _router_softmax256_topk8_and_shared_act_kernel as router,
)


def outputs(n):
    return (
        torch.empty(n, 8, device="cuda", dtype=torch.int32),
        torch.empty(n, 8, device="cuda", dtype=torch.bfloat16),
        torch.empty(n, device="cuda"),
        torch.empty(n, 64, device="cuda", dtype=torch.bfloat16),
    )


def run(x, out, active, packed):
    router[(len(x),)](
        x, *out, x.stride(0), active, INTER_LOCAL=64, PACKED=packed, num_warps=4
    )


def check(seed):
    torch.manual_seed(seed)
    x = torch.randn(262144, 392, device="cuda", dtype=torch.bfloat16)
    x[:128, :256] = 0
    x[128:256, :256] = torch.arange(256, device="cuda") % 7
    x[256:512, :256] *= 500
    x[512:1024, :256] *= 0.001
    x[1024:1152, :256] = torch.linspace(-110, -87, 256, device="cuda")
    x[1024:1152, 0] = 0
    for data, active in ((x, len(x) - 3), (x[:8], 5), (x[-8:], 8)):
        ref, out = outputs(len(data)), outputs(len(data))
        run(data, ref, active, False)
        run(data, out, active, True)
        for a, b in zip(ref, out, strict=True):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    graphs = []
    for packed in (False, True):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for batch in x[-512:].split(8):
                run(batch, out, 8, packed)
        graph.replay()
        graphs.append(graph)
    samples = [[], []]
    for i in range(10):
        for j in (i % 2, 1 - i % 2):
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            graphs[j].replay()
            a.record()
            for _ in range(8):
                graphs[j].replay()
            b.record()
            b.synchronize()
            samples[j].append(a.elapsed_time(b) * 1000 / 512)
    print(seed, "reference/packed us", *map(median, samples))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in (219, 725):
            check(seed)
