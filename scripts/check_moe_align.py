"""Check 64-route expert bucketing and adjacent fallback sizes on SM120."""

import random
from statistics import median

import torch

from evokernels.sm120.qwen35_ops import get_qwen35_cuda_ext


def check(launch, ids, capacity):
    def buffer(n):
        return torch.full((n + 8,), -99, device="cuda", dtype=torch.int32)

    routes = torch.tensor(ids, device="cuda", dtype=torch.int32)
    pairs, experts, count = buffer(capacity * 16), buffer(capacity), buffer(1)
    launch(
        routes,
        pairs[:-8],
        experts[:-8],
        count[:-8],
        len(ids),
        torch.cuda.current_stream().cuda_stream,
    )
    groups = {}
    for i, expert in enumerate(ids):
        if 0 <= expert < 256:
            groups.setdefault(expert, []).append(i)
    labels = [e for e in sorted(groups) for _ in range(0, len(groups[e]), 16)]
    n = len(labels)
    assert count.tolist() == [n] + [-99] * 8
    assert experts.tolist() == labels + [-99] * (capacity + 8 - n)
    actual = pairs.tolist()
    start = 0
    for e in sorted(groups):
        # Atomic allocation leaves the order within an expert unspecified.
        group = groups[e]
        end = start + len(group)
        assert sorted(actual[start:end]) == group
        start = ((end + 15) // 16) * 16
        assert actual[end:start] == [-1] * (start - end)
    assert actual[start:] == [-99] * (capacity * 16 + 8 - start)


def measure(launch, count):
    rng = random.Random(725)
    inputs = []
    for _ in range(64):
        experts = rng.sample(range(256), count)
        inputs.append(
            torch.tensor(
                [experts[i % count] for i in range(64)],
                device="cuda",
                dtype=torch.int32,
            )
        )
    outputs = [torch.empty(n, device="cuda", dtype=torch.int32) for n in (1024, 64, 1)]
    stream = torch.cuda.current_stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for ids in inputs:
            launch(ids, *outputs, 64, stream.cuda_stream)
    samples = []
    for _ in range(12):
        graph.replay()
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for _ in range(8):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 512)
    print(f"{count} experts, median {median(samples):.4f} us")


if __name__ == "__main__":
    launch = get_qwen35_cuda_ext().launch_moe_align_block_size
    rng = random.Random(321)
    for n in range(65):
        check(launch, [255] * n + [256] * (64 - n), 64)
    for i in range(512):
        pool = rng.sample(range(256), 1 + i % 64) + [-1, 256, 999]
        check(launch, rng.choices(pool, k=64), 64)
    check(launch, list(range(64)), 64)
    check(launch, list(range(63)), 63)
    check(launch, list(range(65)), 65)
    check(launch, [0] * 64, 4)
    print("PASS 581 expert grouping cases")

    with torch.cuda.stream(torch.cuda.Stream()):
        for count in (8, 24, 56, 64):
            measure(launch, count)
