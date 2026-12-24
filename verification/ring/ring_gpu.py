"""A/B on dedicated channels only. Never mix protocols on one channel."""

import json
import os
import statistics

import torch
import torch.distributed as dist
from evokernels.sm120.shm_allreduce import HostMappedShmAllReduce

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
torch.manual_seed(9081 + rank)
dist.init_process_group("gloo")
assert dist.get_world_size() == 8
stream = torch.cuda.Stream()
channels = [
    HostMappedShmAllReduce(
        name=f"w9_{i}_{os.environ['MASTER_PORT']}",
        rank=rank,
        world_size=8,
        capacity_elements=2048**2,
        blocks=8,
        threads=256,
        exchange_group=dist.group.WORLD,
        enable_pxb_p2p=True,
        enable_pxb_bfp=1,
        stable_bfp_rows=True,
    )
    for i in range(2)
]
assert all(
    ch.pxb_enabled and ch._use_shm_v5 and not ch._dual_socket_hier for ch in channels
)
if os.getenv("W9_REVERSE") == "1":
    channels.reverse()
stream.wait_stream(torch.cuda.default_stream())
with torch.cuda.stream(stream):
    cases = {}
    for rows in (81, 296, 641, 1337):
        x = torch.randn((rows, 2048), device="cuda", dtype=torch.bfloat16)
        out = [torch.empty_like(x) for _ in channels]
        graphs = []
        for i, ch in enumerate(channels):
            if i:
                os.environ["W9_DEDICATED"] = "1"
            else:
                os.environ.pop("W9_DEDICATED", None)
            assert ch.one_shot_max_vecs < rows * 256 <= ch.pxb_max_vecs
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                ch.all_reduce(x, output=out[i])
            graphs.append(graph)
        cases[rows] = (x, out, graphs)
    # Replay each protocol independently. Distinct input for each step and rank.
    order = (81, 1337, 296, 641, 1337, 81, 641, 296) * 4
    results = []
    for i in range(2):
        torch.manual_seed(1045 + rank)
        for step, n in enumerate(order):
            x, out, g = cases[n]
            x.normal_()
            if rank == step % 8:
                torch.cuda._sleep(50000)
            g[i].replay()
            if i == 0:
                results.append(out[i].clone())
            else:
                results[step] = torch.count_nonzero(
                    out[i].view(torch.int16) != results[step].view(torch.int16)
                )
    errors = [None] * 8
    dist.all_gather_object(errors, int(torch.stack(results).sum()))
    assert not any(errors), errors
    if not rank:
        print("PASS mixed shapes", len(order), "steps", errors, flush=True)
    for n, (x, out, g) in cases.items():
        pairs = []
        for rep in range(14):
            pair = [0, 0]
            for i in (0, 1) if rep % 2 == 0 else (1, 0):
                for _ in range(5):
                    g[i].replay()
                start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start.record()
                for _ in range(40):
                    g[i].replay()
                end.record()
                end.synchronize()
                pair[i] = start.elapsed_time(end) * 1000 / 40
            if rep >= 2:
                pairs.append(pair)
        samples = [None] * 8
        dist.all_gather_object(samples, pairs)
        if not rank:
            peak = [
                [max(s[j][i] for s in samples) for i in range(2)] for j in range(12)
            ]
            a, b = map(statistics.median, zip(*peak))
            print(
                json.dumps(
                    dict(
                        rows=n,
                        base=a,
                        candidate=b,
                        pct=round(100 * (b / a - 1), 3),
                        wins=sum(y < x for x, y in peak),
                        samples=peak,
                    )
                ),
                flush=True,
            )
stream.synchronize()
dist.barrier()
for ch in channels:
    ch.close()
dist.destroy_process_group()
