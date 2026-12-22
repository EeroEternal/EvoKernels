"""TP8 single-stream comparison, mode 0 is the original two kernels."""

import ctypes as C
import json
import os
import statistics

import torch
import torch.distributed as dist
from evokernels.sm120.qwen4_ops import hc_combine_and_grouped_rmsnorm
from evokernels.sm120.shm_allreduce import HostMappedShmAllReduce

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("gloo")
assert dist.get_world_size() == 8
torch.manual_seed(419 + rank)
ch = HostMappedShmAllReduce(
    name="arhc_" + os.environ["MASTER_PORT"],
    rank=rank,
    world_size=8,
    capacity_elements=2048 * 2048,
    blocks=8,
    threads=256,
    exchange_group=dist.group.WORLD,
    enable_pxb_p2p=True,
    enable_pxb_bfp=1,
)
assert (
    ch.pxb_enabled
    and not ch.dual_socket_hier
    and ch.one_shot_max_vecs >= 2048
    and ch.pxb_max_vecs >= 2048
)
lib = C.CDLL(os.environ["ARHC_LIBRARY"])
lib.launch.argtypes = (
    [C.c_int]
    + [C.c_void_p] * 9
    + [C.c_int64, C.c_int64, C.c_int, C.c_float, C.c_void_p]
)
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.default_stream())


def buf(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")


def gather(v):
    results = [None] * 8
    dist.all_gather_object(results, v)
    return results


with torch.cuda.stream(stream):
    x = buf(8, 2048)
    reduced = torch.empty_like(x)
    h = buf(8, 8192)
    out = torch.empty_like(h)
    w = buf(8192)
    z = buf(8, 4)

    def run(g):
        if not g:
            ch.all_reduce(x, output=reduced)
            hc_combine_and_grouped_rmsnorm(
                reduced, h, z, w, next_h_norm_out=out, eps=1e-6
            )
        else:
            rc = lib.launch(
                g,
                *[
                    t.data_ptr()
                    for t in (x, h, z, w, out, ch.control, ch._rank_shm_ptrs)
                ],
                ch._my_hbm_ptr,
                ch._pt_hbm_ptr,
                ch.slot_stride_bytes,
                ch.pxb_slot_stride_bytes,
                rank,
                1e-6,
                stream.cuda_stream,
            )
            assert rc == 0, rc

    graphs = {}
    for g in [0, 1, 2, 4]:
        run(g)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run(g)
        graphs[g] = graph
    cases = int(os.environ.get("ARHC_CASES", "32"))
    assert cases > 0
    diffs = torch.zeros((4, 2), device="cuda", dtype=torch.long)
    initial = buf(8, 8192)
    for case in range(cases):
        x.normal_(std=(0.1, 1.0, 10.0, 100.0)[case % 4])
        initial.normal_()
        z.normal_(std=(1.0, 8.0, 40.0)[case % 3])
        w.normal_()
        for i, (g, graph) in enumerate(graphs.items()):
            h.copy_(initial)
            out.fill_(float("nan"))
            graph.replay()
            if g == 0:
                ref = [v.view(torch.int16).clone() for v in (h, out)]
            for j, v in enumerate((h, out)):
                diffs[i, j] += torch.count_nonzero(v.view(torch.int16) != ref[j])
    total = torch.tensor(gather(diffs.tolist())).sum(0)
    if not rank:
        print("bit differences", total.tolist(), flush=True)
    assert not total.any()
    times = {k: [] for k in graphs}
    for rep in range(14):
        for g in list(graphs)[:: (-1 if rep % 2 else 1)]:
            h.copy_(initial)
            graph = graphs[g]
            for _ in range(8):
                graph.replay()
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(80):
                graph.replay()
            b.record()
            b.synchronize()
            if rep >= 2:
                times[g].append(a.elapsed_time(b) * 1000 / 80)
    data = gather(times)
    if not rank:
        for g in graphs:
            samples = list(map(max, zip(*(t[g] for t in data))))
            print(
                json.dumps(
                    dict(group=g, us=statistics.median(samples), samples=samples)
                )
            )
stream.synchronize()
dist.barrier()
ch.close()
dist.destroy_process_group()
