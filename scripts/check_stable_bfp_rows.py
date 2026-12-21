"""Synthetic SM120 TP8 regression. Launch eight ranks on one PXB host with torchrun."""

import os

import torch
import torch.distributed as dist

from evokernels.sm120.shm_allreduce import HostMappedShmAllReduce


def reference(channel, x):
    # Pad to whole CTAs, then explicitly place each column stripe under
    # one owner. Reverse the permutation after the ordinary BFP reduction.
    rows = x.size(0)
    per_block = (rows + 7) // 8
    padded = torch.nn.functional.pad(x, (0, 0, 0, per_block * 8 - rows))
    packed = padded.view(8, per_block, 8, 256).transpose(1, 2).contiguous()
    out = torch.empty_like(packed)
    channel.all_reduce(packed, output=out)
    return out.transpose(1, 2).reshape(-1, 2048)[:rows]


def check():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.manual_seed(910 + rank)
    dist.init_process_group("gloo")
    if dist.get_world_size() != 8:
        raise ValueError("expected TP8")
    channel = HostMappedShmAllReduce(
        name=f"stable_bfp_{os.environ['MASTER_PORT']}",
        rank=rank,
        world_size=8,
        capacity_elements=2048 * 2048,
        blocks=8,
        threads=256,
        exchange_group=dist.group.WORLD,
        enable_pxb_p2p=True,
        enable_pxb_bfp=1,
        stable_bfp_rows=True,
    )
    if not channel.pxb_enabled:
        raise RuntimeError("PXB not available")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for rows in (8, 80, 81, 320, 321, 640, 641, 1337, 1528):
            x = torch.randn((rows, 2048), device="cuda", dtype=torch.bfloat16)
            out = torch.empty_like(x)
            if rows <= 80 or 320 < rows <= 640:
                expected = torch.empty_like(x)
                channel.all_reduce(x.view(-1), output=expected.view(-1))
            else:
                expected = reference(channel, x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                channel.all_reduce(x, output=out)
            for _ in range(5):
                graph.replay()
            ok = torch.equal(out.view(torch.int16), expected.view(torch.int16))
            if rows in (81, 641, 1337, 1528):
                x.copy_(x.roll(1, 0))
                graph.replay()
                ok &= torch.equal(
                    out.view(torch.int16), expected.roll(1, 0).view(torch.int16)
                )
            status = [None] * 8
            dist.all_gather_object(status, ok)
            if not all(status):
                raise AssertionError((rows, status))
            if rank == 0:
                print("PASS", rows, flush=True)
            del graph
    stream.synchronize()
    dist.barrier()
    channel.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    check()
