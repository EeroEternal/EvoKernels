"""Synthetic SM120 GPU regression for Split-V vectorized local_top2_bf16."""

import torch
from evokernels.sm120.qwen35_ops import get_qwen35_cuda_ext

if not __debug__:
    raise RuntimeError("Run with assertions enabled")

torch.manual_seed(2801)
ext = get_qwen35_cuda_ext()
stream = torch.cuda.current_stream().cuda_stream


def ref_top2(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Strict (val DESC, idx ASC) reference in float32.
    xf = x.float()
    vals = torch.empty((x.shape[0], 2), device=x.device, dtype=torch.float32)
    ids = torch.empty((x.shape[0], 2), device=x.device, dtype=torch.int32)
    for r in range(x.shape[0]):
        row = xf[r]
        v1 = row.max()
        i1 = int((row == v1).nonzero(as_tuple=False)[0].item())
        row_masked = row.clone()
        row_masked[i1] = -1.0e38
        v2 = row_masked.max()
        i2 = int((row_masked == v2).nonzero(as_tuple=False)[0].item())
        vals[r, 0], vals[r, 1] = v1, v2
        ids[r, 0], ids[r, 1] = i1, i2
    return vals, ids


cases = 0
for vocab in (248320, 248323, 4096):
    for rows in (1, 2, 3, 4, 8, 16, 32):
        x = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16)
        vals = torch.empty(rows, 2, device="cuda", dtype=torch.float32)
        ids = torch.empty(rows, 2, device="cuda", dtype=torch.int32)
        ext.launch_local_top2_bf16(x, vals, ids, rows, stream)
        torch.cuda.synchronize()
        rv, ri = ref_top2(x)
        assert torch.equal(vals, rv), f"vals mismatch rows={rows} vocab={vocab}"
        assert torch.equal(ids, ri), f"ids mismatch rows={rows} vocab={vocab}"
        cases += 1

# Explicit tie-breaking check across split boundaries.
x_tie = torch.full((4, 248320), -5.0, device="cuda", dtype=torch.bfloat16)
x_tie[:, 12345] = 7.5
x_tie[:, 123456] = 7.5
x_tie[:, 200000] = 7.5
vals = torch.empty(4, 2, device="cuda", dtype=torch.float32)
ids = torch.empty(4, 2, device="cuda", dtype=torch.int32)
ext.launch_local_top2_bf16(x_tie, vals, ids, 4, stream)
torch.cuda.synchronize()
assert (ids[:, 0] == 12345).all() and (ids[:, 1] == 123456).all()
assert (vals[:, 0] == 7.5).all() and (vals[:, 1] == 7.5).all()
cases += 1

# CUDA Graph capture + replay check.
x_g = torch.randn(16, 248320, device="cuda", dtype=torch.bfloat16)
rv, ri = ref_top2(x_g)
gv = torch.empty(16, 2, device="cuda", dtype=torch.float32)
gi = torch.empty(16, 2, device="cuda", dtype=torch.int32)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    ext.launch_local_top2_bf16(x_g, gv, gi, 16, torch.cuda.current_stream().cuda_stream)
gv.zero_()
gi.zero_()
graph.replay()
torch.cuda.synchronize()
assert torch.equal(gv, rv) and torch.equal(gi, ri)
cases += 1

print("local_top2_bf16 cases", cases, "PASS")
