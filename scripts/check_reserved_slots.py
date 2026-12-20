"""Synthetic SM120 GPU regressions for KV and grouped MTP state writes."""

import torch
from evokernels.sm120 import qwen4_ops as kv
from evokernels.sm120.qwen35_ops import get_qwen35_cuda_ext

if not __debug__:
    raise RuntimeError("Run with assertions enabled")
torch.manual_seed(1901)
nq, nkv, dummy = 16, 2, 8


def kv_rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def equal(x, y):
    assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


def check_kv(rows, pads):
    slots = torch.tensor(
        [dummy if i in pads else i // 4 for i in range(rows)],
        device="cuda",
        dtype=torch.int32,
    )
    pos = torch.tensor(
        [4 if i in pads else 14 + i % 4 for i in range(rows)],
        device="cuda",
        dtype=torch.int32,
    )
    pages = torch.arange(2 * (dummy + rows), device="cuda", dtype=torch.int32).reshape(
        dummy + rows, 2
    )
    x = kv_rand(rows, nq * 512 + nkv * 512 + 640)
    args = [
        x,
        pos,
        pos,
        pages,
        kv_rand(256),
        kv_rand(256),
        kv_rand(128),
        kv_rand(64, 32),
        kv_rand(64, 32),
    ]
    init = [
        kv_rand(rows, nq * 256),
        kv_rand(rows, nq * 256),
        kv_rand(rows, 512),
        kv_rand(2 * (dummy + rows), 16, nkv, 256),
        kv_rand(2 * (dummy + rows), 16, nkv, 256),
    ]

    def run(ids, reserved):
        outputs = [a.clone() for a in init]
        kv._qwen4_qsa_qkv_and_idxq_prologue_kernel[(rows,)](
            *args[:3],
            ids,
            *args[3:],
            *outputs,
            x.stride(0),
            pages.stride(0),
            outputs[3].stride(0),
            1e-6,
            PAGE_SIZE=16,
            N_Q_LOCAL=nq,
            N_KV_LOCAL=nkv,
            num_warps=4,
            DUMMY_SLOT=reserved,
        )
        return outputs

    # Give every padding row independent scratch pages in the reference.
    independent = torch.where(
        slots == dummy,
        torch.arange(dummy, dummy + rows, device="cuda", dtype=torch.int32),
        slots,
    )
    original = run(independent, -1)
    for _ in range(3):
        got = run(slots, dummy)
        for i in range(3):
            equal(original[i], got[i])
        for i in (3, 4):
            equal(original[i][:16], got[i][:16])
            equal(init[i][16:], got[i][16:])
    if not pads:
        for a, b in zip(original, run(slots, -1), strict=True):
            equal(a, b)


count = 0
for n in (1, 2, 4, 8, 12, 16, 24, 32):
    for p in ([], [n - 1], list(range(1, n, 3)), list(range(n))):
        check_kv(n, p)
        count += 1
print("reserved KV slot cases", count, "PASS")

ext = get_qwen35_cuda_ext()

torch.manual_seed(1902)


def rand(*shape, dtype=torch.bfloat16):
    return torch.randn(*shape, device="cuda", dtype=dtype)


def eq(a, b):
    assert torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def check_gdn(dtype, active, n, mode):
    g = 2
    x = rand(n * 4, 1544 * g)
    w = rand(g, 1024, 4)
    a = rand(g, 4, dtype=torch.float32)
    b = rand(g, 4)
    norm = rand(128, dtype=torch.float32)
    c = rand(g, n + 1, 1024, 3)
    h = rand(g, n + 1, 4, 128, 128, dtype=dtype)
    for i in range(active, n):
        c[:, i].copy_(c[:, n])
        h[:, i].copy_(h[:, n])
    qsl = torch.arange(n + 1, dtype=torch.int32, device="cuda") * 4
    pos = torch.arange(n * 4, dtype=torch.int32, device="cuda") % 4 + 8
    pos[active * 4 :] = 4
    slots = torch.arange(n, dtype=torch.int32, device="cuda").repeat_interleave(4)
    shared = slots.clone()
    shared[active * 4 :] = n

    def run(ids, reserved):
        conv = c.clone()
        ssm = h.clone()
        out = rand(n * 4, g * 512)
        ext.launch_gdn_verify_mtp_vk_grouped(
            x,
            conv,
            w,
            a,
            b,
            ssm,
            norm,
            qsl,
            pos,
            ids,
            out,
            None,
            None,
            None,
            None,
            n,
            1e-6,
            torch.cuda.current_stream().cuda_stream,
            mode,
            reserved,
        )
        return out, conv, ssm

    if active == n and n == 2:
        try:
            run(slots, n - 1)
        except RuntimeError as error:
            assert "reserved slot" in str(error)
        else:
            raise AssertionError("a real slot was accepted as padding")
    expected = run(slots, -1)
    for _ in range(4):
        out, conv, ssm = run(shared, n)
        eq(expected[0], out)
        for i, (new, old) in enumerate(((conv, c), (ssm, h)), 1):
            eq(expected[i][:, :active], new[:, :active])
            eq(old[:, active:], new[:, active:])


count = 0
for dtype in [torch.bfloat16, torch.float32]:
    for mode in (0, 1):
        for n in (2, 4, 8):
            for active in (n, n - 1, 1, 0):
                check_gdn(dtype, active, n, mode)
                count += 1
print("reserved GDN slot cases", count, "PASS")
