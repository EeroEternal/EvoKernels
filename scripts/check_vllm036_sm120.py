"""GPU hardware validation for vLLM-0.36 SM120 GDN ReplaySSM & NVFP4 QSA kernels.

Run inside an offline SM120 PyTorch/Triton container on compatible hardware.
"""

from __future__ import annotations

import math

import torch

from evokernels.sm120.gdn_replayssm import (
    ReplaySsmRingConfig,
    ReplaySsmSlotState,
    advance_replayssm_trackers,
    gdn_decode_state_uint2_copy,
    gdn_replayssm_verify,
    gdn_replayssm_verify_reference,
)
from evokernels.sm120.nvfp4_qsa_kv import (
    nvfp4_draft_lm_head_forward_reference,
    nvfp4_draft_lm_head_sm120,
    nvfp4_qsa_row_bytes,
    pack_nvfp4_qsa_kv_row,
    qsa_store_nvfp4_kv_sm120,
    quantize_nvfp4_draft_lm_head,
)


def check_gdn_replayssm_gpu() -> None:
    torch.manual_seed(20261227)
    n_h, n_hv, k_dim, v_dim = 2, 4, 64, 64
    q_len, logical_window = 4, 6
    ring_cfg = ReplaySsmRingConfig(logical_window=logical_window, max_query_len=q_len)
    r_len = ring_cfg.ring_size
    scale = k_dim**-0.5

    q = torch.randn(q_len, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.3
    k = torch.randn(q_len, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.3
    v = torch.randn(q_len, n_hv, v_dim, device="cuda", dtype=torch.bfloat16) * 0.3
    mixed_qkv = torch.cat(
        [q.reshape(q_len, -1), k.reshape(q_len, -1), v.reshape(q_len, -1)], dim=-1
    ).contiguous()
    a = torch.randn(q_len, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
    b = torch.randn(q_len, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
    a_log = torch.randn(n_hv, device="cuda", dtype=torch.float32) * 0.3
    dt_bias = torch.randn(n_hv, device="cuda", dtype=torch.float32) * 0.1

    state = torch.randn(2, n_hv, v_dim, k_dim, device="cuda", dtype=torch.float32) * 0.1
    d_cache = torch.zeros(2, n_hv, r_len, v_dim, device="cuda", dtype=torch.float32)
    k_cache = torch.zeros(2, n_h, r_len, k_dim, device="cuda", dtype=torch.float32)
    g_cache = torch.zeros(2, n_hv, r_len, device="cuda", dtype=torch.float32)
    ring_start = torch.zeros(2, device="cuda", dtype=torch.int32)
    num_committed = torch.zeros(2, device="cuda", dtype=torch.int32)
    slot_indices = torch.tensor([0], device="cuda", dtype=torch.int32)
    cu_seqlens = torch.tensor([0, q_len], device="cuda", dtype=torch.int32)
    out = torch.empty(q_len, n_hv, v_dim, device="cuda", dtype=torch.bfloat16)

    slot_ref = ReplaySsmSlotState.zeros(
        num_k_heads=n_h,
        num_v_heads=n_hv,
        head_k_dim=k_dim,
        head_v_dim=v_dim,
        ring_size=r_len,
    )
    slot_ref.h0 = state[0].cpu().tolist()

    gdn_replayssm_verify(
        mixed_qkv,
        a,
        b,
        a_log,
        dt_bias,
        state,
        d_cache,
        k_cache,
        g_cache,
        ring_start,
        num_committed,
        slot_indices,
        cu_seqlens,
        out,
        max_query_len=q_len,
        logical_window=logical_window,
        scale=scale,
    )
    ref_out, _ = gdn_replayssm_verify_reference(
        q=q.float().cpu().tolist(),
        k=k.float().cpu().tolist(),
        v=v.float().cpu().tolist(),
        a=a.float().cpu().tolist(),
        b=b.float().cpu().tolist(),
        a_log=a_log.cpu().tolist(),
        dt_bias=dt_bias.cpu().tolist(),
        slot=slot_ref,
        logical_window=logical_window,
        scale=scale,
    )
    ref_t = torch.tensor(ref_out, device="cuda", dtype=torch.float32)
    torch.testing.assert_close(out.float(), ref_t, rtol=2e-2, atol=2e-2)

    tracker = advance_replayssm_trackers(
        0, 0, query_len=q_len, num_accepted=3, logical_window=logical_window, ring_size=r_len
    )
    assert (tracker.ring_start, tracker.num_committed) == (0, 3)

    # Vectorized 64-bit uint2 state copy check.
    bf_src = torch.randn(4, n_hv, v_dim, k_dim, device="cuda", dtype=torch.bfloat16)
    bf_dst = torch.zeros_like(bf_src)
    src_idx = torch.tensor([1, 3], device="cuda", dtype=torch.int32)
    dst_idx = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    gdn_decode_state_uint2_copy(bf_src, bf_dst, src_idx, dst_idx)
    torch.testing.assert_close(bf_dst[0], bf_src[1], rtol=0, atol=0)
    torch.testing.assert_close(bf_dst[2], bf_src[3], rtol=0, atol=0)


def check_nvfp4_qsa_and_draft_lm_head_gpu() -> None:
    torch.manual_seed(20261228)
    head_dim = 128
    row_bytes = nvfp4_qsa_row_bytes(head_dim)
    cache = torch.zeros(2, 16, 2, row_bytes, device="cuda", dtype=torch.uint8)
    slots = torch.tensor([3, 19], device="cuda", dtype=torch.int32)
    rows = torch.randn(2, 2, head_dim, device="cuda", dtype=torch.bfloat16) * 0.5
    qsa_store_nvfp4_kv_sm120(cache, slots, rows)

    for r_idx, slot in enumerate(slots.tolist()):
        page, off = divmod(slot, 16)
        for h_idx in range(2):
            expected = list(pack_nvfp4_qsa_kv_row(rows[r_idx, h_idx].float().cpu().tolist()))
            got = cache[page, off, h_idx].cpu().tolist()
            assert got == expected, f"NVFP4 QSA store mismatch at row={r_idx}, head={h_idx}"

    vocab, hidden_dim, batch = 64, 128, 2
    w_cpu = (torch.randn(vocab, hidden_dim) * 0.2).tolist()
    x_cpu = (torch.randn(batch, hidden_dim) * 0.5).tolist()
    qw = quantize_nvfp4_draft_lm_head(w_cpu)
    ref_logits = nvfp4_draft_lm_head_forward_reference(x_cpu, qw)

    x_gpu = torch.tensor(x_cpu, device="cuda", dtype=torch.bfloat16)
    w_packed = torch.tensor([list(r) for r in qw.packed_weight], device="cuda", dtype=torch.uint8)
    w_scales = torch.tensor([list(s) for s in qw.block_scales], device="cuda", dtype=torch.uint8)
    out_gpu = torch.empty(batch, vocab, device="cuda", dtype=torch.bfloat16)
    nvfp4_draft_lm_head_sm120(
        x_gpu,
        w_packed,
        w_scales,
        qw.global_scale,
        out_gpu,
        native_e2m1=torch.cuda.get_device_capability()[0] >= 10,
    )
    ref_t = torch.tensor(ref_logits, device="cuda", dtype=torch.float32)
    torch.testing.assert_close(out_gpu.float(), ref_t, rtol=3e-2, atol=3e-2)
    assert math.isfinite(float(out_gpu.float().abs().max().item()))


if __name__ == "__main__":
    check_gdn_replayssm_gpu()
    check_nvfp4_qsa_and_draft_lm_head_gpu()
    print("vLLM-0.36 SM120 GDN ReplaySSM + NVFP4 QSA/draft lm_head GPU checks passed")
