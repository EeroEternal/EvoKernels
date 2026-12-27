"""GPU hardware validation for vLLM-0.36 SM120 GDN ReplaySSM & NVFP4 QSA kernels.

Run inside an offline SM120 PyTorch/Triton container on compatible hardware.
Covers:
  1. Installed wheel / module identity (path, version, SHA-256).
  2. NVFP4 Draft `lm_head` across K in (16, 48, 64, 96, 112, 128, 144, 256, 2048),
     vocab tails (17, 33, 65, 130), multi-row batches (1, 4, 9), both
     `native_e2m1=True` (when SM >= 10) and `native_e2m1=False`, padded-stride
     NaN canary tail-mask checks, and fail-fast input validation.
  3. GDN ReplaySSM verify kernel against an independent sequential FP64/FP32
     recurrence reference covering: scaled hi+lo precision, non-zero h0,
     non-zero committed ring history, ring wraparound, checkpoint flush,
     consecutive partial accept & reject rounds, slot reuse, PAD_SLOT_ID
     padding, multi-request variable lengths, BF16 state mode, and CUDA Graph
     capture/replay.
  4. `uint2` state4 copy kernel (aligned BF16/FP16, padded slot strides,
     PAD_SLOT_ID skip, and unaligned/bad-dtype fail-fast rejection).
  5. NVFP4 QSA KV store & decode kernels (`D=64, 128`, non-multiple block and
     selected-token counts, multi-request GQA, both `native_e2m1` paths).
"""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata as importlib_metadata
from pathlib import Path

import torch

import evokernels
from evokernels.sm120 import gdn_replayssm as gdn_mod
from evokernels.sm120 import nvfp4_qsa_kv as nvfp4_mod
from evokernels.sm120.gdn_replayssm import (
    NULL_SLOT_ID,
    ReplaySsmRingConfig,
    advance_replayssm_trackers,
    gdn_decode_state_uint2_copy,
    gdn_replayssm_verify,
)
from evokernels.sm120.nvfp4_qsa_kv import (
    dequantize_nvfp4_draft_lm_head,
    nvfp4_draft_lm_head_sm120,
    nvfp4_qsa_row_bytes,
    pack_nvfp4_qsa_kv_row,
    qsa_nvfp4_decode_sm120,
    qsa_store_nvfp4_kv_sm120,
    quantize_nvfp4_draft_lm_head,
    select_draft_lm_head_block_k,
    unpack_nvfp4_qsa_kv_row,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_wheel_and_device_identity(wheel_path: str | None = None) -> tuple[int, int]:
    pkg_file = Path(evokernels.__file__).resolve()
    gdn_file = Path(gdn_mod.__file__).resolve()
    nvfp4_file = Path(nvfp4_mod.__file__).resolve()
    try:
        pkg_version = importlib_metadata.version("evokernels")
    except importlib_metadata.PackageNotFoundError:
        pkg_version = getattr(evokernels, "__version__", "<uninstalled>")
    cc = torch.cuda.get_device_capability(0)
    dev_name = torch.cuda.get_device_name(0)
    print(f"[identity] device={dev_name} cc={cc[0]}.{cc[1]}")
    print(f"[identity] evokernels.version={pkg_version}")
    print(f"[identity] evokernels.__file__={pkg_file} sha256={_sha256_file(pkg_file)}")
    print(f"[identity] gdn_replayssm={gdn_file} sha256={_sha256_file(gdn_file)}")
    print(f"[identity] nvfp4_qsa_kv={nvfp4_file} sha256={_sha256_file(nvfp4_file)}")
    if wheel_path is not None:
        wp = Path(wheel_path).resolve()
        assert wp.is_file(), f"Wheel not found: {wp}"
        print(f"[identity] wheel={wp} sha256={_sha256_file(wp)}")
    return cc


def _quantize_nvfp4_weight_gpu(
    weight_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
    """Quantize `[V, K]` weight on CPU via canonical reference and return GPU tensors + dequant."""
    qw = quantize_nvfp4_draft_lm_head(weight_f32.cpu().tolist())
    deq = torch.tensor(
        dequantize_nvfp4_draft_lm_head(qw), device=weight_f32.device, dtype=torch.float32
    )
    w_packed = torch.tensor(
        [list(r) for r in qw.packed_weight], device=weight_f32.device, dtype=torch.uint8
    )
    w_scales = torch.tensor(
        [list(s) for s in qw.block_scales], device=weight_f32.device, dtype=torch.uint8
    )
    return w_packed, w_scales, qw.global_scale, deq


def check_nvfp4_draft_lm_head_gpu(cc: tuple[int, int]) -> None:
    torch.manual_seed(20261228)
    native_modes = (False, True) if cc[0] >= 10 else (False,)

    # 1) Exhaustive K-dimension boundary sweep including non-power-of-2 and tail-masked K.
    k_dims = (16, 48, 64, 96, 112, 128, 144, 256, 2048)
    for hidden_dim in k_dims:
        block_k = select_draft_lm_head_block_k(hidden_dim)
        assert block_k >= 32 and (block_k & (block_k - 1)) == 0
        vocab = 33 if hidden_dim < 2048 else 65
        batch = 4
        w_raw = torch.randn(vocab, hidden_dim, device="cuda", dtype=torch.float32) * 0.2
        w_packed, w_scales, g_scale, w_deq = _quantize_nvfp4_weight_gpu(w_raw)

        # Place NaN/0xFF canaries immediately past valid K/pack/scale bounds via padded strides
        # to prove out-of-bounds tail lanes are strictly masked and never read/accumulated.
        x_pad_cols = hidden_dim + 64
        x_buf = torch.full(
            (batch, x_pad_cols), float("nan"), device="cuda", dtype=torch.bfloat16
        )
        x_valid = (torch.randn(batch, hidden_dim, device="cuda", dtype=torch.bfloat16) * 0.5)
        x_buf[:, :hidden_dim] = x_valid
        x_view = x_buf[:, :hidden_dim]

        wp_pad = torch.full(
            (vocab, hidden_dim // 2 + 32), 0xFF, device="cuda", dtype=torch.uint8
        )
        wp_pad[:, : hidden_dim // 2] = w_packed
        wp_view = wp_pad[:, : hidden_dim // 2]

        ws_pad = torch.full(
            (vocab, hidden_dim // 16 + 8), 0x7F, device="cuda", dtype=torch.uint8
        )
        ws_pad[:, : hidden_dim // 16] = w_scales
        ws_view = ws_pad[:, : hidden_dim // 16]

        ref = (x_valid.to(torch.float32) @ w_deq.to(torch.bfloat16).to(torch.float32).T)
        ref_exact = x_valid.to(torch.float32) @ w_deq.T

        for native_e2m1 in native_modes:
            out_gpu = torch.full(
                (batch, vocab), float("nan"), device="cuda", dtype=torch.bfloat16
            )
            nvfp4_draft_lm_head_sm120(
                x_view,
                wp_view,
                ws_view,
                g_scale,
                out_gpu,
                native_e2m1=native_e2m1,
            )
            assert torch.isfinite(out_gpu).all(), (
                f"Non-finite output for K={hidden_dim}, native_e2m1={native_e2m1}"
            )
            torch.testing.assert_close(out_gpu.float(), ref_exact, rtol=2.5e-2, atol=2.5e-2)
            torch.testing.assert_close(out_gpu.float(), ref, rtol=3e-2, atol=3e-2)

    # 2) Vocab tails (17, 33, 65, 130) x multi-row batches (1, 4, 9) across non-pow2 K=96 & 144.
    for hidden_dim in (96, 144):
        for vocab in (17, 33, 65, 130):
            w_raw = torch.randn(vocab, hidden_dim, device="cuda", dtype=torch.float32) * 0.25
            w_packed, w_scales, g_scale, w_deq = _quantize_nvfp4_weight_gpu(w_raw)
            for batch in (1, 4, 9):
                x = torch.randn(batch, hidden_dim, device="cuda", dtype=torch.bfloat16) * 0.5
                ref_exact = x.float() @ w_deq.T
                for native_e2m1 in native_modes:
                    out_gpu = torch.empty(batch, vocab, device="cuda", dtype=torch.bfloat16)
                    nvfp4_draft_lm_head_sm120(
                        x,
                        w_packed,
                        w_scales,
                        g_scale,
                        out_gpu,
                        native_e2m1=native_e2m1,
                    )
                    torch.testing.assert_close(
                        out_gpu.float(), ref_exact, rtol=2.5e-2, atol=2.5e-2
                    )

    # 3) Fail-fast validation on bad K, bad shapes, bad dtypes, non-contiguous last dim.
    good_x = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16)
    good_wp = torch.zeros(16, 32, device="cuda", dtype=torch.uint8)
    good_ws = torch.zeros(16, 4, device="cuda", dtype=torch.uint8)
    good_out = torch.empty(2, 16, device="cuda", dtype=torch.bfloat16)
    for bad_call in (
        lambda: nvfp4_draft_lm_head_sm120(
            torch.randn(2, 24, device="cuda", dtype=torch.bfloat16),
            torch.zeros(16, 12, device="cuda", dtype=torch.uint8),
            torch.zeros(16, 1, device="cuda", dtype=torch.uint8),
            1.0,
            good_out,
        ),
        lambda: nvfp4_draft_lm_head_sm120(good_x, good_wp[:, :16], good_ws, 1.0, good_out),
        lambda: nvfp4_draft_lm_head_sm120(good_x, good_wp.to(torch.int8), good_ws, 1.0, good_out),
        lambda: nvfp4_draft_lm_head_sm120(good_x.T.contiguous().T, good_wp, good_ws, 1.0, good_out),
        lambda: nvfp4_draft_lm_head_sm120(good_x, good_wp, good_ws, 0.0, good_out),
    ):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError from nvfp4_draft_lm_head_sm120")

    print(
        f"[pass] nvfp4_draft_lm_head_gpu: K={k_dims}, vocab=(17,33,65,130), "
        f"M=(1,4,9), native_modes={native_modes}"
    )


def _gdn_sequential_torch_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    h0: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 sequential GDN recurrence reference (`h` layout `[HV, V, K]`)."""
    seq_len, n_h, _ = q.shape
    n_hv, v_dim = v.shape[1], v.shape[2]
    head_ratio = n_hv // n_h
    state = h0.to(torch.float64).clone()
    outs = torch.empty((seq_len, n_hv, v_dim), dtype=torch.float64, device=q.device)
    q64 = q.to(torch.float64)
    k64 = k.to(torch.float64)
    v64 = v.to(torch.float64)
    a64 = a.to(torch.float64)
    b64 = b.to(torch.float64)
    neg_a = -torch.exp(a_log.to(torch.float64))
    bias64 = dt_bias.to(torch.float64)

    for t in range(seq_len):
        kn = k64[t] * torch.rsqrt((k64[t] * k64[t]).sum(dim=-1, keepdim=True) + 1e-6)
        qn = q64[t] * (torch.rsqrt((q64[t] * q64[t]).sum(dim=-1, keepdim=True) + 1e-6) * scale)
        x = a64[t] + bias64
        sp = torch.where(x <= 20.0, torch.log1p(torch.exp(torch.clamp(x, max=20.0))), x)
        g = neg_a * sp
        beta = torch.sigmoid(b64[t])
        decay = torch.exp(g)
        state = state * decay[:, None, None]
        for hv in range(n_hv):
            h_idx = hv // head_ratio
            kv_mem = state[hv] @ kn[h_idx]
            delta = beta[hv] * (v64[t, hv] - kv_mem)
            state[hv] = state[hv] + torch.outer(delta, kn[h_idx])
            outs[t, hv] = state[hv] @ qn[h_idx]
    return outs.to(torch.float32), state.to(torch.float32)


def _make_mixed_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    total = q.shape[0]
    return torch.cat(
        [q.reshape(total, -1), k.reshape(total, -1), v.reshape(total, -1)], dim=-1
    ).contiguous()


def check_gdn_replayssm_gpu() -> None:
    torch.manual_seed(20261227)
    n_h, n_hv, k_dim, v_dim = 2, 4, 64, 64
    max_q, logical_window = 4, 5
    ring_cfg = ReplaySsmRingConfig(logical_window=logical_window, max_query_len=max_q)
    r_len = ring_cfg.ring_size  # 10
    scale = k_dim**-0.5

    a_log = torch.randn(n_hv, device="cuda", dtype=torch.float32) * 0.3
    dt_bias = torch.randn(n_hv, device="cuda", dtype=torch.float32) * 0.1

    # 1) Multi-round single-slot trajectory: non-zero h0, non-zero ring history,
    #    consecutive partial accept & reject rounds, multiple checkpoint flushes,
    #    full ring wraparound, AND slot reuse for a brand-new sequence.
    num_slots = 4
    state = torch.randn(num_slots, n_hv, v_dim, k_dim, device="cuda", dtype=torch.float32) * 0.15
    d_cache = torch.full((num_slots, n_hv, r_len, v_dim), float("nan"), device="cuda", dtype=torch.float32)
    k_cache = torch.full((num_slots, n_h, r_len, k_dim), float("nan"), device="cuda", dtype=torch.float32)
    g_cache = torch.full((num_slots, n_hv, r_len), float("nan"), device="cuda", dtype=torch.float32)
    ring_start = torch.zeros(num_slots, device="cuda", dtype=torch.int32)
    num_committed = torch.zeros(num_slots, device="cuda", dtype=torch.int32)

    rounds = [
        (4, 4),  # all-accept (committed 0->4)
        (4, 1),  # flush + first-reject (ring_start 0->4, committed 1)
        (4, 2),  # mid-reject, no flush (committed 1->3)
        (3, 2),  # flush + partial accept (ring_start 4->7, committed 2)
        (4, 3),  # flush + wraparound (ring_start 7->9, committed 3)
        (4, 4),  # flush + wraparound past 0 (ring_start 9->2, committed 4)
        (2, 1),  # flush + first-reject (ring_start 2->6, committed 1)
        (4, 4),  # all-accept (committed 1->5)
        (1, 1),  # flush at B+1 (ring_start 6->1, committed 1)
    ]

    for sequence_idx in range(2):  # sequence_idx == 1 exercises slot reuse on slot 1!
        slot_id = 1
        h0_init = torch.randn(n_hv, v_dim, k_dim, device="cuda", dtype=torch.float32) * (
            2.0**-10 if sequence_idx == 1 else 0.15
        )
        state[slot_id].copy_(h0_init)
        ring_start[slot_id] = 0
        num_committed[slot_id] = 0
        # Poison ring with NaNs before slot reuse to verify stale entries are never read.
        d_cache[slot_id].fill_(float("nan"))
        k_cache[slot_id].fill_(float("nan"))
        g_cache[slot_id].fill_(float("nan"))

        cur_start = 0
        cur_committed = 0
        acc_q, acc_k, acc_v, acc_a, acc_b, acc_out = [], [], [], [], [], []
        flush_count = 0
        wrapped = False

        for q_len, num_acc in rounds:
            q = torch.randn(q_len, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.3
            k = torch.randn(q_len, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.3
            v = torch.randn(q_len, n_hv, v_dim, device="cuda", dtype=torch.bfloat16) * 0.3
            a = torch.randn(q_len, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
            b = torch.randn(q_len, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
            mixed_qkv = _make_mixed_qkv(q, k, v)
            out = torch.empty(q_len, n_hv, v_dim, device="cuda", dtype=torch.float32)
            slot_indices = torch.tensor([slot_id], device="cuda", dtype=torch.int32)
            cu_seqlens = torch.tensor([0, q_len], device="cuda", dtype=torch.int32)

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
                max_query_len=max_q,
                logical_window=logical_window,
                scale=scale,
            )
            assert torch.isfinite(out).all()
            tracker = advance_replayssm_trackers(
                cur_start,
                cur_committed,
                query_len=q_len,
                num_accepted=num_acc,
                logical_window=logical_window,
                ring_size=r_len,
            )
            if tracker.flushed:
                flush_count += 1
                if tracker.ring_start < cur_start:
                    wrapped = True
            cur_start, cur_committed = tracker.ring_start, tracker.num_committed
            ring_start[slot_id] = cur_start
            num_committed[slot_id] = cur_committed

            acc_q.append(q[:num_acc])
            acc_k.append(k[:num_acc])
            acc_v.append(v[:num_acc])
            acc_a.append(a[:num_acc])
            acc_b.append(b[:num_acc])
            acc_out.append(out[:num_acc])

        assert flush_count >= 5 and wrapped
        ref_out, _ = _gdn_sequential_torch_ref(
            torch.cat(acc_q, dim=0),
            torch.cat(acc_k, dim=0),
            torch.cat(acc_v, dim=0),
            torch.cat(acc_a, dim=0),
            torch.cat(acc_b, dim=0),
            a_log,
            dt_bias,
            h0_init,
            scale,
        )
        got_out = torch.cat(acc_out, dim=0)
        # Scaled hi+lo FP16 split retains tight FP32-like accuracy even for 2^-10 h0!
        tol = 5e-4 if sequence_idx == 1 else 2e-3
        torch.testing.assert_close(got_out, ref_out, rtol=tol, atol=tol)

    # 2) Multi-request variable-length batch mixing:
    #    req 0: slot 0 (q=1, no flush, committed=2)
    #    req 1: PAD_SLOT_ID (-1, q=4 -> must output exact zeros, touch no state)
    #    req 2: slot 2 (q=3, flush triggered since committed=4, 4+3 > 5)
    #    req 3: slot 3 (q=2, committed=0 -> fresh sequence)
    h0_s0 = torch.randn(n_hv, v_dim, k_dim, device="cuda", dtype=torch.float32) * 0.2
    h0_s2 = torch.randn(n_hv, v_dim, k_dim, device="cuda", dtype=torch.float32) * 0.2
    h0_s3 = torch.randn(n_hv, v_dim, k_dim, device="cuda", dtype=torch.float32) * 0.2
    state[0].copy_(h0_s0)
    state[2].copy_(h0_s2)
    state[3].copy_(h0_s3)
    ring_start.zero_()
    num_committed.zero_()

    # Seed committed history on slot 0 (2 tokens) and slot 2 (4 tokens) via verify calls.
    seed_hist = {}
    for sid, seed_len in ((0, 2), (2, 4)):
        sq = torch.randn(seed_len, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.3
        sk = torch.randn(seed_len, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.3
        sv = torch.randn(seed_len, n_hv, v_dim, device="cuda", dtype=torch.bfloat16) * 0.3
        sa = torch.randn(seed_len, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
        sb = torch.randn(seed_len, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
        sout = torch.empty(seed_len, n_hv, v_dim, device="cuda", dtype=torch.float32)
        gdn_replayssm_verify(
            _make_mixed_qkv(sq, sk, sv),
            sa,
            sb,
            a_log,
            dt_bias,
            state,
            d_cache,
            k_cache,
            g_cache,
            ring_start,
            num_committed,
            torch.tensor([sid], device="cuda", dtype=torch.int32),
            torch.tensor([0, seed_len], device="cuda", dtype=torch.int32),
            sout,
            max_query_len=max_q,
            logical_window=logical_window,
            scale=scale,
        )
        num_committed[sid] = seed_len
        seed_hist[sid] = (sq, sk, sv, sa, sb)

    batch_lens = [1, 4, 3, 2]
    batch_slots = [0, NULL_SLOT_ID, 2, 3]
    total_toks = sum(batch_lens)
    bq = torch.randn(total_toks, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.3
    bk = torch.randn(total_toks, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.3
    bv = torch.randn(total_toks, n_hv, v_dim, device="cuda", dtype=torch.bfloat16) * 0.3
    ba = torch.randn(total_toks, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
    bb = torch.randn(total_toks, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
    bout = torch.full((total_toks, n_hv, v_dim), 123.0, device="cuda", dtype=torch.float32)
    cu = torch.tensor([0, 1, 5, 8, 10], device="cuda", dtype=torch.int32)
    s_idx = torch.tensor(batch_slots, device="cuda", dtype=torch.int32)

    gdn_replayssm_verify(
        _make_mixed_qkv(bq, bk, bv),
        ba,
        bb,
        a_log,
        dt_bias,
        state,
        d_cache,
        k_cache,
        g_cache,
        ring_start,
        num_committed,
        s_idx,
        cu,
        bout,
        max_query_len=max_q,
        logical_window=logical_window,
        scale=scale,
    )
    # PAD_SLOT_ID request must be exact zeros.
    assert torch.equal(bout[1:5], torch.zeros_like(bout[1:5]))
    # Compare real requests against independent sequential reference.
    for req_i, (sid, bos, eos, h0_orig) in enumerate(
        ((0, 0, 1, h0_s0), (2, 5, 8, h0_s2), (3, 8, 10, h0_s3))
    ):
        if sid in seed_hist:
            sq, sk, sv, sa, sb = seed_hist[sid]
            fq = torch.cat([sq, bq[bos:eos]], dim=0)
            fk = torch.cat([sk, bk[bos:eos]], dim=0)
            fv = torch.cat([sv, bv[bos:eos]], dim=0)
            fa = torch.cat([sa, ba[bos:eos]], dim=0)
            fb = torch.cat([sb, bb[bos:eos]], dim=0)
            offset = sq.shape[0]
        else:
            fq, fk, fv, fa, fb = bq[bos:eos], bk[bos:eos], bv[bos:eos], ba[bos:eos], bb[bos:eos]
            offset = 0
        ref_all, _ = _gdn_sequential_torch_ref(fq, fk, fv, fa, fb, a_log, dt_bias, h0_orig, scale)
        torch.testing.assert_close(bout[bos:eos], ref_all[offset:], rtol=2e-3, atol=2e-3)

    # 3) BF16 state + BF16 ring mode check (with flush).
    st_bf = h0_s0.unsqueeze(0).to(torch.bfloat16).contiguous()
    dc_bf = torch.zeros(1, n_hv, r_len, v_dim, device="cuda", dtype=torch.bfloat16)
    kc_bf = torch.zeros(1, n_h, r_len, k_dim, device="cuda", dtype=torch.bfloat16)
    gc_bf = torch.zeros(1, n_hv, r_len, device="cuda", dtype=torch.float32)
    rs_bf = torch.zeros(1, device="cuda", dtype=torch.int32)
    nc_bf = torch.zeros(1, device="cuda", dtype=torch.int32)
    q1 = torch.randn(4, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.25
    k1 = torch.randn(4, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.25
    v1 = torch.randn(4, n_hv, v_dim, device="cuda", dtype=torch.bfloat16) * 0.25
    a1 = torch.randn(4, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
    b1 = torch.randn(4, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
    o1 = torch.empty(4, n_hv, v_dim, device="cuda", dtype=torch.bfloat16)
    gdn_replayssm_verify(
        _make_mixed_qkv(q1, k1, v1),
        a1,
        b1,
        a_log,
        dt_bias,
        st_bf,
        dc_bf,
        kc_bf,
        gc_bf,
        rs_bf,
        nc_bf,
        torch.tensor([0], device="cuda", dtype=torch.int32),
        torch.tensor([0, 4], device="cuda", dtype=torch.int32),
        o1,
        max_query_len=max_q,
        logical_window=logical_window,
        scale=scale,
    )
    nc_bf[0] = 4
    q2 = torch.randn(3, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.25
    k2 = torch.randn(3, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.25
    v2 = torch.randn(3, n_hv, v_dim, device="cuda", dtype=torch.bfloat16) * 0.25
    a2 = torch.randn(3, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
    b2 = torch.randn(3, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
    o2 = torch.empty(3, n_hv, v_dim, device="cuda", dtype=torch.bfloat16)
    gdn_replayssm_verify(
        _make_mixed_qkv(q2, k2, v2),
        a2,
        b2,
        a_log,
        dt_bias,
        st_bf,
        dc_bf,
        kc_bf,
        gc_bf,
        rs_bf,
        nc_bf,
        torch.tensor([0], device="cuda", dtype=torch.int32),
        torch.tensor([0, 3], device="cuda", dtype=torch.int32),
        o2,
        max_query_len=max_q,
        logical_window=logical_window,
        scale=scale,
    )
    ref_bf, _ = _gdn_sequential_torch_ref(
        torch.cat([q1, q2], dim=0),
        torch.cat([k1, k2], dim=0),
        torch.cat([v1, v2], dim=0),
        torch.cat([a1, a2], dim=0),
        torch.cat([b1, b2], dim=0),
        a_log,
        dt_bias,
        h0_s0.to(torch.bfloat16).float(),
        scale,
    )
    torch.testing.assert_close(
        torch.cat([o1, o2], dim=0).float(), ref_bf, rtol=3e-2, atol=3e-2
    )

    # 4) CUDA Graph capture and replay check.
    cg_state = torch.randn(2, n_hv, v_dim, k_dim, device="cuda", dtype=torch.float32) * 0.1
    cg_d = torch.zeros(2, n_hv, r_len, v_dim, device="cuda", dtype=torch.float32)
    cg_k = torch.zeros(2, n_h, r_len, k_dim, device="cuda", dtype=torch.float32)
    cg_g = torch.zeros(2, n_hv, r_len, device="cuda", dtype=torch.float32)
    cg_rs = torch.zeros(2, device="cuda", dtype=torch.int32)
    cg_nc = torch.zeros(2, device="cuda", dtype=torch.int32)
    cg_slots = torch.tensor([0, NULL_SLOT_ID], device="cuda", dtype=torch.int32)
    cg_cu = torch.tensor([0, max_q, 2 * max_q], device="cuda", dtype=torch.int32)
    cg_q = torch.randn(2 * max_q, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.25
    cg_k_in = torch.randn(2 * max_q, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.25
    cg_v_in = torch.randn(2 * max_q, n_hv, v_dim, device="cuda", dtype=torch.bfloat16) * 0.25
    cg_qkv = _make_mixed_qkv(cg_q, cg_k_in, cg_v_in)
    cg_a = torch.randn(2 * max_q, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
    cg_b = torch.randn(2 * max_q, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
    cg_out = torch.empty(2 * max_q, n_hv, v_dim, device="cuda", dtype=torch.float32)

    # Warmup on side stream before CUDA Graph capture.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        gdn_replayssm_verify(
            cg_qkv, cg_a, cg_b, a_log, dt_bias, cg_state, cg_d, cg_k, cg_g,
            cg_rs, cg_nc, cg_slots, cg_cu, cg_out,
            max_query_len=max_q, logical_window=logical_window, scale=scale,
        )
    torch.cuda.current_stream().wait_stream(s)

    h0_cg = cg_state[0].clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gdn_replayssm_verify(
            cg_qkv, cg_a, cg_b, a_log, dt_bias, cg_state, cg_d, cg_k, cg_g,
            cg_rs, cg_nc, cg_slots, cg_cu, cg_out,
            max_query_len=max_q, logical_window=logical_window, scale=scale,
        )

    # Replay 1 (fresh committed=0), then advance committed=3 and Replay 2 with new inputs (triggers flush!).
    cg_a_orig = cg_a.clone()
    cg_b_orig = cg_b.clone()
    cg_nc.zero_()
    cg_rs.zero_()
    cg_state[0].copy_(h0_cg)
    g.replay()
    out_r1 = cg_out[:max_q].clone()
    assert torch.equal(cg_out[max_q:], torch.zeros_like(cg_out[max_q:]))

    cg_nc[0] = 3
    cg_q2 = torch.randn(2 * max_q, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.25
    cg_k2 = torch.randn(2 * max_q, n_h, k_dim, device="cuda", dtype=torch.bfloat16) * 0.25
    cg_v2 = torch.randn(2 * max_q, n_hv, v_dim, device="cuda", dtype=torch.bfloat16) * 0.25
    cg_qkv.copy_(_make_mixed_qkv(cg_q2, cg_k2, cg_v2))
    cg_a2 = torch.randn(2 * max_q, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
    cg_b2 = torch.randn(2 * max_q, n_hv, device="cuda", dtype=torch.bfloat16) * 0.2
    cg_a.copy_(cg_a2)
    cg_b.copy_(cg_b2)
    g.replay()
    out_r2 = cg_out[:max_q].clone()
    assert torch.equal(cg_out[max_q:], torch.zeros_like(cg_out[max_q:]))

    ref_cg, _ = _gdn_sequential_torch_ref(
        torch.cat([cg_q[:3], cg_q2[:max_q]], dim=0),
        torch.cat([cg_k_in[:3], cg_k2[:max_q]], dim=0),
        torch.cat([cg_v_in[:3], cg_v2[:max_q]], dim=0),
        torch.cat([cg_a_orig[:3], cg_a2[:max_q]], dim=0),
        torch.cat([cg_b_orig[:3], cg_b2[:max_q]], dim=0),
        a_log,
        dt_bias,
        h0_cg,
        scale,
    )
    torch.testing.assert_close(out_r1[:3], ref_cg[:3], rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(out_r2, ref_cg[3:], rtol=2e-3, atol=2e-3)
    print(
        "[pass] gdn_replayssm_gpu: hi+lo precision, multi-round flush/wraparound, "
        "slot reuse, PAD_SLOT_ID, varlen batch, BF16 state, CUDA Graph capture/replay"
    )


def check_uint2_state4_copy_gpu() -> None:
    torch.manual_seed(20261229)
    n_hv, v_dim, k_dim = 4, 64, 64
    for dtype in (torch.bfloat16, torch.float16):
        src = torch.randn(6, n_hv, v_dim, k_dim, device="cuda", dtype=dtype)
        dst = torch.zeros_like(src)
        src_idx = torch.tensor([1, NULL_SLOT_ID, 4], device="cuda", dtype=torch.int32)
        dst_idx = torch.tensor([0, 2, 5], device="cuda", dtype=torch.int32)
        gdn_decode_state_uint2_copy(src, dst, src_idx, dst_idx)
        torch.testing.assert_close(dst[0], src[1], rtol=0, atol=0)
        torch.testing.assert_close(dst[2], torch.zeros_like(dst[2]), rtol=0, atol=0)
        torch.testing.assert_close(dst[5], src[4], rtol=0, atol=0)

        # Non-contiguous dim-0 padded slot stride (zero-copy view must update dst in place!).
        src_strided = src[::2]
        dst_full = torch.zeros_like(src)
        dst_strided = dst_full[::2]
        gdn_decode_state_uint2_copy(
            src_strided,
            dst_strided,
            torch.tensor([2, 0], device="cuda", dtype=torch.int32),
            torch.tensor([1, 2], device="cuda", dtype=torch.int32),
        )
        torch.testing.assert_close(dst_full[2], src[4], rtol=0, atol=0)
        torch.testing.assert_close(dst_full[4], src[0], rtol=0, atol=0)
        torch.testing.assert_close(dst_full[1], torch.zeros_like(dst_full[1]), rtol=0, atol=0)

    # Unaligned pointer, unaligned K, wrong dtype, non-contiguous inner dims must fail fast.
    base_buf = torch.zeros(4 * n_hv * v_dim * k_dim + 4, device="cuda", dtype=torch.bfloat16)
    unaligned = base_buf[1 : 1 + 4 * n_hv * v_dim * k_dim].view(4, n_hv, v_dim, k_dim)
    aligned = torch.zeros(4, n_hv, v_dim, k_dim, device="cuda", dtype=torch.bfloat16)
    bad_k = torch.zeros(4, n_hv, v_dim, 62, device="cuda", dtype=torch.bfloat16)
    fp32_st = torch.zeros(4, n_hv, v_dim, k_dim, device="cuda", dtype=torch.float32)
    idx = torch.tensor([0], device="cuda", dtype=torch.int32)
    for bad_call in (
        lambda: gdn_decode_state_uint2_copy(unaligned, aligned, idx, idx),
        lambda: gdn_decode_state_uint2_copy(aligned, unaligned, idx, idx),
        lambda: gdn_decode_state_uint2_copy(bad_k, bad_k.clone(), idx, idx),
        lambda: gdn_decode_state_uint2_copy(fp32_st, fp32_st.clone(), idx, idx),
        lambda: gdn_decode_state_uint2_copy(aligned.transpose(1, 2), aligned.transpose(1, 2).clone(), idx, idx),
    ):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError from gdn_decode_state_uint2_copy")

    print("[pass] uint2_state4_copy_gpu: BF16/FP16 aligned, strided-slot, PAD skip, unaligned rejection")


def check_nvfp4_qsa_kv_store_and_decode_gpu(cc: tuple[int, int]) -> None:
    torch.manual_seed(20261230)
    native_modes = (False, True) if cc[0] >= 10 else (False,)

    for head_dim in (64, 128):
        num_blocks = 7  # non-power-of-2 block count
        page_size = 16
        num_kv_heads = 2
        num_q_heads = 8
        row_bytes = nvfp4_qsa_row_bytes(head_dim)

        k_cache = torch.zeros(num_blocks, page_size, num_kv_heads, row_bytes, device="cuda", dtype=torch.uint8)
        v_cache = torch.zeros_like(k_cache)

        # Store tokens across non-contiguous physical slots plus a negative padded slot.
        num_tokens = 45
        slot_list = [i * 2 + 1 for i in range(num_tokens)]
        slot_list[7] = -1  # negative slot must be skipped cleanly
        slots = torch.tensor(slot_list, device="cuda", dtype=torch.int32)
        k_rows = torch.randn(num_tokens, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16) * 0.5
        v_rows = torch.randn(num_tokens, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16) * 0.5

        qsa_store_nvfp4_kv_sm120(k_cache, slots, k_rows)
        qsa_store_nvfp4_kv_sm120(v_cache, slots, v_rows)

        # Bit-exact verification of store against pure-Python canonical packer.
        k_deq_map: dict[tuple[int, int], list[float]] = {}
        v_deq_map: dict[tuple[int, int], list[float]] = {}
        for r_idx, slot in enumerate(slot_list):
            if slot < 0:
                continue
            page, off = divmod(slot, page_size)
            for h_idx in range(num_kv_heads):
                exp_k = list(pack_nvfp4_qsa_kv_row(k_rows[r_idx, h_idx].float().cpu().tolist()))
                exp_v = list(pack_nvfp4_qsa_kv_row(v_rows[r_idx, h_idx].float().cpu().tolist()))
                got_k = k_cache[page, off, h_idx].cpu().tolist()
                got_v = v_cache[page, off, h_idx].cpu().tolist()
                assert got_k == exp_k, f"QSA K store mismatch D={head_dim} row={r_idx} h={h_idx}"
                assert got_v == exp_v, f"QSA V store mismatch D={head_dim} row={r_idx} h={h_idx}"
                k_deq_map[(slot, h_idx)] = unpack_nvfp4_qsa_kv_row(bytes(got_k), head_dim)
                v_deq_map[(slot, h_idx)] = unpack_nvfp4_qsa_kv_row(bytes(got_v), head_dim)

        # Multi-request GQA decode with non-multiple NUM_SELECTED (37) and invalid (-1) indices.
        num_requests = 3
        page_table_width = 4
        # Map each request to distinct physical pages (using 7 blocks total).
        block_table = torch.tensor(
            [
                [0, 1, 2, -1],
                [3, 4, -1, -1],
                [5, 6, 0, -1],
            ],
            device="cuda",
            dtype=torch.int32,
        )
        num_rows = 5
        num_selected = 37  # non-multiple of BLOCK_N=32
        token_to_req = torch.tensor([0, 0, 1, 2, 2], device="cuda", dtype=torch.int32)
        selected_tokens = torch.full((num_rows, num_selected), -1, device="cuda", dtype=torch.int32)
        # Populate valid logical token indices pointing to stored slots for each request.
        valid_slots_set = {s for s in slot_list if s >= 0}
        bt_cpu = block_table.cpu().tolist()
        for r in range(num_rows):
            req = int(token_to_req[r].item())
            logical_valid = []
            for p_idx, phys in enumerate(bt_cpu[req]):
                if phys < 0:
                    continue
                for off in range(page_size):
                    if phys * page_size + off in valid_slots_set:
                        logical_valid.append(p_idx * page_size + off)
            # Leave row 3 with fewer valid tokens and row 4 with zero valid tokens (tests all-masked!).
            if r == 4:
                continue
            use_n = min(len(logical_valid), num_selected if r != 3 else 5)
            for j in range(use_n):
                selected_tokens[r, j] = logical_valid[j]

        q = torch.randn(num_rows, num_q_heads, head_dim, device="cuda", dtype=torch.bfloat16) * 0.4
        scale = head_dim**-0.5

        # Build exact FP32 attention reference using unpacked NVFP4 K/V values.
        group_size = num_q_heads // num_kv_heads
        ref_out = torch.zeros(num_rows, num_q_heads, head_dim, dtype=torch.float32)
        q_cpu = q.to(torch.float16).float().cpu()
        sel_cpu = selected_tokens.cpu().tolist()
        for r in range(num_rows):
            req = int(token_to_req[r].item())
            for kvh in range(num_kv_heads):
                k_list, v_list = [], []
                for tok in sel_cpu[r]:
                    if tok < 0:
                        continue
                    lp, off = divmod(tok, page_size)
                    if lp >= page_table_width or bt_cpu[req][lp] < 0:
                        continue
                    phys_slot = bt_cpu[req][lp] * page_size + off
                    k_list.append(k_deq_map[(phys_slot, kvh)])
                    v_list.append(v_deq_map[(phys_slot, kvh)])
                if not k_list:
                    continue
                k_mat = torch.tensor(k_list, dtype=torch.float32)
                v_mat = torch.tensor(v_list, dtype=torch.float32)
                for g_i in range(group_size):
                    qh = kvh * group_size + g_i
                    scores = (q_cpu[r, qh] @ k_mat.T) * scale
                    probs = torch.softmax(scores, dim=-1)
                    ref_out[r, qh] = probs @ v_mat
        ref_out = ref_out.cuda()

        for native_e2m1 in native_modes:
            out_gpu = torch.full_like(q, float("nan"))
            qsa_nvfp4_decode_sm120(
                q,
                k_cache,
                v_cache,
                selected_tokens,
                block_table,
                token_to_req,
                out_gpu,
                softmax_scale=scale,
                native_e2m1=native_e2m1,
            )
            assert torch.isfinite(out_gpu).all()
            assert torch.equal(out_gpu[4], torch.zeros_like(out_gpu[4]))
            torch.testing.assert_close(out_gpu.float(), ref_out, rtol=2e-2, atol=2e-2)

    # Reject non-power-of-2 head_dim upfront.
    try:
        qsa_store_nvfp4_kv_sm120(
            torch.zeros(2, 16, 2, nvfp4_qsa_row_bytes(96), device="cuda", dtype=torch.uint8),
            torch.tensor([0], device="cuda", dtype=torch.int32),
            torch.randn(1, 2, 96, device="cuda", dtype=torch.bfloat16),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for non-power-of-2 head_dim=96")

    print(
        f"[pass] nvfp4_qsa_kv_gpu: D=(64,128), num_blocks=7, NUM_SELECTED=37, "
        f"multi-req GQA, native_modes={native_modes}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=str, default=None, help="Optional wheel path to hash/log")
    args = parser.parse_args()

    cc = check_wheel_and_device_identity(args.wheel)
    check_nvfp4_draft_lm_head_gpu(cc)
    check_gdn_replayssm_gpu()
    check_uint2_state4_copy_gpu()
    check_nvfp4_qsa_kv_store_and_decode_gpu(cc)
    print("ALL vLLM-0.36 SM120 GPU checks passed")


if __name__ == "__main__":
    main()
