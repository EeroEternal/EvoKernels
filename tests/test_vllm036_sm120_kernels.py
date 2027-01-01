"""CPU-only pure-Python unit tests for vLLM-0.36 Qwen4Exp & GDN SM120 kernel modules.

Runs inside `./scripts/ci_linux.sh`'s isolated CPython venv with zero external
dependencies (no NumPy, PyTorch, or CUDA required).
"""

from __future__ import annotations

import math
import random
import unittest

from evokernels.sm120.gdn_replayssm import (
    LO_SCALE,
    LO_UNSCALE,
    ReplaySsmRingConfig,
    ReplaySsmSlotState,
    UINT2_STATE4_CUDA_SOURCE,
    advance_replayssm_trackers,
    check_uint2_state4_alignment,
    gdn_replayssm_materialize_reference,
    gdn_replayssm_verify_reference,
    gdn_sequential_reference,
    pack_uint2_bf16_state4,
    pack_uint2_fp16_state4,
    round_bf16,
    round_fp16,
    split_hi_lo_dot_fp16,
    split_hi_lo_fp16,
    unpack_uint2_bf16_state4,
    unpack_uint2_fp16_state4,
)
from evokernels.sm120.monokernel_contract import (
    MonokernelDeployment,
    MonokernelSpec,
    QWEN4_35B_GFX950_SPLIT_MONOKERNEL_SPEC,
    QWEN4_35B_REQUIRED_SHAPES,
    QWEN4_35B_SM120_FULL_MONOKERNEL_SPEC,
    QWEN4_35B_SM120_SPLIT_MONOKERNEL_SPEC,
    assert_monokernel_supported,
    should_use_monokernel,
    unsupported_reasons,
)
from evokernels.sm120.nvfp4_qsa_kv import (
    E2M1_MAGNITUDES,
    FP4_E2M1_MAX,
    FP8_E4M3_MAX,
    FP8_E4M3_MIN_SUBNORMAL,
    NVFP4_GROUP_SIZE,
    decode_e2m1_nibble,
    dequantize_nvfp4_draft_lm_head,
    encode_e2m1_nibble,
    float_to_fp8_e4m3fn,
    fp8_e4m3fn_to_float,
    nvfp4_draft_lm_head_forward_reference,
    nvfp4_qsa_row_bytes,
    pack_e2m1_pair,
    pack_nvfp4_qsa_kv_block,
    pack_nvfp4_qsa_kv_row,
    quantize_nvfp4_draft_lm_head,
    select_draft_lm_head_block_k,
    unpack_e2m1_pair,
    unpack_nvfp4_qsa_kv_block,
    unpack_nvfp4_qsa_kv_row,
)
from evokernels.sm120.skinny_gemm_plans import (
    DualCacheEvidence,
    QWEN4_SM120_SKINNY_GEMM_PLANS,
    SkinnyGemmPlan,
    check_cublaslt_bf16_output_alignment,
    cublaslt_bf16_compute_dtype,
    padded_lm_head_vocab_size,
    select_gemm_dispatch,
    select_skinny_gemm_plan,
    sm120_lm_head_needs_cublaslt_bias_route,
)


def _rand_vec(rng: random.Random, n: int, scale: float = 0.5) -> list[float]:
    return [rng.gauss(0.0, scale) for _ in range(n)]


def _max_abs_diff_3d(a: list[list[list[float]]], b: list[list[list[float]]]) -> float:
    diff = 0.0
    for xa, xb in zip(a, b):
        for ya, yb in zip(xa, xb):
            for za, zb in zip(ya, yb):
                d = abs(za - zb)
                if d > diff:
                    diff = d
    return diff


class GdnReplaySsmTests(unittest.TestCase):
    def test_hi_lo_fp16_split_preserves_22bit_precision_for_small_values(self) -> None:
        self.assertEqual(LO_SCALE, 2048.0)
        self.assertEqual(LO_UNSCALE, 1.0 / 2048.0)
        # Below |x| = 2^-3, unscaled FP16 residual underflows to 0, whereas scaled
        # `LO_SCALE = 2048` retains ~22 bits of precision down to |x| = 2^-14.
        for x in (1e-4, -3.1415926e-4, 2.0**-12 * 1.3751, 0.1234567, -17.891234):
            hi, lo = split_hi_lo_fp16(x)
            reconstructed = hi + lo * LO_UNSCALE
            rel_err = abs(reconstructed - x) / max(abs(x), 1e-30)
            self.assertLess(rel_err, 2.0**-19, f"Unexpected split error for x={x}")

        # Verify scaled hi+lo dot beats naive FP16 dot by orders of magnitude on small states.
        rng = random.Random(20260401)
        lhs = _rand_vec(rng, 32, scale=2.0**-8)
        rhs = _rand_vec(rng, 32, scale=2.0**-8)
        exact = sum(a * b for a, b in zip(lhs, rhs))
        hilo = split_hi_lo_dot_fp16(lhs, rhs)
        naive_fp16 = sum(round_fp16(a) * round_fp16(b) for a, b in zip(lhs, rhs))
        self.assertLess(abs(hilo - exact), abs(naive_fp16 - exact) * 0.05 + 1e-11)

    def test_uint2_vectorized_state4_pack_unpack_and_alignment_guards(self) -> None:
        self.assertIn("reinterpret_cast<const uint2*>", UINT2_STATE4_CUDA_SOURCE)
        self.assertIn("reinterpret_cast<uint2*>", UINT2_STATE4_CUDA_SOURCE)
        vals = (0.125, -1.75, 3.140625, -0.0078125)
        raw_bf16 = pack_uint2_bf16_state4(vals)
        got_bf16 = unpack_uint2_bf16_state4(raw_bf16)
        self.assertEqual(got_bf16, tuple(round_bf16(v) for v in vals))

        raw_fp16 = pack_uint2_fp16_state4(vals)
        got_fp16 = unpack_uint2_fp16_state4(raw_fp16)
        self.assertEqual(got_fp16, tuple(round_fp16(v) for v in vals))

        # Alignment checks accept valid 8-byte aligned pointers and K % 4 == 0.
        check_uint2_state4_alignment(0x1000, 128, element_size=2, row_stride_elems=128)
        with self.assertRaises(ValueError):
            check_uint2_state4_alignment(0x1002, 128, element_size=2)
        with self.assertRaises(ValueError):
            check_uint2_state4_alignment(0x1000, 130, element_size=2)
        with self.assertRaises(ValueError):
            check_uint2_state4_alignment(0x1000, 128, element_size=4)
        with self.assertRaises(ValueError):
            check_uint2_state4_alignment(0x1000, 128, element_size=2, row_stride_elems=126)

    def test_ring_config_and_tracker_advancement_scenarios(self) -> None:
        cfg = ReplaySsmRingConfig(logical_window=6, max_query_len=4)
        self.assertEqual(cfg.ring_size, 11)  # R = B + 1 + T = 6 + 1 + 4

        # 1) All-accept without flush.
        t1 = advance_replayssm_trackers(
            0, 0, query_len=4, num_accepted=4, logical_window=6, ring_size=11
        )
        self.assertEqual((t1.ring_start, t1.num_committed, t1.flushed), (0, 4, False))

        # 2) First-reject (only root token accepted, triggers flush since 4 + 4 = 8 > 6).
        t2 = advance_replayssm_trackers(
            t1.ring_start,
            t1.num_committed,
            query_len=4,
            num_accepted=1,
            logical_window=6,
            ring_size=11,
        )
        self.assertEqual((t2.ring_start, t2.num_committed, t2.flushed), (4, 1, True))

        # 3) Mid-reject (2 of 4 accepted, no flush since 1 + 4 = 5 <= 6).
        t3 = advance_replayssm_trackers(
            t2.ring_start,
            t2.num_committed,
            query_len=4,
            num_accepted=2,
            logical_window=6,
            ring_size=11,
        )
        self.assertEqual((t3.ring_start, t3.num_committed, t3.flushed), (4, 3, False))

        # 4) Wraparound across R = 11 over repeated flushes.
        t4 = advance_replayssm_trackers(
            t3.ring_start,
            t3.num_committed,
            query_len=4,
            num_accepted=3,
            logical_window=6,
            ring_size=11,
        )
        self.assertEqual((t4.ring_start, t4.num_committed, t4.flushed), (7, 3, True))
        t5 = advance_replayssm_trackers(
            t4.ring_start,
            t4.num_committed,
            query_len=4,
            num_accepted=4,
            logical_window=6,
            ring_size=11,
        )
        self.assertEqual((t5.ring_start, t5.num_committed, t5.flushed), (10, 4, True))
        t6 = advance_replayssm_trackers(
            t5.ring_start,
            t5.num_committed,
            query_len=4,
            num_accepted=2,
            logical_window=6,
            ring_size=11,
        )
        # (10 + 4) % 11 == 3 -> wrapped cleanly!
        self.assertEqual((t6.ring_start, t6.num_committed, t6.flushed), (3, 2, True))

    def test_replayssm_matches_sequential_across_accept_reject_flush_and_wraparound(
        self,
    ) -> None:
        rng = random.Random(20261227)
        n_h, n_hv, k_dim, v_dim = 2, 4, 8, 6
        logical_window, max_q = 5, 4
        ring_cfg = ReplaySsmRingConfig(logical_window=logical_window, max_query_len=max_q)

        a_log = [rng.uniform(-1.5, 0.2) for _ in range(n_hv)]
        dt_bias = [rng.uniform(-0.3, 0.3) for _ in range(n_hv)]
        init_h0 = [
            [_rand_vec(rng, k_dim, scale=0.15) for _ in range(v_dim)]
            for _ in range(n_hv)
        ]

        # Sequence of (query_len, num_accepted) rounds exercising:
        # all-accept, first-reject, mid-reject, multi-round partial accept,
        # multiple checkpoint flushes, and full ring wraparound (R = 10).
        rounds = [
            (4, 4),  # all-accept (committed: 0 -> 4)
            (4, 1),  # flush + first-reject (ring_start: 0 -> 4, committed: 1)
            (4, 2),  # mid-reject, no flush (committed: 1 -> 3)
            (3, 2),  # flush + partial accept (ring_start: 4 -> 7, committed: 2)
            (4, 3),  # flush + wraparound (ring_start: 7 -> 9, committed: 3)
            (4, 4),  # flush + wraparound past 0 (ring_start: 9 -> 2, committed: 4)
            (2, 1),  # flush + first-reject (ring_start: 2 -> 6, committed: 1)
            (4, 4),  # all-accept no flush (committed: 1 -> 5)
            (1, 1),  # flush at exact B+1 (ring_start: 6 -> 1, committed: 1)
        ]

        for use_hi_lo in (False, True):
            with self.subTest(use_hi_lo=use_hi_lo):
                slot = ReplaySsmSlotState.zeros(
                    num_k_heads=n_h,
                    num_v_heads=n_hv,
                    head_k_dim=k_dim,
                    head_v_dim=v_dim,
                    ring_size=ring_cfg.ring_size,
                )
                slot.h0 = [
                    [list(row) for row in head] for head in init_h0
                ]

                accepted_q: list[list[list[float]]] = []
                accepted_k: list[list[list[float]]] = []
                accepted_v: list[list[list[float]]] = []
                accepted_a: list[list[float]] = []
                accepted_b: list[list[float]] = []
                accepted_outputs: list[list[list[float]]] = []

                flush_count = 0
                wrapped = False

                for q_len, num_accepted in rounds:
                    q_step = [[_rand_vec(rng, k_dim, 0.5) for _ in range(n_h)] for _ in range(q_len)]
                    k_step = [[_rand_vec(rng, k_dim, 0.5) for _ in range(n_h)] for _ in range(q_len)]
                    v_step = [[_rand_vec(rng, v_dim, 0.5) for _ in range(n_hv)] for _ in range(q_len)]
                    a_step = [[rng.uniform(-1.0, 1.0) for _ in range(n_hv)] for _ in range(q_len)]
                    b_step = [[rng.uniform(-1.0, 1.0) for _ in range(n_hv)] for _ in range(q_len)]

                    prev_start = slot.ring_start
                    outs, flushed = gdn_replayssm_verify_reference(
                        q=q_step,
                        k=k_step,
                        v=v_step,
                        a=a_step,
                        b=b_step,
                        a_log=a_log,
                        dt_bias=dt_bias,
                        slot=slot,
                        logical_window=logical_window,
                        use_hi_lo_fp16=use_hi_lo,
                    )
                    tracker = advance_replayssm_trackers(
                        slot.ring_start,
                        slot.num_committed,
                        query_len=q_len,
                        num_accepted=num_accepted,
                        logical_window=logical_window,
                        ring_size=ring_cfg.ring_size,
                    )
                    self.assertEqual(flushed, tracker.flushed)
                    if flushed:
                        flush_count += 1
                        if tracker.ring_start < prev_start:
                            wrapped = True
                    slot.ring_start = tracker.ring_start
                    slot.num_committed = tracker.num_committed

                    # Record only accepted tokens for ground-truth sequential comparison.
                    accepted_q.extend(q_step[:num_accepted])
                    accepted_k.extend(k_step[:num_accepted])
                    accepted_v.extend(v_step[:num_accepted])
                    accepted_a.extend(a_step[:num_accepted])
                    accepted_b.extend(b_step[:num_accepted])
                    accepted_outputs.extend(outs[:num_accepted])

                self.assertGreaterEqual(flush_count, 5)
                self.assertTrue(wrapped, "Expected ring_start wraparound during test")

                ref_outputs, ref_state = gdn_sequential_reference(
                    q=accepted_q,
                    k=accepted_k,
                    v=accepted_v,
                    a=accepted_a,
                    b=accepted_b,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    h0=init_h0,
                )
                mat_state = gdn_replayssm_materialize_reference(
                    slot, use_hi_lo_fp16=use_hi_lo
                )
                tol = 5e-5 if use_hi_lo else 1e-6
                self.assertLess(_max_abs_diff_3d(accepted_outputs, ref_outputs), tol)
                self.assertLess(_max_abs_diff_3d(mat_state, ref_state), tol)


class SkinnyGemmPlansTests(unittest.TestCase):
    def test_all_registered_sm120_plans_have_valid_dual_cache_evidence(self) -> None:
        self.assertGreaterEqual(len(QWEN4_SM120_SKINNY_GEMM_PLANS), 10)
        for (n, k), m_map in QWEN4_SM120_SKINNY_GEMM_PLANS.items():
            for m, plan in m_map.items():
                self.assertEqual(plan.num_rows, m)
                self.assertTrue(plan.evidence.is_admissible)
                self.assertGreater(plan.evidence.hot_l2_speedup, 1.0)
                self.assertGreater(plan.evidence.cold_l2_flush_speedup, 1.0)
                selected = select_skinny_gemm_plan(n, k, m, row_stride=k, arch="sm_120")
                self.assertEqual(selected, plan)

    def test_selector_rejects_unmeasured_shapes_misaligned_strides_and_bad_evidence(
        self,
    ) -> None:
        # Unmeasured (N, K) or unmeasured M -> None.
        self.assertIsNone(select_skinny_gemm_plan(777, 2048, 2, row_stride=2048, arch="sm_120"))
        self.assertIsNone(select_skinny_gemm_plan(64, 2048, 1, row_stride=2048, arch="sm_120"))
        self.assertIsNone(select_skinny_gemm_plan(64, 2048, 5, row_stride=2048, arch="sm_120"))
        self.assertIsNone(select_skinny_gemm_plan(12288, 2048, 8, row_stride=2048, arch="sm_120"))

        # Misaligned row_stride, short row_stride, or misaligned data_ptr -> None.
        self.assertIsNone(select_skinny_gemm_plan(64, 2048, 2, row_stride=2050, arch="sm_120"))
        self.assertIsNone(select_skinny_gemm_plan(64, 2048, 2, row_stride=1024, arch="sm_120"))
        self.assertIsNone(
            select_skinny_gemm_plan(64, 2048, 2, row_stride=2048, arch="sm_120", data_ptr=2)
        )

        # Non-SM120 arch or batch_invariant=True -> None.
        self.assertIsNone(select_skinny_gemm_plan(64, 2048, 2, row_stride=2048, arch="sm_90"))
        self.assertIsNone(
            select_skinny_gemm_plan(64, 2048, 2, row_stride=2048, arch="sm_120", batch_invariant=True)
        )
        # Tuple arch normalization works.
        self.assertIsNotNone(
            select_skinny_gemm_plan(248320, 2048, 4, row_stride=2048, arch=(12, 0))
        )

        # Reject hot-only, cold-only, or synthetic evidence.
        for bad_ev in (
            DualCacheEvidence(hot_l2_speedup=1.30, cold_l2_flush_speedup=0.98),
            DualCacheEvidence(hot_l2_speedup=0.99, cold_l2_flush_speedup=1.20),
            DualCacheEvidence(
                hot_l2_speedup=1.50, cold_l2_flush_speedup=1.40, source="synthetic"
            ),
        ):
            self.assertFalse(bad_ev.is_admissible)
            bad_table = {
                (64, 2048): {
                    2: SkinnyGemmPlan(
                        num_rows=2,
                        block_size=64,
                        outputs_per_block=1,
                        vector_width=4,
                        static_k=2048,
                        evidence=bad_ev,
                    )
                }
            }
            self.assertIsNone(
                select_skinny_gemm_plan(
                    64, 2048, 2, row_stride=2048, arch="sm_120", plans=bad_table
                )
            )

    def test_lm_head_padding_and_cublaslt_zero_bias_route(self) -> None:
        self.assertEqual(padded_lm_head_vocab_size(248300, tp_size=1), 248320)
        self.assertEqual(padded_lm_head_vocab_size(248300, tp_size=2), 248320)
        self.assertEqual(padded_lm_head_vocab_size(248300, tp_size=8), 248320)

        self.assertFalse(sm120_lm_head_needs_cublaslt_bias_route(248320, 2048, 16, "sm_120"))
        self.assertTrue(sm120_lm_head_needs_cublaslt_bias_route(248320, 2048, 17, "sm_120"))
        self.assertTrue(sm120_lm_head_needs_cublaslt_bias_route(248320, 2048, 127, "sm_120"))
        self.assertFalse(sm120_lm_head_needs_cublaslt_bias_route(248320, 2048, 128, "sm_120"))
        self.assertFalse(sm120_lm_head_needs_cublaslt_bias_route(248320, 2048, 32, "sm_90"))

        mode_skinny, plan = select_gemm_dispatch(248320, 2048, 4, row_stride=2048, arch="sm_120")
        self.assertEqual(mode_skinny, "skinny_gemm")
        self.assertIsNotNone(plan)
        mode_lt, plan_lt = select_gemm_dispatch(248320, 2048, 32, row_stride=2048, arch="sm_120")
        self.assertEqual(mode_lt, "cublaslt_zero_bias")
        self.assertIsNone(plan_lt)
        mode_std, plan_std = select_gemm_dispatch(248320, 2048, 128, row_stride=2048, arch="sm_120")
        self.assertEqual(mode_std, "standard_gemm")
        self.assertIsNone(plan_std)

    def test_dtype_epilogue_and_replay_output_alignment_guards(self) -> None:
        # FlashInfer #11230 class: same MNK and same 2-byte element_size, but FP16 output
        # or input/weight/epilogue mismatch MUST NOT reuse a BF16/none plan.
        self.assertIsNotNone(
            select_skinny_gemm_plan(
                64,
                2048,
                2,
                row_stride=2048,
                arch="sm_120",
                input_dtype="torch.bfloat16",
                weight_dtype="bfloat16",
                output_dtype="bf16",
                epilogue="none",
            )
        )
        for kwargs in (
            dict(output_dtype="fp16"),
            dict(output_dtype="torch.float16"),
            dict(input_dtype="fp16"),
            dict(weight_dtype="fp16"),
            dict(accum_dtype="bf16"),
            dict(epilogue="bias"),
            dict(output_dtype="unknown_dtype"),
            dict(epilogue="unknown_epilogue"),
            dict(element_size=4),
            dict(out_element_size=4),
        ):
            self.assertIsNone(
                select_skinny_gemm_plan(64, 2048, 2, row_stride=2048, arch="sm_120", **kwargs),
                f"expected fallback None for {kwargs}",
            )
        self.assertEqual(
            select_gemm_dispatch(
                248320, 2048, 32, row_stride=2048, arch="sm_120", output_dtype="fp16"
            ),
            ("standard_gemm", None),
        )
        self.assertEqual(
            select_gemm_dispatch(
                248320, 2048, 32, row_stride=2048, arch="sm_120", epilogue="bias"
            ),
            ("standard_gemm", None),
        )

        # Replay pointer & output-row alignment checks on skinny GEMM and cuBLASLt routes.
        for bad_align in (
            dict(weight_ptr=2),
            dict(weight_row_stride=2050),
            dict(weight_row_stride=1024),
            dict(out_ptr=2),
            dict(out_ptr=8),
            dict(out_stride=66),
            dict(out_stride=32),
        ):
            self.assertIsNone(
                select_skinny_gemm_plan(64, 2048, 2, row_stride=2048, arch="sm_120", **bad_align),
                f"expected fallback None for bad alignment {bad_align}",
            )
        self.assertEqual(
            select_gemm_dispatch(
                248320, 2048, 32, row_stride=2048, arch="sm_120", out_ptr=8
            ),
            ("standard_gemm", None),
        )
        self.assertEqual(
            select_gemm_dispatch(
                248320, 2048, 32, row_stride=2048, arch="sm_120", out_stride=248322
            ),
            ("standard_gemm", None),
        )
        # M=32 cuBLASLt fallback must also enforce weight_row_stride, element_size, and out_element_size.
        self.assertEqual(
            select_gemm_dispatch(
                248320,
                2048,
                32,
                row_stride=2048,
                arch="sm_120",
                element_size=2,
                out_element_size=2,
                weight_row_stride=2048,
                out_stride=248320,
            ),
            ("cublaslt_zero_bias", None),
        )
        for bad_lt in (
            dict(weight_row_stride=1),
            dict(weight_row_stride=2049),
            dict(weight_row_stride=2050),
            dict(element_size=4),
            dict(out_element_size=4),
            dict(weight_ptr=8),
            dict(data_ptr=8),
            dict(row_stride=2050),
        ):
            lt_kwargs = dict(row_stride=2048)
            lt_kwargs.update(bad_lt)
            self.assertEqual(
                select_gemm_dispatch(
                    248320, 2048, 32, arch="sm_120", **lt_kwargs
                ),
                ("standard_gemm", None),
                f"expected standard_gemm fallback for bad cuBLASLt args {bad_lt}",
            )

        # FlashInfer #11588 (NVBug 7195053): BF16 output writes BF16 directly (needs N % 8 == 0),
        # while FP16 output stages via FP32 (needs N % 4 == 0, so N=12 is valid for FP16, invalid for BF16).
        self.assertEqual(cublaslt_bf16_compute_dtype("bf16"), "bf16")
        self.assertEqual(cublaslt_bf16_compute_dtype("fp16"), "fp32")
        self.assertEqual(cublaslt_bf16_compute_dtype("fp32"), "fp32")
        self.assertFalse(check_cublaslt_bf16_output_alignment(12, "bf16"))
        self.assertTrue(check_cublaslt_bf16_output_alignment(16, "bf16"))
        self.assertTrue(check_cublaslt_bf16_output_alignment(12, "fp16"))
        self.assertFalse(check_cublaslt_bf16_output_alignment(10, "fp16"))
        self.assertFalse(check_cublaslt_bf16_output_alignment(16, "bf16", out_ptr=8))
        self.assertFalse(check_cublaslt_bf16_output_alignment(16, "bf16", out_stride=20))


class Nvfp4QsaKvAndDraftLmHeadTests(unittest.TestCase):
    def test_fp8_e4m3fn_and_e2m1_exact_roundtrip_and_rne_ties(self) -> None:
        # All 127 non-negative finite FP8 E4M3FN values round-trip bit-exactly.
        for code in range(0x00, 0x7F):
            val = fp8_e4m3fn_to_float(code)
            self.assertEqual(float_to_fp8_e4m3fn(val), code)
            if code > 0:
                self.assertEqual(float_to_fp8_e4m3fn(-val), code | 0x80)
        self.assertEqual(fp8_e4m3fn_to_float(0x7E), FP8_E4M3_MAX)
        self.assertEqual(fp8_e4m3fn_to_float(0x01), FP8_E4M3_MIN_SUBNORMAL)
        self.assertTrue(math.isnan(fp8_e4m3fn_to_float(0x7F)))
        self.assertEqual(float_to_fp8_e4m3fn(float("nan")), 0x7F)
        self.assertEqual(float_to_fp8_e4m3fn(1e6), 0x7E)

        # All 16 E2M1 nibbles round-trip bit-exactly.
        for nib in range(16):
            val = decode_e2m1_nibble(nib)
            if val == 0.0 and (nib & 0x08):
                val = -0.0
            self.assertEqual(encode_e2m1_nibble(val, scale=1.0), nib)
        self.assertEqual(E2M1_MAGNITUDES[-1], FP4_E2M1_MAX)

        # Exact RNE midpoint tie checks at scale=1.0:
        # 0.25 -> 0.0 (even code 0), 0.75 -> 1.0 (even code 2),
        # 1.25 -> 1.0 (even code 2), 1.75 -> 2.0 (even code 4),
        # 2.5  -> 2.0 (even code 4), 3.5  -> 4.0 (even code 6),
        # 5.0  -> 4.0 (even code 6).
        tie_expectations = (
            (0.25, 0.0),
            (0.75, 1.0),
            (1.25, 1.0),
            (1.75, 2.0),
            (2.5, 2.0),
            (3.5, 4.0),
            (5.0, 4.0),
        )
        for mid, want in tie_expectations:
            self.assertEqual(decode_e2m1_nibble(encode_e2m1_nibble(mid, scale=1.0)), want)
            self.assertEqual(decode_e2m1_nibble(encode_e2m1_nibble(-mid, scale=1.0)), -want)

        self.assertEqual(unpack_e2m1_pair(pack_e2m1_pair(3, 12)), (3, 12))

    def test_qsa_kv_row_and_block_pack_unpack_accuracy(self) -> None:
        head_dim = 128
        self.assertEqual(nvfp4_qsa_row_bytes(head_dim), 72)  # 64 + 8 bytes

        # Representable E2M1 grid values scaled by exact E4M3 powers of 2 round-trip identically!
        exact_row = [
            E2M1_MAGNITUDES[i % 8] * (1.0 if i % 2 == 0 else -1.0) * (2.0 ** ((i // 16) - 3))
            for i in range(head_dim)
        ]
        packed = pack_nvfp4_qsa_kv_row(exact_row)
        self.assertEqual(len(packed), 72)
        unpacked = unpack_nvfp4_qsa_kv_row(packed, head_dim)
        for got, want in zip(unpacked, exact_row):
            self.assertAlmostEqual(got, want, places=6)

        # Tensor-scale round-trip and random Gaussian block accuracy (SQNR / relative L2).
        rng = random.Random(20260505)
        block = [_rand_vec(rng, head_dim, scale=1.2) for _ in range(16)]
        packed_block = pack_nvfp4_qsa_kv_block(block, tensor_scale=2.0)
        unpacked_block = unpack_nvfp4_qsa_kv_block(packed_block, head_dim, tensor_scale=2.0)

        err_sq = 0.0
        sig_sq = 0.0
        for row_ref, row_got in zip(block, unpacked_block):
            for a, b in zip(row_ref, row_got):
                err_sq += (a - b) ** 2
                sig_sq += a ** 2
        rel_l2 = math.sqrt(err_sq / sig_sq)
        self.assertLess(rel_l2, 0.12)

        with self.assertRaises(ValueError):
            nvfp4_qsa_row_bytes(130)
        with self.assertRaises(ValueError):
            unpack_nvfp4_qsa_kv_row(b"\x00" * 10, head_dim)

    def test_nvfp4_draft_lm_head_quantization_and_projection_accuracy(self) -> None:
        rng = random.Random(20260606)
        vocab, hidden_dim, batch = 24, 64, 3
        weight = [_rand_vec(rng, hidden_dim, scale=0.25) for _ in range(vocab)]
        hidden = [_rand_vec(rng, hidden_dim, scale=0.8) for _ in range(batch)]

        qweight = quantize_nvfp4_draft_lm_head(weight)
        self.assertEqual(qweight.vocab_size, vocab)
        self.assertEqual(qweight.hidden_size, hidden_dim)
        self.assertEqual(len(qweight.packed_weight[0]), hidden_dim // 2)
        self.assertEqual(len(qweight.block_scales[0]), hidden_dim // NVFP4_GROUP_SIZE)
        # Compression check: 9/16 bytes per weight vs 2 bytes for BF16 (~3.55x smaller).
        bf16_bytes = vocab * hidden_dim * 2
        self.assertLess(qweight.nbytes, bf16_bytes * 0.35)

        deq = dequantize_nvfp4_draft_lm_head(qweight)
        w_err_sq = sum(
            (weight[v][k] - deq[v][k]) ** 2
            for v in range(vocab)
            for k in range(hidden_dim)
        )
        w_sig_sq = sum(weight[v][k] ** 2 for v in range(vocab) for k in range(hidden_dim))
        self.assertLess(math.sqrt(w_err_sq / w_sig_sq), 0.12)

        ref_logits = [
            [sum(hidden[m][k] * weight[v][k] for k in range(hidden_dim)) for v in range(vocab)]
            for m in range(batch)
        ]
        q_logits = nvfp4_draft_lm_head_forward_reference(hidden, qweight)
        # Cosine similarity between exact and NVFP4 draft logits must be high (>0.985).
        for m in range(batch):
            dot = sum(a * b for a, b in zip(ref_logits[m], q_logits[m]))
            n_ref = math.sqrt(sum(a * a for a in ref_logits[m]))
            n_q = math.sqrt(sum(b * b for b in q_logits[m]))
            cos = dot / (n_ref * n_q)
            self.assertGreater(cos, 0.985)

    def test_select_draft_lm_head_block_k_always_power_of_two_and_validates(
        self,
    ) -> None:
        valid_dims = (16, 32, 48, 64, 96, 112, 128, 144, 256, 2048, 2560)
        for hidden_dim in valid_dims:
            block_k = select_draft_lm_head_block_k(hidden_dim)
            self.assertGreaterEqual(block_k, 32)
            self.assertEqual(block_k & (block_k - 1), 0, f"BLOCK_K={block_k} not power of 2")
            half_k = block_k // 2
            groups = block_k // NVFP4_GROUP_SIZE
            self.assertEqual(half_k & (half_k - 1), 0)
            self.assertEqual(groups & (groups - 1), 0)
            self.assertGreaterEqual(half_k, 16)
            self.assertGreaterEqual(groups, 2)
        self.assertEqual(select_draft_lm_head_block_k(16), 32)
        self.assertEqual(select_draft_lm_head_block_k(32), 32)
        self.assertEqual(select_draft_lm_head_block_k(48), 64)
        self.assertEqual(select_draft_lm_head_block_k(64), 64)
        self.assertEqual(select_draft_lm_head_block_k(96), 128)
        self.assertEqual(select_draft_lm_head_block_k(144), 128)
        self.assertEqual(select_draft_lm_head_block_k(2048), 128)

        for bad_dim in (-16, 0, 1, 8, 15, 17, 24, 33, 100):
            with self.assertRaises(ValueError, msg=f"Should reject hidden_dim={bad_dim}"):
                select_draft_lm_head_block_k(bad_dim)

    def test_nvfp4_draft_lm_head_and_qsa_kv_across_k_dims_vocab_tails_and_batches(
        self,
    ) -> None:
        rng = random.Random(20260707)
        all_k_dims = (16, 32, 48, 64, 96, 112, 128, 144, 256, 2048, 2560)
        for hidden_dim in all_k_dims:
            # Verify QSA KV pack/unpack exactness on grid-aligned values for every K.
            exact_row = [
                E2M1_MAGNITUDES[i % 8] * (1.0 if i % 2 == 0 else -1.0) * (2.0 ** (((i // 16) % 5) - 2))
                for i in range(hidden_dim)
            ]
            packed = pack_nvfp4_qsa_kv_row(exact_row)
            self.assertEqual(len(packed), nvfp4_qsa_row_bytes(hidden_dim))
            unpacked = unpack_nvfp4_qsa_kv_row(packed, hidden_dim)
            for got, want in zip(unpacked, exact_row):
                self.assertAlmostEqual(got, want, places=6)

            # Verify NVFP4 draft lm_head projection across every K dimension.
            vocab = 4 if hidden_dim >= 2048 else 17
            batch = 2 if hidden_dim >= 2048 else 3
            weight = [_rand_vec(rng, hidden_dim, scale=0.25) for _ in range(vocab)]
            hidden = [_rand_vec(rng, hidden_dim, scale=0.8) for _ in range(batch)]
            qw = quantize_nvfp4_draft_lm_head(weight)
            self.assertEqual(qw.hidden_size, hidden_dim)
            self.assertEqual(len(qw.packed_weight[0]), hidden_dim // 2)
            self.assertEqual(len(qw.block_scales[0]), hidden_dim // NVFP4_GROUP_SIZE)
            deq = dequantize_nvfp4_draft_lm_head(qw)
            q_logits = nvfp4_draft_lm_head_forward_reference(hidden, qw)
            for m in range(batch):
                for v in range(vocab):
                    expected = sum(hidden[m][k] * deq[v][k] for k in range(hidden_dim))
                    self.assertAlmostEqual(q_logits[m][v], expected, places=9)

        # Verify non-multiple-of-BLOCK_V vocab tails and multi-row batches.
        for vocab in (1, 17, 33, 65, 100):
            hidden_dim = 48
            weight = [_rand_vec(rng, hidden_dim, scale=0.2) for _ in range(vocab)]
            qw = quantize_nvfp4_draft_lm_head(weight)
            deq = dequantize_nvfp4_draft_lm_head(qw)
            for batch in (1, 3, 7, 16):
                hidden = [_rand_vec(rng, hidden_dim, scale=0.5) for _ in range(batch)]
                q_logits = nvfp4_draft_lm_head_forward_reference(hidden, qw)
                self.assertEqual(len(q_logits), batch)
                self.assertEqual(len(q_logits[0]), vocab)
                for m in range(batch):
                    for v in range(vocab):
                        expected = sum(hidden[m][k] * deq[v][k] for k in range(hidden_dim))
                        self.assertAlmostEqual(q_logits[m][v], expected, places=9)


class MonokernelContractTests(unittest.TestCase):
    def _valid_sm120_deployment(self, **overrides) -> MonokernelDeployment:
        params = dict(
            arch="sm_120",
            compute_units=170,
            tp_size=1,
            pp_size=1,
            dp_size=1,
            enable_expert_parallel=False,
            use_sequence_parallel_hc=False,
            use_replayssm=False,
            spec_method="mtp",
            num_speculative_tokens=3,
            max_model_len=131072,
            quant_mode="nvfp4",
            model_dtype="bfloat16",
            kv_cache_dtype="nvfp4",
            enabled_features=frozenset(),
            model_shapes=dict(QWEN4_35B_REQUIRED_SHAPES),
        )
        params.update(overrides)
        return MonokernelDeployment(**params)

    def test_valid_deployments_pass_split_and_full_specs(self) -> None:
        dep = self._valid_sm120_deployment()
        self.assertEqual(unsupported_reasons(dep, QWEN4_35B_SM120_SPLIT_MONOKERNEL_SPEC), [])
        self.assertEqual(unsupported_reasons(dep, QWEN4_35B_SM120_FULL_MONOKERNEL_SPEC), [])
        assert_monokernel_supported(dep, QWEN4_35B_SM120_SPLIT_MONOKERNEL_SPEC)
        assert_monokernel_supported(dep, QWEN4_35B_SM120_FULL_MONOKERNEL_SPEC)

        gfx_dep = self._valid_sm120_deployment(
            arch="gfx950", compute_units=256, quant_mode="mxfp4"
        )
        self.assertEqual(
            unsupported_reasons(gfx_dep, QWEN4_35B_GFX950_SPLIT_MONOKERNEL_SPEC), []
        )

    def test_startup_refusal_lists_every_incompatibility_without_short_circuit(self) -> None:
        bad_shapes = dict(QWEN4_35B_REQUIRED_SHAPES)
        bad_shapes["hidden_size"] = 2560
        bad_shapes["num_experts"] = 128
        bad_dep = self._valid_sm120_deployment(
            arch="sm_90",
            compute_units=96,
            tp_size=2,
            pp_size=2,
            dp_size=2,
            enable_expert_parallel=True,
            use_sequence_parallel_hc=True,
            use_replayssm=True,
            spec_method="eagle3",
            num_speculative_tokens=5,
            max_model_len=524288,
            quant_mode="int4_awq",
            model_dtype="float16",
            kv_cache_dtype="bf16",
            enabled_features=frozenset({"lora"}),
            model_shapes=bad_shapes,
        )
        reasons = unsupported_reasons(bad_dep, QWEN4_35B_SM120_FULL_MONOKERNEL_SPEC)
        joined = "\n".join(reasons)
        for expected_fragment in (
            "GPU arch",
            "compute units",
            "tensor parallel size 2",
            "pipeline parallel size 2",
            "data parallel size 2",
            "expert parallelism",
            "sequence-parallel HC",
            "ReplaySSM",
            "speculative method",
            "5 draft tokens",
            "max_model_len",
            "quant mode",
            "model dtype",
            "kv_cache_dtype",
            "disallowed feature enabled: 'lora'",
            "hidden_size=2560",
            "num_experts=128",
        ):
            self.assertIn(expected_fragment, joined)

        with self.assertRaisesRegex(ValueError, "refused deployment"):
            assert_monokernel_supported(bad_dep, QWEN4_35B_SM120_FULL_MONOKERNEL_SPEC)

    def test_should_use_monokernel_bounded_rows_and_fallback(self) -> None:
        # Split mode: max_rows=16.
        self.assertTrue(
            should_use_monokernel(
                16, True, True, spec=QWEN4_35B_SM120_SPLIT_MONOKERNEL_SPEC
            )
        )
        self.assertFalse(
            should_use_monokernel(
                17, True, True, spec=QWEN4_35B_SM120_SPLIT_MONOKERNEL_SPEC
            )
        )
        self.assertFalse(
            should_use_monokernel(
                0, True, True, spec=QWEN4_35B_SM120_SPLIT_MONOKERNEL_SPEC
            )
        )
        # Prefill / mixed step -> clean fallback to stock forward.
        self.assertFalse(
            should_use_monokernel(
                4, False, True, spec=QWEN4_35B_SM120_SPLIT_MONOKERNEL_SPEC
            )
        )
        # Piecewise graph -> clean fallback unless allow_eager=True.
        self.assertFalse(
            should_use_monokernel(
                4, True, False, spec=QWEN4_35B_SM120_SPLIT_MONOKERNEL_SPEC
            )
        )
        self.assertTrue(
            should_use_monokernel(
                4,
                True,
                False,
                spec=QWEN4_35B_SM120_SPLIT_MONOKERNEL_SPEC,
                allow_eager=True,
            )
        )
        # Full mode: max_rows=20.
        self.assertTrue(
            should_use_monokernel(
                20, True, True, spec=QWEN4_35B_SM120_FULL_MONOKERNEL_SPEC
            )
        )
        self.assertFalse(
            should_use_monokernel(
                21, True, True, spec=QWEN4_35B_SM120_FULL_MONOKERNEL_SPEC
            )
        )

        # Custom spec validation.
        with self.assertRaises(ValueError):
            MonokernelSpec(
                name="bad",
                max_rows=0,
                supported_arch="sm_120",
                max_draft_tokens=3,
                max_model_len=1024,
                allowed_quant_modes=frozenset({"bf16"}),
                disallowed_features=frozenset(),
            )


if __name__ == "__main__":
    unittest.main()
