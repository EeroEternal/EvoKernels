import ast
from pathlib import Path
import unittest

from evokernels import env_config, sm120
from evokernels.sm120.b12x_w4a8_compact import select_compact_w4a8_stages
from evokernels.sm120.mla_prefill_patch import transform_prefill_mg_source
from evokernels.sm120.primitives.manifest import REGISTERED_PRIMITIVES


class InstalledKernelTests(unittest.TestCase):
    def test_wheel_sources(self):
        root = Path(sm120.__file__).parent
        for name in (
            "qwen35_ops",
            "kv_rans_codec",
            "nvfp4_attn_preprocess",
            "shm_allreduce",
        ):
            for suffix in (".cpp", "_kernels.cu"):
                self.assertGreater((root / "csrc" / (name + suffix)).stat().st_size, 0)
        for source in root.rglob("*.py"):
            tree = ast.parse(source.read_bytes(), filename=str(source))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(
                        (node.module or "").split(".")[0],
                        {"zstep_worker", "xengine_worker"},
                    )
        for primitive in REGISTERED_PRIMITIVES.values():
            module, function = primitive["entrypoint"].split(":")
            self.assertTrue(module.startswith("evokernels.sm120."))
            source = root.joinpath(*module.split(".")[2:]).with_suffix(".py")
            self.assertIn(
                function,
                {
                    node.name
                    for node in ast.parse(source.read_bytes()).body
                    if isinstance(node, ast.FunctionDef)
                },
            )

    def test_compact_schedule_boundaries(self):
        for n, stages in ((384, 2), (448, 4)):
            wave = 2 * ((n + 127) // 128)
            for sms, projection in ((wave, 8), (wave - 1, 4)):
                self.assertEqual(
                    select_compact_w4a8_stages(
                        max_tokens=1, num_topk=1, n=n, sm_count=sms
                    ),
                    (projection, stages),
                )
        with self.assertRaises(ValueError):
            select_compact_w4a8_stages(max_tokens=0, num_topk=1, n=128, sm_count=120)

    def test_config_and_unsupported_prefill(self):
        self.assertFalse(
            env_config.parse_qwen_fused_gdn_enabled(
                {"EVOKERNELS_QWEN_ENABLE_FUSED_GDN": "0"}
            )
        )
        self.assertEqual(env_config.parse_qwen_gdn_decode_mode({}), "auto")
        with self.assertRaises(ValueError):
            env_config.parse_qwen_gdn_prefill_mode(
                {"EVOKERNELS_QWEN_GDN_PREFILL_MODE": "unknown"}
            )
        self.assertIsNone(
            transform_prefill_mg_source("class UnifiedPrefillMGKernel: pass")
        )


class ReservedSlotTests(unittest.TestCase):
    def test_reserved_slot_is_optional_and_forwarded(self):
        root = Path(sm120.__file__).parent
        for filename, name, grouped in (
            ("qwen4_ops.py", "qwen4_qsa_prologue_decode", False),
            ("qwen4_ops.py", "qwen4_qsa_prologue_varlen", False),
            ("qwen35_ops.py", "linear_attn_spec_verify_grouped", True),
        ):
            with self.subTest(name=name):
                tree = ast.parse((root / filename).read_text())
                fn = next(
                    f
                    for f in tree.body
                    if isinstance(f, ast.FunctionDef) and f.name == name
                )
                defaults = dict(
                    zip(
                        (arg.arg for arg in fn.args.kwonlyargs),
                        fn.args.kw_defaults,
                        strict=True,
                    )
                )
                self.assertEqual(ast.literal_eval(defaults["dummy_slot"]), -1)
                calls = [node for node in ast.walk(fn) if isinstance(node, ast.Call)]
                if grouped:
                    launch = next(
                        c
                        for c in calls
                        if ast.unparse(c.func).endswith(
                            ".launch_gdn_verify_mtp_vk_grouped"
                        )
                    )
                    self.assertEqual(ast.unparse(launch.args[-1]), "dummy_slot")
                else:
                    launch = next(
                        c
                        for c in calls
                        if ast.unparse(c.func).startswith(
                            "_qwen4_qsa_qkv_and_idxq_prologue_kernel["
                        )
                    )
                    self.assertIn(
                        ("DUMMY_SLOT", "dummy_slot"),
                        [(kw.arg, ast.unparse(kw.value)) for kw in launch.keywords],
                    )


    def test_prefill_compressor_ring_gpu_kernel_present(self):
        root = Path(sm120.__file__).parent
        tree = ast.parse((root / "dsv41_native_ops.py").read_text(encoding="utf-8"))
        defs = {
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        self.assertIn("_update_prefill_compressor_ring_gpu_kernel", defs)
        self.assertIn("update_prefill_compressor_ring_gpu_sm120", defs)

    def test_sparse_attn_splitk_opt_in_present(self):
        root = Path(sm120.__file__).parent
        tree = ast.parse((root / "dsv41_native_ops.py").read_text(encoding="utf-8"))
        fn = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "sparse_attn_sm120_forward"
        )
        defaults = dict(
            zip(
                (arg.arg for arg in fn.args.kwonlyargs),
                fn.args.kw_defaults,
                strict=True,
            )
        )
        self.assertIs(ast.literal_eval(defaults["use_splitk"]), False)
        called = {
            ast.unparse(node.func)
            for node in ast.walk(fn)
            if isinstance(node, ast.Call)
        }
        self.assertTrue(
            any(c.startswith("_sm120_sparse_attn_splitk_stage1[") for c in called)
        )
        self.assertTrue(
            any(c.startswith("_sm120_sparse_attn_splitk_reduce[") for c in called)
        )

    def test_fused_mhc_and_tc_stable_mm_present(self):
        root = Path(sm120.__file__).parent
        src = (root / "dsv41_native_ops.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        defs = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        self.assertIn("_mhc_proj_sq_tc_kernel", defs)
        self.assertIn("mhc_post_collapse_rmsnorm_sm120", defs)
        dot_src = ast.get_source_segment(src, defs["_stable_tile_dot"]) or ""
        self.assertNotIn("ieee", dot_src)

    def test_fused_ar_mhc_channel_and_preload_present(self):
        root = Path(sm120.__file__).parent
        py_src = (root / "shm_allreduce.py").read_text(encoding="utf-8")
        cu_src = (root / "csrc" / "shm_allreduce_kernels.cu").read_text(encoding="utf-8")
        self.assertIn("class HostMappedShmArMhc:", py_src)
        self.assertIn("evokernels_shm_allreduce_sm120_v42_ext", py_src)
        self.assertIn("rows <= 16", cu_src)
        self.assertIn("Pack128Bf16 b0{pre_b0}", cu_src)

    def test_fp8_candidate_indexed_lightning_indexer_present(self):
        root = Path(sm120.__file__).parent
        src = (root / "dsv41_native_ops.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        defs = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        for name in (
            "_fused_indexer_k_norm_rope_fp8_store_kernel",
            "fused_indexer_k_norm_rope_fp8_store_sm120",
            "_fused_indexer_q_rope_fp8_scale_kernel",
            "fused_indexer_q_rope_fp8_scale_sm120",
            "_indexer_paged_score_fp8_sm120_kernel",
            "_indexer_paged_score_fp8_cand_sm120_kernel",
            "indexer_paged_score_fp8_sm120",
        ):
            self.assertIn(name, defs)
        sel_fn = defs["indexer_select_topk_and_candidates_sm120"]
        kw_names = {arg.arg for arg in sel_fn.args.kwonlyargs}
        self.assertTrue(
            {"blk_max", "cand_blk_ids", "return_cand_blk_ids", "cand_blk_ids_out"}
            <= kw_names
        )


class LocalTop2Tests(unittest.TestCase):
    def test_splitv_local_top2_kernel_present_and_cache_bumped(self):
        root = Path(sm120.__file__).parent
        cu = (root / "csrc" / "qwen35_ops_kernels.cu").read_text()
        py = (root / "qwen35_ops.py").read_text()
        self.assertIn("local_top2_bf16_split_vec_kernel", cu)
        self.assertIn("local_top2_bf16_reduce_splits_kernel", cu)
        self.assertIn("cudaStreamIsCapturing", cu)
        self.assertIn("evokernels_qwen35_ops_sm120_v24_ext", py)

    def test_qwen4_generalized_hc_and_projection_kernels_present(self):
        root = Path(sm120.__file__).parent
        tree = ast.parse((root / "qwen4_ops.py").read_text(encoding="utf-8"))
        defs = {
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        for name in (
            "_qwen4_projection_kernel",
            "_hc_down_gemv_260cta_kernel",
            "_hc_down_splitk_kernel",
            "_hc_down_splitk_reduce_silu_kernel",
            "_hc_fused_up_kernel",
        ):
            self.assertIn(name, defs)
