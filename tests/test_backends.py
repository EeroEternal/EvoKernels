"""Tests for multi-backend layout registry and installed-wheel portability checks."""

from pathlib import Path
import unittest

from evokernels import BACKEND_LAYOUTS, installed_backends, sm120
from evokernels.backends import (
    backend_layout,
    find_forbidden_imports,
    validate_backend_tree,
)


class MultiBackendLayoutTests(unittest.TestCase):
    def test_installed_backends_excludes_unmigrated_placeholders(self) -> None:
        # Only backends with real migrated operator trees are packaged in the wheel;
        # planned backends must not ship empty placeholder directories that drift from XEngine.
        self.assertEqual(installed_backends(), ("sm120",))
        self.assertEqual(backend_layout("sm120").status, "active")
        for planned in ("sm90", "sm100", "dcu", "ascend", "sail"):
            spec = backend_layout(planned)
            self.assertEqual(spec.status, "planned")
            self.assertEqual(spec.lib_prefix, f"src/evokernels/{planned}/")
            self.assertEqual(spec.xengine_prefix, f"worker/xengine_worker/kernels_{planned}/")

    def test_layout_path_whitelists_match_real_backend_conventions(self) -> None:
        self.assertTrue(BACKEND_LAYOUTS["sm120"].is_allowed_relpath("primitives/rmsnorm.py"))
        self.assertTrue(BACKEND_LAYOUTS["sm120"].is_allowed_relpath("csrc/qwen35_ops_kernels.cu"))
        self.assertFalse(BACKEND_LAYOUTS["sm120"].is_allowed_relpath("csrc/kernels/00_common.cuh"))

        self.assertTrue(BACKEND_LAYOUTS["dcu"].is_allowed_relpath("csrc/skinny_gemv.hip"))
        self.assertTrue(BACKEND_LAYOUTS["ascend"].is_allowed_relpath("csrc/op_impl.cpp"))
        self.assertFalse(BACKEND_LAYOUTS["ascend"].is_allowed_relpath("csrc/op_impl.cu"))

        self.assertTrue(BACKEND_LAYOUTS["sail"].is_allowed_relpath("csrc/kernels/00_common.cuh"))
        self.assertTrue(BACKEND_LAYOUTS["sail"].is_allowed_relpath("csrc/kernels/10_icn_collectives.cu"))
        self.assertFalse(BACKEND_LAYOUTS["sail"].is_allowed_relpath("csrc/other/bad.cu"))

    def test_installed_sm120_tree_passes_unified_portability_check(self) -> None:
        sm120_root = Path(sm120.__file__).parent
        self.assertEqual(validate_backend_tree(sm120_root, backend="sm120"), [])

    def test_forbidden_import_scanner_catches_engine_and_relative_escapes(self) -> None:
        self.assertEqual(
            find_forbidden_imports(
                "from . import norm_quant\nfrom ..env_config import parse_qwen_gdn_decode_mode\n",
                relpath="op.py",
                backend="sm120",
            ),
            (),
        )
        self.assertEqual(
            find_forbidden_imports(
                "from ..runtime_loop import RuntimeLoop\n",
                relpath="op.py",
                backend="sm120",
            ),
            ("evokernels.runtime_loop",),
        )
        self.assertEqual(
            find_forbidden_imports(
                "from ..kernels_sm120 import qwen35_ops\n",
                relpath="op.py",
                backend="sm120",
            ),
            ("evokernels.kernels_sm120",),
        )
        self.assertEqual(
            find_forbidden_imports(
                "from xengine_worker.dcu_config import DcuRuntimeConfig\n",
                relpath="dcu_ops.py",
                backend="dcu",
            ),
            ("xengine_worker.dcu_config",),
        )


if __name__ == "__main__":
    unittest.main()
