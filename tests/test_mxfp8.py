import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from evokernels import BackendUnavailable, FlashInferMXFP8


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.gemm = Mock()
        self.quantize = Mock()
        self.modules = {
            "torch": SimpleNamespace(bfloat16="bf16"),
            "flashinfer.quantization": SimpleNamespace(mxfp8_quantize=self.quantize),
            "flashinfer.gemm": SimpleNamespace(mm_mxfp8=self.gemm),
        }
        loader = patch("evokernels.mxfp8.import_module", side_effect=self.modules.__getitem__)
        loader.start()
        self.addCleanup(loader.stop)
        self.backend = FlashInferMXFP8()
        self.x = Mock(ndim=2, shape=(4, 128), dtype="bf16", device="cuda")
        self.w = Mock(ndim=2, shape=(64, 128))

    def test_missing_operator(self):
        self.modules["flashinfer.gemm"].mm_mxfp8 = None
        with self.assertRaisesRegex(BackendUnavailable, "mm_mxfp8"):
            FlashInferMXFP8()

    def test_layout(self):
        result = self.backend.quantize(self.x)
        self.quantize.assert_called_once_with(
            self.x.contiguous.return_value, is_sf_swizzled_layout=True
        )
        self.assertIs(result, self.quantize.return_value)

    def test_invalid_activation(self):
        self.x.dtype = "float32"
        with self.assertRaises(ValueError):
            self.backend.quantize(self.x)
        self.quantize.assert_not_called()

    def test_transpose_and_out(self):
        out = Mock(shape=(4, 64), device="cuda", dtype="bf16")
        out.is_contiguous.return_value = True
        result = self.backend.linear_from_quant(self.x, "xs", self.w, "ws", out=out)
        self.gemm.assert_called_once_with(
            self.x, self.w.T, "xs", "ws", out_dtype="bf16", out=out
        )
        self.assertIs(result, self.gemm.return_value)

    def test_mismatched_k(self):
        self.w.shape = (64, 256)
        with self.assertRaises(ValueError):
            self.backend.linear_from_quant(self.x, "xs", self.w, "ws")
        self.gemm.assert_not_called()

    def test_bad_output(self):
        with self.assertRaises(ValueError):
            self.backend.linear_from_quant(self.x, "xs", self.w, "ws", out=Mock(shape=(4, 1)))
        self.gemm.assert_not_called()

    def test_failure_propagates(self):
        self.gemm.side_effect = RuntimeError("kernel failed")
        with self.assertRaisesRegex(RuntimeError, "kernel failed"):
            self.backend.linear_from_quant(self.x, "xs", self.w, "ws")
