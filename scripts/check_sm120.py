"""Synthetic correctness smoke test for the offline SM120 runtime."""

import torch

from evokernels import FlashInferMXFP8


def main() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("Requires an SM120 GPU")
    backend = FlashInferMXFP8()
    torch.manual_seed(42)
    for m, n, k in [(128, 256, 512), (256, 128, 1024)]:
        def signs(rows: int) -> torch.Tensor:
            return torch.randint(2, (rows, k), device="cuda").bfloat16().mul_(2).sub_(1)

        x, w = signs(m), signs(n)
        xq, xs = backend.quantize(x)
        wq, ws = backend.quantize(w)
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        result = backend.linear_from_quant(xq, xs, wq, ws, out=out)
        if result.data_ptr() != out.data_ptr():
            raise RuntimeError("Backend ignored the output buffer")
        torch.testing.assert_close(result, (x.float() @ w.float().T).bfloat16(), rtol=0, atol=0)
        print(f"SM120 signed-unit input parity passed for M={m}, N={n}, K={k}")


if __name__ == "__main__":
    main()
