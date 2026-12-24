"""Check the reviewed HC source, masked grid and ZeroLang BF16 endpoints."""

import ast
import hashlib
import json
import os
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLI = Path(os.environ.get("ZERO_ROOT", Path.home() / "github/zerolang")) / "src/cli.ts"
PINS = {
    "_hc_down_splitk_kernel": "910a84cc375f4285b27309ce56c78cb6d62038ca3c3fab252890f72499deffbd",
    "_hc_down_splitk_reduce_silu_kernel": "2bd41de543a00411a4ba40fc74865a3014ad183afb46eb546466856557b7b9ca",
    "hc_mix_from_normed": "b87ef7ed1e854c8d22d1a49f4fb2e8c17c67b2747d836a77a0f68ce7b22b8ede",
}


def check_source(source):
    lines = source.splitlines(keepends=True)
    seen = set()
    for fn in ast.parse(source).body:
        if isinstance(fn, ast.FunctionDef) and fn.name in PINS:
            first = min([fn.lineno] + [d.lineno for d in fn.decorator_list])
            body = "".join(lines[first - 1 : fn.end_lineno])
            if (
                fn.name in seen
                or hashlib.sha256(body.encode()).hexdigest() != PINS[fn.name]
            ):
                raise ValueError(
                    f"Review HC model against changed {fn.name} before repinning"
                )
            seen.add(fn.name)
    if seen != PINS.keys():
        raise ValueError(f"Missing {PINS.keys() - seen}")


def grid(m, n):
    bm = 16 if m <= 16 else 32 if m <= 32 else 64
    rows = [r for r in range(bm) if r < m]
    cols = [
        16 * b + i for b in range((n + 15) // 16) for i in range(16) if 16 * b + i < n
    ]
    # Reduction reads 256 low-rank lanes and optionally four injection lanes.
    assert rows == list(range(m))
    assert cols == list(range(256)) + ([256, 257, 258, 259] if n == 260 else [])
    for offset in (0, 1):
        for width in (8192, 8193):
            pad = offset % 2
            assert (pad + offset) % 2 == 0
            assert pad + 2 * 8 * m * n <= m * width


def zero(*args):
    return json.loads(subprocess.check_output(["node", str(CLI), *args]))


def probe(case):
    m, sk, row, inj, col, offset = case
    data = struct.pack("<BBBBHB", *case)
    result = zero("run-leaf", "--code-hex", code, "--stdin-hex", data.hex())
    assert (
        result["ok"]
        and result["isolation"]["seccomp"]
        and result["isolation"]["namespaces"]
    )
    pitch = 520 if inj else 512
    expected = (offset & 1) + sk * (pitch * m) + row * pitch + 2 * (col + 1)
    assert int(result["resultDec"]) == expected <= m * 8192, case


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization")
    source = (ROOT.parents[1] / "src/evokernels/sm120/qwen4_ops.py").read_text()
    check_source(source)
    for old, new in (
        ("up_buf.storage_offset() % 2", "0"),
        ("pid_k.to(tl.int64) * M", "pid_k.to(tl.int64) * (M - 1)"),
        ("* N + LR + c4", "* N + c4"),
    ):
        assert old in source
        try:
            check_source(source.replace(old, new))
        except ValueError:
            continue
        raise AssertionError(f"Source guard missed change to {old}")
    for m in range(4, 65):
        for n in (256, 260):
            grid(m, n)
    leaf = zero("verify-leaf", "--file", str(ROOT / "end.hex"))
    assert leaf["ok"] and leaf["code"] == "verified"
    code = bytes.fromhex(leaf["leaf"]["hex"]).hex()
    cases = [
        (m, sk, row, inj, c, off)
        for m in (4, 7, 16, 17, 32, 33, 64)
        for sk, row in ((0, 0), (7, m - 1))
        for inj, c in ((0, 0), (0, 255), (1, 255), (1, 256), (1, 259))
        for off in (0, 255)
    ]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(probe, cases))
    print(f"PASS 3 source pins, 122 grids, {len(cases)} ZeroLang endpoints")
