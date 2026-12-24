"""Check pack boundaries against all 32 row/branch pairs."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

cli = Path(os.environ.get("ZERO_ROOT", Path.home() / "github/zerolang")) / "src/cli.ts"


def zero(*args):
    return json.loads(subprocess.check_output(["node", str(cli), *args]))


def load(name):
    leaf = zero("verify-leaf", "--file", name + ".hex")
    assert leaf["ok"] and leaf["code"] == "verified"
    return bytes.fromhex(leaf["leaf"]["hex"]).hex()


def run(code, *args):
    r = zero("run-leaf", "--code-hex", code, "--stdin-hex", bytes(args).hex())
    assert r["ok"] and r["isolation"]["seccomp"] and r["isolation"]["namespaces"]
    return int(r["resultDec"])


code = load("offset")
assert run(code, 0, 0) == 0


def probe(t):
    row, branch, thread = t
    idx = run(code, *t)
    assert idx == row * 1024 + branch * 256 + thread
    return idx


with ThreadPoolExecutor(5) as pool:
    ends = list(
        pool.map(
            probe, ((r, b, t) for r in range(8) for b in range(4) for t in (0, 255))
        )
    )
assert all(ends[i] + 1 == ends[i + 1] for i in range(1, 63, 2))
assert ends[0] == 0 and ends[-1] == 8191
print("PASS 64 endpoints")
