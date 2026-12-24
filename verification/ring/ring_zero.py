"""Enumerate effective predecessor masks with hand-authored ZeroLang leaves."""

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


pair, join = map(load, ("pairmask", "joinmask"))
assert run(pair, 0, 0) == run(join, 0) == 0
with ThreadPoolExecutor(4) as pool:
    masks = list(pool.map(lambda r: run(pair, r), range(8)))
    assert masks == [3, 3, 12, 12, 48, 48, 192, 192]

    def cover(r):
        args = masks[r % 2 :: 2]
        assert run(join, *args) == 255
        # Suppress one complete pair from this phase.
        i = (r // 2 + 1) % 4
        dropped = args.copy()
        dropped[i] = 0
        assert run(join, *dropped) == 255 - args[i]
        return sum(bool(masks[(s // 2) * 2 + r % 2] & (1 << s)) for s in range(8))

    assert sum(pool.map(cover, range(8))) == 64
print("PASS 64 source/destination pairs and 8 missing-pair controls")
