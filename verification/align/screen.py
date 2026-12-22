"""Model tile base plus the previous histogram value."""

from pathlib import Path
import hashlib
import json
import os
import subprocess

cli = Path(os.environ.get("ZERO_ROOT", Path.home() / "github/zerolang")) / "src/cli.ts"


def zero(*args):
    reply = json.loads(subprocess.check_output(["node", str(cli), *args]))
    assert reply["ok"]
    return reply


code = bytes.fromhex(Path("rank.hex").read_text())
assert (
    hashlib.sha256(code).hexdigest()
    == "60c223f765bee242bcb7176ae214a32a7cce2a2e2a230d504df54ad6be2b69db"
)
assert zero("verify-leaf", "--file", "rank.hex")["code"] == "verified"


def slot(arg):
    result = zero("run-leaf", "--code-hex", code.hex(), "--stdin-hex", arg.hex())
    assert result["isolation"]["seccomp"] and result["isolation"]["namespaces"]
    return int(result["resultDec"])


assert slot(b"x") == slot(b"abc") == 0
samples = []
for rank in (0, 1, 7, 15, 16, 31, 32, 47, 48, 63):
    for base in sorted({0, 64 - rank - 1}):
        val = slot(bytes([base, rank]))
        assert val == 16 * base + rank
        samples.append([base, rank, val])
print(json.dumps(samples))
