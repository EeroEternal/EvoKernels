"""Check packed keys for nonnegative FP32 probabilities."""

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


code = bytes.fromhex(Path("key.hex").read_text())
assert (
    hashlib.sha256(code).hexdigest()
    == "5ec55bc28206a2f46532072c0195cda9589963c4a42a3cfad29f3b2fcf105b87"
)
assert zero("verify-leaf", "--file", "key.hex")["code"] == "verified"


def key(arg):
    result = zero("run-leaf", "--code-hex", code.hex(), "--stdin-hex", arg.hex())
    assert result["isolation"]["seccomp"] and result["isolation"]["namespaces"]
    return int(result["resultDec"])


assert key(b"abcd") == key(b"abcdef") == 0
samples = []
for bits in (0, 1, 0x00800000, 0x3E800000, 0x3F7FFFFF, 0x3F800000):
    for e in (0, 1, 127, 255):
        value = key(bits.to_bytes(4, "little") + bytes([e]))
        assert value == bits * 256 + 256 - e
        samples.append([bits, e, value])
print(json.dumps(samples))
