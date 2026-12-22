import json
from pathlib import Path

samples = json.loads(Path("samples.json").read_text())
assert len(samples) == 19
print("// ZeroLang samples\n#[total]\npub fn samples() {")
for base, rank, value in samples:
    print(f"    assert!(slot({base}, {rank}) == {value});")
print("}")
