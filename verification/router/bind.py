import json
from pathlib import Path

samples = json.loads(Path("samples.json").read_text())
assert len(samples) == 24
print("// ZeroLang samples\n#[total]\npub fn samples() {")
for bits, e, value in samples:
    print(f"    assert!(key({bits}, {e}) == {value});")
print("}")
