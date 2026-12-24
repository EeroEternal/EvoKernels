"""Check recorded SM120 timing samples and paired wins before ranking."""

import json
import statistics
from pathlib import Path

for label in ("base", "static", "early", "rebuild", "static-0210"):
    status, *lines = Path(label + ".log").read_text().splitlines()
    assert status == "bit differences [[0, 0], [0, 0], [0, 0], [0, 0]]"
    cases = [json.loads(line) for line in lines]
    assert [r["group"] for r in cases] == [0, 1, 2, 4]
    for c in cases:
        times = c["samples"]
        assert (
            len(times) == 12 and min(times) > 0 and c["us"] == statistics.median(times)
        )
        wins = sum(x < y for x, y in zip(times, cases[0]["samples"]))
        print(
            label,
            c["group"],
            round(c["us"], 4),
            round(100 * (c["us"] / cases[0]["us"] - 1), 3),
            wins,
        )
