"""Check happens-before reachability under serialized launches and successful waits."""

import json
from graphlib import TopologicalSorter
from pathlib import Path
from statistics import median


def run(serial=True, partner=True, parity=True):
    # Nodes (step,rank,phase). Each phase ends after all of its CTA waits.
    # One representative CTA suffices under whole-kernel rank serialization.
    edges = {}
    for t in range(1, 5):
        for r in range(8):
            edges[t, r, 0] = {(t - 1, r, 4)} if serial and t > 1 else set()
            for phase, peers in [
                (1, [r ^ 1] if partner else []),
                (2, range(r % 2, 8, 2) if parity else []),
                (3, [r ^ 1, *range(r % 2, 8, 2)]),
                (4, [r ^ 1]),
            ]:
                edges[t, r, phase] = {(t, p, phase - 1) for p in [r, *peers]}
    ancestors = {}
    for event in TopologicalSorter(edges).static_order():
        ancestors[event] = set(edges[event])
        for p in edges[event]:
            ancestors[event].update(ancestors[p])
    # A sufficient condition deliberately using only the first two exchanges.
    joined = all(
        (t, s, 4) in ancestors[t + 1, d, 2]
        for t in range(1, 4)
        for s in range(8)
        for d in range(8)
    )
    safe = all(
        (t, s, 4) in ancestors[t + 2, d, 0]
        for t in range(1, 3)
        for s in range(8)
        for d in range(8)
    )
    one_slot = all((1, s, 4) in ancestors[2, d, 0] for s in range(8) for d in range(8))
    return joined, safe, one_slot


if __name__ == "__main__":
    assert run() == (True, True, False)
    assert not run(serial=False)[1]
    assert not run(partner=False)[0]
    assert not run(parity=False)[0]
    print(
        "PASS two-slot model; one slot and overlapping launches lack the required ordering"
    )
    for filename in ("ring.log", "ring-0210.log"):
        print(filename)
        lines = Path(filename).read_text().splitlines()
        assert len(lines) == 10
        for i, line in enumerate(lines):
            if i % 5 == 0:
                assert line == "PASS mixed shapes 32 steps " + str([0] * 8)
                continue
            r = json.loads(line)
            assert r["rows"] == (81, 296, 641, 1337)[i % 5 - 1]
            pairs = r["samples"]
            assert len(pairs) == 12 and all(a > 0 and b > 0 for a, b in pairs)
            a, b = map(median, zip(*pairs))
            assert (a, b) == (r["base"], r["candidate"])
            assert sum(y < x for x, y in pairs) == r["wins"]
            assert round(100 * (b / a - 1), 3) == r["pct"]
            print(r["rows"], r["pct"], r["wins"])
