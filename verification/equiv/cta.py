"""One CTA, disjoint output buffers, linearizable histogram and full warps."""

import re
import z3 as z
from proof import require, slot, tiles

BARRIER = "tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)"
# Matched on the audited straight-line phase order, not a generic CFG analysis.
EDGES = [
    ("init", "store i32 0, ptr %arrayidx2,", "call i32 @atomicAdd("),
    ("histogram", "call i32 @atomicAdd(", "%3 = load i32, ptr %arrayidx2,"),
    ("totals", "ptr %arrayidx18, align", "%4 = load i32, ptr addrspacecast"),
    ("starts", "ptr %arrayidx36, align", "%18 = load i32, ptr %arrayidx64,"),
    ("clear", "store i32 -1, ptr %arrayidx49.3,", "store i32 %0, ptr %arrayidx68,"),
]


def ordering(ir, p, only=None):
    # In an abstract schedule each thread's event occupies a position within
    # its barrier epoch. For distinct warps no within-epoch order is assumed.
    x, y = z.BitVecs("producer consumer", 16)
    for name, a, b in EDGES:
        if only and name != only:
            continue
        i, j = ir.index(a), ir.index(b)
        require(i < j, "reordered memory events")

        def epoch(pos):
            return ir.count(BARRIER, 0, pos)

        before = epoch(i) * 256 + x
        after = epoch(j) * 256 + y
        p.check(
            "cta." + name,
            [z.ULT(x, 256), z.ULT(y, 256), before != after],
            z.ULT(before, after),
        )


def check(ir, p):
    require(ir.count(BARRIER) == 4, "barrier count")
    ordering(ir, p)
    # Old counter = number of earlier increments in the per-address total order.
    (step,) = re.findall(
        r"@atomicAdd\(ptr noundef nonnull %add.ptr, i32 noundef (\d+)\)", ir
    )
    i, j, n, base, next_base, m, r = z.BitVecs("i j n base next_base m r", 32)
    p.check(
        "cta.increment",
        [z.ULT(i, 64)],
        z.And(i + int(step) == i + 1, z.ULE(i + int(step), 64)),
    )
    first = [z.ULE(base, 64), z.ULE(n, 64), z.ULE(base + n, 64), z.ULT(i, n)]
    p.check(
        "cta.same_expert",
        first + [z.ULT(i, j), z.ULT(j, n)],
        z.ULT(slot(base, i), slot(base, j)),
    )
    p.check(
        "cta.cross_expert",
        first
        + [
            z.UGE(next_base, base + tiles(n)),
            z.ULE(next_base, 64),
            z.ULE(m, 64),
            z.ULE(next_base + m, 64),
            z.ULT(r, m),
        ],
        z.And(
            z.ULT(slot(base, i), slot(next_base, r)), z.ULT(slot(next_base, r), 1024)
        ),
    )
    # Each full-warp ballot bit is the corresponding lane predicate.
    masks = re.findall(r"@__ballot_sync\(i32 noundef (-?\d+),", ir)
    require(len(masks) == 4, "ballot count")
    lane, src, ballot = z.BitVecs("lane src ballot", 32)
    bit = 1 << src
    local = ballot & ~(z.BitVecVal(-1, 32) << lane)
    p.check(
        "cta.ballot",
        [z.ULT(lane, 32), z.ULT(src, 32)],
        z.And(
            *[(bit & int(mask)) == bit for mask in masks],
            (local & bit != 0) == z.And(z.ULT(src, lane), ballot & bit != 0),
        ),
    )
