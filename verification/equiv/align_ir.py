"""Checked reduction of one pinned Clang device IR shape to integer lemmas."""

import re
import z3 as z
from proof import require, sha, slot, tiles


def unpack(ir):
    # The hash binds all SSA uses, branches, memory operands and intrinsics
    # except the literal operands extracted below. Reject other lowering shapes.
    text = ir[ir.index("define dso_local ptx_kernel") :].split("\n}", 1)[0]
    ops = {}
    pattern = r"^  (%(?:cmp|cmp3|cmp11(?:\.[123])?|cmp25(?:\.[1-7])?|mul43|mul65|add42\.[123])) = (.+), (\d+)$"

    def read(m):
        name, op, number = m.groups()
        require(name not in ops, "duplicated operand")
        ops[name] = int(number)
        return f"  {name} = {op}, #"

    skeleton = re.sub(pattern, read, text, flags=re.M)
    require(len(ops) == 19, "missing LLVM operands")
    require(
        sha(skeleton)
        == "e84c2fe88bb43bfffb174738e123298ce9472443cc61dd5f23146025ea165988",
        "unexpected CUDA SSA graph " + sha(skeleton),
    )
    return ops


def check(ir, proof):
    op = unpack(ir)
    t, e, source, n, base, rank, total = z.BitVecs("t e source n base rank total", 32)
    threads = [z.ULT(t, 256)]
    hist = [z.ULE(n, 64)]

    def suffix(i):
        return "" if not i else f".{i}"

    proof.check(
        "align.valid",
        threads,
        z.And((t < op["%cmp"]) == z.ULT(t, 64), z.ULT(e, op["%cmp3"]) == z.ULT(e, 256)),
    )
    # Each ballot contributes one bit per expert. The same comparisons
    # branch to the four expert-ID stores.
    votes = [n > op["%cmp11" + suffix(i)] for i in range(4)]
    count = sum(z.If(v, z.BitVecVal(1, 32), z.BitVecVal(0, 32)) for v in votes)
    proof.check(
        "align.tiles",
        hist,
        z.And(
            count == tiles(n), *[v == z.UGT(tiles(n), i) for i, v in enumerate(votes)]
        ),
    )
    # Decompose popcount and the eight warp sums by a single arbitrary
    # source expert. Linearity lifts this identity to the histogram sum.
    lane = z.URem(t, 32)
    mask = ~(z.BitVecVal(-1, 32) << lane)
    included = (mask & (1 << z.URem(source, 32))) != 0
    warp = z.UDiv(source, 32)
    local = z.And(warp == z.UDiv(t, 32), included)
    earlier = z.Or(*[z.And(warp == i, t > op["%cmp25" + suffix(i)]) for i in range(8)])
    proof.check(
        "align.prefix",
        threads + [z.ULT(source, 256)],
        z.And(z.Not(z.And(local, earlier)), z.Or(local, earlier) == z.ULT(source, t)),
    )
    # Every slot below the padded total is initialized once by t + i*256.
    require(op["%mul43"] < 32 and op["%mul65"] < 32, "invalid shift")
    end = total << op["%mul43"]
    clear = [t] + [t + op[f"%add42.{i}"] for i in range(1, 4)]
    proof.check(
        "align.padding",
        threads + [z.ULE(total, 64)],
        z.And(
            end == 16 * total,
            *[
                z.And(
                    index == t + i * 256,
                    (index < end) == z.ULT(t + i * 256, 16 * total),
                )
                for i, index in enumerate(clear)
            ],
        ),
    )
    # %18 is start[e], %cond7 the pre-increment histogram value on this path.
    # Check signed arithmetic without wrap as well as the final offset.
    shift = op["%mul65"]
    dst = (base << shift) + rank
    wide = (z.ZeroExt(32, base) << shift) + z.ZeroExt(32, rank)
    proof.check(
        "align.slot",
        [z.ULT(base, 64), z.ULT(rank, 64), z.ULT(base + rank, 64)],
        z.And(z.ULT(wide, 1 << 31), dst == slot(base, rank), z.ULT(dst, 1024)),
    )
