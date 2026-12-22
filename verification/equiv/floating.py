"""Relate the packed order and the observed PTX conversion to IEEE semantics."""

import re
import z3 as z
from proof import require


def check(ptx, p):
    # Follow the quotient through the conversion to its predicated global store.
    ops = "\n".join(
        s.strip()
        for s in ptx.splitlines()
        if s.strip() and not s.strip().startswith((".", "//"))
    )
    modes = re.findall(
        r"div\.full\.f32\s+(%r\d+), %r\d+, %r\d+;\ncvt\.(rn|rz)\.bf16\.f32\s+(%rs\d+), \1;\n@%p\d+ st\.global\.b16 \[ %rd\d+ \+ 0 \], \{ \3 \};",
        ops,
    )
    require(len(modes) == 1, "unrecognized PTX weight path")
    a, b = z.BitVecs("a b", 32)

    def unit(x):
        return z.ULE(x, 0x3F800000)

    x, y = [z.fpBVToFP(q, z.Float32()) for q in (a, b)]
    p.check(
        "fp.order",
        [unit(a), unit(b)],
        z.And(z.fpGT(x, y) == z.UGT(a, b), z.fpEQ(x, y) == (a == b)),
    )
    mode = {"rn": z.RNE(), "rz": z.RTZ()}[modes[0][1]]
    rounded = z.fpToIEEEBV(z.fpToFP(mode, x, z.FPSort(8, 8)))
    # Compare to integer round-to-nearest-even including ties and exponent carry.
    expected = z.Extract(31, 16, a + 0x7FFF + (z.LShR(a, 16) & 1))
    p.check("fp.bf16", [unit(a)], rounded == expected)
    expanded = z.Concat(rounded, z.BitVecVal(0, 16))
    gap = z.If(z.UGE(expanded, a), expanded - a, a - expanded)
    p.check("fp.error", [unit(a)], z.And(unit(expanded), z.ULE(gap, 32768)))
    delta = z.fpAbs(z.fpSub(z.RNE(), z.fpBVToFP(expanded, z.Float32()), x))
    p.check("fp.absolute", [unit(a)], z.fpLEQ(delta, z.FPVal(1 / 512, z.Float32())))
