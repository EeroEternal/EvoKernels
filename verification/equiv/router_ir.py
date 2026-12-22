"""Check the integer dataflow in the unrolled, packed SM120 TTIR."""

import re
import z3 as z
from proof import key, require


def domain(p, e):
    return [z.ULE(p, 0x3F800000), z.ULT(e, 256)]


def operation(op, args):
    if op == "arith.shli" or op == "arith.shrsi":
        require(
            z.is_bv_value(args[1]) and args[1].as_long() < args[0].size(),
            "shift out of range",
        )
    return {
        "tt.splat": lambda a: a,
        "tt.bitcast": lambda a: a,
        "arith.extsi": lambda a: z.SignExt(32, a),
        "arith.trunci": lambda a: z.Extract(31, 0, a),
        "arith.shli": lambda a, b: a << b,
        "arith.shrsi": lambda a, b: a >> b,
        "arith.addi": lambda a, b: a + b,
        "arith.subi": lambda a, b: a - b,
        "arith.andi": lambda a, b: a & b,
        "arith.cmpi eq,": lambda a, b: a == b,
        "arith.select": z.If,
    }[op](*args)


def check(ir, proof):
    # Track one arbitrary expert lane and one output position. A signed max
    # selects an active key by the ordering lemma. Abstract the winning lane
    # afresh at each reduction, keeping the real SSA links for every update.
    p, e, k = z.BitVecs("bits expert position", 32)
    env = {"%e": e, "%k8": k}
    for name, value, width in re.findall(
        r"(%\w+) = arith.constant (?:dense<)?(-?\d+)>? : (?:tensor<\d+x)?i(32|64)", ir
    ):
        env[name] = z.BitVecVal(int(value), int(width))
    require(
        "%cst_0 = arith.constant dense<0.000000e+00> : tensor<8xf32>" in ir,
        "initial values",
    )
    env["%cst_0"] = z.BitVecVal(0, 32)
    for name, size in [("%e", 256), ("%k8", 8)]:
        require(
            f"{name} = tt.make_range {{end = {size} : i32, start = 0 : i32}} : tensor<{size}xi32>"
            in ir,
            "range",
        )
    (prob,) = re.findall(r"(%\w+) = arith.divf .* : tensor<256xf32>", ir)
    env[prob] = p
    # The domain is the probability bit pattern, before the first bitcast.
    lines = [
        s.strip()
        for s in re.sub(
            r" loc\(callsite\([^)]*\)\)| loc\(#loc\d*\)", "", ir
        ).splitlines()
    ]
    lines = iter(
        lines[next(i for i, s in enumerate(lines) if s.startswith("%k8 =")) + 1 :]
    )
    keys = []
    expected = key(p, e)
    assumptions = domain(p, e)
    for line in lines:
        if line.startswith("%w_denom ="):
            break
        if '"tt.reduce"' in line:
            dest, src = re.fullmatch(
                r'(%\w+) = "tt.reduce"\((%\w+)\) <\{axis = 0 : i32\}> \(\{', line
            ).groups()
            x, y = re.fullmatch(
                r"\^bb0\((%\w+): i64, (%\w+): i64\):", next(lines)
            ).groups()
            val, op = next(lines).split(" = ")
            require(
                op == f"arith.maxsi {x}, {y} : i64"
                and next(lines) == f"tt.reduce.return {val} : i64"
                and next(lines) == "}) : (tensor<256xi64>) -> i64",
                "reduction",
            )
            i = len(keys)
            if not i:
                actual = env[src]
                proof.check(
                    "router.key", assumptions, z.And(actual == expected, actual > 0)
                )
                b, f = z.BitVecs("other_bits other_expert", 32)
                other = z.substitute(actual, (p, b), (e, f))
                proof.check(
                    "router.order",
                    assumptions + domain(b, f),
                    z.And(
                        (actual > other)
                        == z.Or(z.UGT(p, b), z.And(p == b, z.ULT(e, f))),
                        (actual == other) == z.And(p == b, e == f),
                    ),
                )
            else:
                proof.check(f"router.mask{i}", assumptions, env[src] == expected)
            bits, expert = z.BitVecs(f"p{i} e{i}", 32)
            keys.append((bits, expert))
            assumptions = (
                assumptions + domain(bits, expert) + [z.Implies(e == expert, p == bits)]
            )
            env[dest] = key(bits, expert)
            expected = z.If(e == expert, z.BitVecVal(0, 64), expected)
            continue
        # Floating-point addition and normalization are outside this slice.
        if " = arith.addf " in line:
            continue
        dst, op, operands = re.fullmatch(
            r"(%\w+) = (arith.cmpi eq,|[\w.]+) ([^:]+) : .*", line
        ).groups()
        args = [env[a] for a in operands.split(", ")]
        env[dst] = operation(op, args)
    require(len(keys) == 8, "expected 8 reductions")
    (ids,) = re.findall(r"tt.store %\w+, (%\w+) : tensor<8x!tt.ptr<i32>>", ir)
    (vals,) = re.findall(r"arith.divf (%\w+), %\w+ : tensor<8xf32>", ir)
    for i, (bits, expert) in enumerate(keys):
        proof.check(
            f"router.output{i}",
            assumptions + [k == i],
            z.And(env[ids] == expert, env[vals] == bits),
        )
