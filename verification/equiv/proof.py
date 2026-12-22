"""Tiny, pinned front end for the arithmetic subset of the two Rattle models."""

import ast
import hashlib
import re
from pathlib import Path
import z3 as z

GPU = Path(__file__).resolve().parents[1]


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def model(name, digest):
    source = (GPU / name / "src/lib.rt").read_text()
    require(sha(source) == digest, f"re-audit Rattle contracts for {name}")
    return source


router = model(
    "router", "87100ce2c7eaed01c7221f4e927f2d3bb7e56e3d43868e9cb0fcd00a3d499477"
)
align = model(
    "align", "a0d0a0e972e572c4fe1af27163f9551bfa5ef109b3bcbf24a34dc383da9cb29f"
)


def body(src, name):
    return (
        src.split("pub fn " + name + "(", 1)[1]
        .split("\n{\n", 1)[1]
        .split("\n}", 1)[0]
        .strip()
    )


def expr(text, env):
    def visit(node):
        match node:
            case ast.Name(id=k):
                return env[k]
            case ast.Constant(value=n) if type(n) is int:
                return n
            case ast.BinOp(left=l, op=op, right=r):
                a, b = visit(l), visit(r)
                return {
                    ast.Add: lambda: a + b,
                    ast.Mult: lambda: a * b,
                    ast.Sub: lambda: a - b,
                }[type(op)]()
            case _:
                raise ValueError(ast.dump(node))

    return visit(ast.parse(text, mode="eval").body)


def key(p, e):
    return expr(
        body(router, "key"), dict(bits=z.ZeroExt(32, p), expert=z.ZeroExt(32, e))
    )


def slot(base, rank):
    return expr(body(align, "slot"), dict(base=base, rank=rank))


def tiles(n):
    *lines, result = body(align, "tiles").splitlines()
    env = {}
    for line in lines:
        name, k = re.fullmatch(
            r"let (\w+) = if n > (\d+) \{ 1 \} else \{ 0 \};", line.strip()
        ).groups()
        env[name] = z.If(z.UGT(n, int(k)), z.BitVecVal(1, 32), z.BitVecVal(0, 32))
    return expr(result.strip(), env)


class Counterexample(Exception):
    pass


class Proof:
    def __init__(self, out=None, *, witness=None):
        self.witness = witness
        self.out = out
        self.names = []

    def check(self, name, domain, goal):
        solver = z.SolverFor("QF_FPBV" if name.startswith("fp.") else "QF_BV")
        solver.set(timeout=10000)
        solver.add(*domain)
        if self.witness and name == self.witness[0]:
            for var, value in self.witness[1].items():
                solver.add(z.BitVec(var, 32) == value)
        require(solver.check() == z.sat, name + " has unconfirmed domain")
        solver.add(z.Not(goal))
        if self.out:
            (self.out / (name + ".smt2")).write_text(solver.to_smt2())
        result = solver.check()
        if result == z.sat:
            raise Counterexample(name + " " + str(solver.model()))
        require(result == z.unsat, name + ": " + solver.reason_unknown())
        self.names.append(name)
