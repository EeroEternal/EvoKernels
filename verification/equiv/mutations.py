"""Negative controls against PTX and recompiled CUDA sources."""

import cta
import floating
import extract
from proof import Counterexample, Proof, require


def expect(name, check, values=None):
    try:
        check(Proof(witness=(name, values or {})))
    except Counterexample as exc:
        require(str(exc).startswith(name + " "), str(exc))
        print("SAT", exc)
        return name
    raise ValueError("missed mutation " + name)


def check(ptx, cuda):
    # 0.25 plus just over half a BF16 step rounds up only under nearest.
    changed = ptx.replace("cvt.rn.bf16.f32", "cvt.rz.bf16.f32")
    cases = [expect("fp.bf16", lambda p: floating.check(changed, p), {"a": 0x3E808001})]
    chunks = cuda.split("__syncthreads();")
    require(len(chunks) == 5, "barrier count")
    for index, name in enumerate(("init", "histogram", "totals", "starts")):
        src = chunks[0] + "".join(
            ("" if i == index else "__syncthreads();") + part
            for i, part in enumerate(chunks[1:])
        )
        ir = extract.compile_cuda(src)
        cases.append(expect("cta." + name, lambda p: cta.ordering(ir, p)))
        if index == 3:
            cases.append(
                expect("cta.clear", lambda p: cta.ordering(ir, p, only="clear"))
            )
    for name, old, new in [
        ("increment", "atomicAdd(counts + e, 1)", "atomicAdd(counts + e, 2)"),
        ("ballot", "0xffffffffu", "0xfffffffeu"),
    ]:
        ir = extract.compile_cuda(cuda.replace(old, new))
        cases.append(expect("cta." + name, lambda p: cta.check(ir, p)))
    return cases
