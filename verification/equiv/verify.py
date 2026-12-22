"""Offline verification of the two pinned kernel slices."""

from pathlib import Path
import subprocess
import tempfile
import sys
import shutil
import json
import z3
import argparse
import inputs
import cta
import floating
import mutations
import extract
import router_ir
import align_ir
from proof import Proof, Counterexample, require, sha


def compile_router(src):
    with tempfile.TemporaryDirectory() as d:
        return extract.compile_router(src, Path(d))


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ref")
    group.add_argument("--wheel", type=Path)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "out"
    )
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    report = out / "result.json"
    report.unlink(missing_ok=True)
    smt = out / "smt"
    smt.mkdir(exist_ok=True)
    router, cuda, identity = inputs.load(args.wheel, args.ref)
    print("Checking", identity, flush=True)
    ttir, ptx = compile_router(router)
    (out / "router.ptx").write_text(ptx)
    llvm = extract.compile_cuda(cuda)
    (out / "packed.ttir").write_text(ttir)
    (out / "align.ll").write_text(llvm)
    # Ignore only the debug location table with machine-specific paths.
    body = "".join(line for line in ttir.splitlines(True) if not line.startswith("#"))
    require(
        sha(body) == "c3fcbc7493773745d4c2391e42e80d9432ccedf29c5545d1d1803908810eea61",
        "unexpected TTIR graph",
    )
    p = Proof(smt)
    router_ir.check(ttir, p)
    align_ir.check(llvm, p)
    floating.check(ptx, p)
    cta.check(llvm, p)
    require(len(set(p.names)) == 35, "unexpected checks")
    cli = shutil.which("z3", path=str(Path(sys.executable).parent)) or "z3"
    for name in p.names:
        result = subprocess.check_output(
            [cli, str(smt / (name + ".smt2"))], text=True, timeout=20
        )
        require(result.strip() == "unsat", name + " replay failed")
    print("UNSAT + replay", len(p.names), flush=True)
    tests = [
        ("router.key", "<< 8", "<< 7"),
        ("router.output0", "best_idx = 255 -", "best_idx = 254 -"),
        ("router.mask1", "cur == best, 0", "cur == best, 1"),
        ("align.slot", "16 * start", "32 * start"),
        ("align.valid", "e < 256", "e < 255"),
    ]
    # One realizable uniform row. Exact 1/256, tied IDs won in order.
    uniform = {"bits": 0x3B800000, "expert": 0}
    first = {**uniform, "p0": uniform["bits"], "e0": 0}
    witnesses = {
        "router.key": uniform,
        "router.mask1": first,
        "router.output0": {
            **uniform,
            **{f"p{i}": uniform["bits"] for i in range(8)},
            **{f"e{i}": i for i in range(8)},
        },
        "align.slot": {"base": 42, "rank": 0},
        "align.valid": {"e": 255, "t": 0},
    }
    for name, old, new in tests:
        is_router = name.startswith("router.")
        src, compile_ir, checker = (
            (router, compile_router, router_ir)
            if is_router
            else (cuda, extract.compile_cuda, align_ir)
        )
        require(old in src, "mutation missing")
        mutant = compile_ir(src.replace(old, new))
        if is_router:
            mutant = mutant[0]
        try:
            checker.check(mutant, Proof(witness=(name, witnesses[name])))
        except Counterexample as exc:
            require(str(exc).startswith(name + " "), str(exc))
            print("SAT", exc, flush=True)
        else:
            raise ValueError("missed mutation " + name)
    try:
        align_ir.unpack(extract.compile_cuda(cuda.replace("__syncthreads();", "", 1)))
    except ValueError as exc:
        require("unexpected CUDA SSA graph" in str(exc), str(exc))
    else:
        raise ValueError("unrecognized lowering accepted")
    data = dict(
        artifact=identity,
        additional_controls=mutations.check(ptx, cuda),
        triton=extract.triton.__version__,
        clang=subprocess.check_output(["clang++", "--version"], text=True).splitlines()[
            0
        ],
        z3=z3.get_version_string(),
        unsat_replayed=p.names,
        sat_mutations=tests,
        witnesses=witnesses,
        rejected_structure="missing first CUDA barrier",
    )
    report.write_text(json.dumps(data, indent=2) + "\n")
    print("PASS", report)


if __name__ == "__main__":
    main()
