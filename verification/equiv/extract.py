import ast
from pathlib import Path
import subprocess
import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import importlib.util

repo = Path(__file__).resolve().parents[2]
root = "src/evokernels/sm120/"


def source(commit, path):
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", commit + ":" + root + path], text=True
    )


def router(s):
    name = "_router_softmax256_topk8_and_shared_act_kernel"
    (fn,) = [
        x
        for x in ast.parse(s).body
        if isinstance(x, ast.FunctionDef) and x.name == name
    ]
    return "\n".join(s.splitlines()[fn.lineno - 2 : fn.end_lineno]) + "\n"


def compile_router(src, folder):
    path = folder / "kernel.py"
    path.write_text("import triton\nimport triton.language as tl\n" + src)
    spec = importlib.util.spec_from_file_location("kernel", path)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(path.read_text(), str(path), "exec"), mod.__dict__)
    fn = mod._router_softmax256_topk8_and_shared_act_kernel
    sig = dict(
        zip(
            fn.arg_names,
            [
                "*bf16",
                "*i32",
                "*bf16",
                "*fp32",
                "*bf16",
                "i32",
                "i32",
                "constexpr",
                "constexpr",
            ],
            strict=True,
        )
    )
    code = ASTSource(fn, signature=sig, constexprs={"INTER_LOCAL": 64, "PACKED": True})
    result = triton.compile(
        code, target=GPUTarget("cuda", 120, 32), options={"num_warps": 4}
    )
    return result.asm["ttir"], result.asm["ptx"]


def cuda(s):
    header = "__global__ void moe_align_64_pairs_kernel("
    if s.count(header) != 1:
        raise ValueError("expected exactly one #7 moe_align_64_pairs_kernel")
    start = s.index(header)
    return s[start : s.index("\n}", start) + 2] + "\n"


def compile_cuda(src):
    abi = """
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
struct Dim {unsigned x;};
extern "C" {
__attribute__((device)) extern const Dim threadIdx;
__attribute__((device)) int atomicAdd(int*,int);
__attribute__((device)) unsigned __ballot_sync(unsigned,int);
__attribute__((device)) int __popc(unsigned);
}
"""
    return subprocess.check_output(
        [
            "clang++",
            "-x",
            "cuda",
            "--cuda-device-only",
            "-nocudainc",
            "-nocudalib",
            "--cuda-gpu-arch=sm_120",
            "-O2",
            "-fno-discard-value-names",
            "-S",
            "-emit-llvm",
            "-o",
            "-",
            "-",
        ],
        input=abi + src,
        text=True,
    )
