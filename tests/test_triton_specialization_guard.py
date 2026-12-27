"""Deterministic AST guard for Triton `do_not_specialize` on SM120 kernels.

Prevents runtime Triton JIT specialization explosions (e.g. compiling new PTX
variants on every serving batch when CUDA-graph / block-table views change row
strides, slot-index strides, request counts, or sequence lengths).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import re
import unittest

from evokernels import sm120

# Dynamic scalar parameters that routinely vary across serving batches and must
# be listed in `@triton.jit(do_not_specialize=[...])` on launchable kernels.
_DYNAMIC_PARAM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^stride_[A-Za-z0-9_]+$"),
    re.compile(
        r"^(?:num_reqs|num_requests|num_rows|num_tokens|num_blocks|"
        r"num_cache_blocks|num_valid_rows|num_valid_seqs|num_valid_tokens|"
        r"draft_budget|seq_len|max_seq_len|kv_len|active_rows|batch_size|"
        r"vocab_size)$"
    ),
)

# Grandfathered legacy modules that predate the vLLM-0.36 specialization audit.
# Any NEW `.py` module added under `src/evokernels/sm120/` is automatically
# subject to strict `do_not_specialize` enforcement.
_LEGACY_EXEMPT_MODULES: frozenset[str] = frozenset(
    {
        "certified_lm_head.py",
        "dsv41_native_ops.py",
        "hy4_ops.py",
        "primitives/fp8_block128_gemm.py",
        "primitives/mla_absorbed.py",
        "primitives/rmsnorm.py",
        "primitives/rope.py",
        "primitives/stream_widen.py",
        "qwen35_dense_ops.py",
        "qwen35_ops.py",
        "qwen4_ops.py",
        "tree_gdn.py",
    }
)


@dataclass(frozen=True)
class SpecializationFinding:
    rule_id: str
    relpath: str
    lineno: int
    kernel_name: str
    message: str

    def format(self) -> str:
        return (
            f"[{self.rule_id}] {self.relpath}:{self.lineno} `{self.kernel_name}`: "
            f"{self.message}"
        )


def _is_triton_jit_decorator(dec: ast.expr) -> tuple[bool, ast.Call | None]:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Attribute) and target.attr == "jit":
        if isinstance(target.value, ast.Name) and target.value.id == "triton":
            return True, dec if isinstance(dec, ast.Call) else None
    return False, None


def _is_constexpr_annotation(annotation: ast.expr | None) -> bool:
    if annotation is None:
        return False
    text = ast.unparse(annotation)
    return text == "tl.constexpr" or text.endswith(".constexpr")


def _calls_program_id(fn: ast.FunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "program_id":
                return True
            if isinstance(node.func, ast.Name) and node.func.id == "program_id":
                return True
    return False


def _extract_do_not_specialize(call: ast.Call | None) -> tuple[list[str], bool]:
    """Return `(names, parse_ok)` for the `do_not_specialize` keyword argument."""
    if call is None:
        return [], True
    for kw in call.keywords:
        if kw.arg == "do_not_specialize":
            if isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                names: list[str] = []
                for elt in kw.value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        names.append(elt.value)
                    else:
                        return [], False
                return names, True
            return [], False
    return [], True


def is_dynamic_specialization_param(name: str) -> bool:
    """Return True if `name` matches a runtime-varying stride/size parameter."""
    return any(pat.match(name) for pat in _DYNAMIC_PARAM_PATTERNS)


def audit_triton_source(
    source: str,
    *,
    relpath: str,
    enforce_required_params: bool = True,
) -> list[SpecializationFinding]:
    """Audit all `@triton.jit` functions in `source` for `do_not_specialize` hygiene."""
    tree = ast.parse(source, filename=relpath)
    findings: list[SpecializationFinding] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        jit_call: ast.Call | None = None
        is_jit = False
        for dec in node.decorator_list:
            matched, call = _is_triton_jit_decorator(dec)
            if matched:
                is_jit = True
                jit_call = call
                break
        if not is_jit:
            continue

        all_args = [
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
        ]
        arg_names = [a.arg for a in all_args]
        arg_set = set(arg_names)
        constexpr_args = {
            a.arg for a in all_args if _is_constexpr_annotation(a.annotation)
        }
        dns_names, parse_ok = _extract_do_not_specialize(jit_call)
        if not parse_ok:
            findings.append(
                SpecializationFinding(
                    rule_id="TRITON-DNS-002",
                    relpath=relpath,
                    lineno=node.lineno,
                    kernel_name=node.name,
                    message=(
                        "do_not_specialize must be a static literal list/tuple of parameter "
                        "names | why: non-literal expressions prevent deterministic audit "
                        "| Fix: pass a literal list such as do_not_specialize=['stride_x']."
                    ),
                )
            )
            continue

        dns_set = set(dns_names)
        unknown = sorted(dns_set - arg_set)
        if unknown:
            findings.append(
                SpecializationFinding(
                    rule_id="TRITON-DNS-003",
                    relpath=relpath,
                    lineno=node.lineno,
                    kernel_name=node.name,
                    message=(
                        f"do_not_specialize references unknown parameter(s) {unknown} "
                        "| why: Triton ignores or rejects misspelled specialization exclusions "
                        "| Fix: match exact parameter names in the kernel signature."
                    ),
                )
            )

        bad_constexpr = sorted(dns_set & constexpr_args)
        if bad_constexpr:
            findings.append(
                SpecializationFinding(
                    rule_id="TRITON-DNS-004",
                    relpath=relpath,
                    lineno=node.lineno,
                    kernel_name=node.name,
                    message=(
                        f"do_not_specialize lists tl.constexpr parameter(s) {bad_constexpr} "
                        "| why: constexpr parameters are compile-time constants and cannot be "
                        "unspecialized | Fix: remove constexpr names from do_not_specialize."
                    ),
                )
            )

        if not enforce_required_params or not _calls_program_id(node):
            continue

        missing = [
            a.arg
            for a in all_args
            if a.arg not in constexpr_args
            and is_dynamic_specialization_param(a.arg)
            and a.arg not in dns_set
        ]
        if missing:
            quoted = ", ".join(repr(name) for name in missing)
            findings.append(
                SpecializationFinding(
                    rule_id="TRITON-DNS-001",
                    relpath=relpath,
                    lineno=node.lineno,
                    kernel_name=node.name,
                    message=(
                        f"missing do_not_specialize for dynamic parameter(s) {missing} "
                        "| why: Triton specializes on divisibility/value of dynamic strides "
                        "and batch/request counts, triggering serving-time recompilation "
                        f"| Fix: add @triton.jit(do_not_specialize=[{quoted}, ...])."
                    ),
                )
            )
    return findings


class TritonSpecializationGuardTests(unittest.TestCase):
    def test_audited_sm120_triton_kernels_declare_do_not_specialize(self) -> None:
        root = Path(sm120.__file__).parent
        audited_files: list[str] = []
        all_findings: list[SpecializationFinding] = []

        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(root).as_posix()
            enforce_required = rel not in _LEGACY_EXEMPT_MODULES
            if enforce_required:
                audited_files.append(rel)
            all_findings.extend(
                audit_triton_source(
                    path.read_text(encoding="utf-8"),
                    relpath=rel,
                    enforce_required_params=enforce_required,
                )
            )

        # Ensure the newly added vLLM-0.36 kernel modules are actively audited,
        # and every grandfathered legacy path exists and is still genuinely needed.
        self.assertIn("gdn_replayssm.py", audited_files)
        self.assertIn("nvfp4_qsa_kv.py", audited_files)
        for legacy_rel in sorted(_LEGACY_EXEMPT_MODULES):
            legacy_path = root / legacy_rel
            self.assertTrue(
                legacy_path.is_file(),
                f"Stale entry in _LEGACY_EXEMPT_MODULES: {legacy_rel}",
            )
            legacy_findings = audit_triton_source(
                legacy_path.read_text(encoding="utf-8"),
                relpath=legacy_rel,
                enforce_required_params=True,
            )
            self.assertTrue(
                legacy_findings,
                f"Legacy module {legacy_rel} now passes cleanly; remove it from "
                "_LEGACY_EXEMPT_MODULES.",
            )

        if all_findings:
            details = "\n".join(f.format() for f in all_findings)
            self.fail(f"Triton specialization guard failed:\n{details}")

    def test_guard_catches_missing_dynamic_params_with_actionable_message(self) -> None:
        bad_source = """
import triton
import triton.language as tl

@triton.jit
def _bad_kernel(ptr, stride_slot_indices, num_reqs, draft_budget, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    _ = ptr, stride_slot_indices, num_reqs, draft_budget, BLOCK, pid
"""
        findings = audit_triton_source(bad_source, relpath="synthetic_bad.py")
        self.assertEqual(len(findings), 1)
        msg = findings[0].format()
        self.assertIn("[TRITON-DNS-001]", msg)
        self.assertIn("stride_slot_indices", msg)
        self.assertIn("num_reqs", msg)
        self.assertIn("draft_budget", msg)
        self.assertIn("Fix:", msg)

    def test_guard_skips_device_helpers_and_catches_typos_and_constexpr_conflicts(self) -> None:
        source = """
import triton
import triton.language as tl

@triton.jit
def _device_helper(x, stride_unused):
    return x + stride_unused

@triton.jit(do_not_specialize=["stride_x", "typo_param", "BLOCK"])
def _misconfigured_kernel(ptr, stride_x, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    _ = ptr, stride_x, BLOCK, pid
"""
        findings = audit_triton_source(source, relpath="synthetic_check.py")
        rule_ids = {f.rule_id for f in findings}
        self.assertEqual(rule_ids, {"TRITON-DNS-003", "TRITON-DNS-004"})
        # Device helper without tl.program_id should not trigger TRITON-DNS-001.
        self.assertTrue(all(f.kernel_name == "_misconfigured_kernel" for f in findings))

    def test_guard_accepts_properly_annotated_kernel(self) -> None:
        good_source = """
import triton
import triton.language as tl

@triton.jit(do_not_specialize=["stride_slot_indices", "num_reqs", "draft_budget"])
def _good_kernel(ptr, stride_slot_indices, num_reqs, draft_budget, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    _ = ptr, stride_slot_indices, num_reqs, draft_budget, BLOCK, pid
"""
        self.assertEqual(
            audit_triton_source(good_source, relpath="synthetic_good.py"), []
        )


if __name__ == "__main__":
    unittest.main()
