"""Multi-backend subpackage layout contract and installed-wheel discovery for EvoKernels."""

from __future__ import annotations

import ast
import importlib.util
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal

BackendStatus = Literal["active", "planned"]

PORTABLE_SHARED_MODULES: frozenset[str] = frozenset(
    {"env_config", "kv_lossless_codec", "mxfp8", "numa_pin"}
)


@dataclass(frozen=True)
class BackendLayoutSpec:
    """Canonical layout contract for one hardware backend subpackage under `evokernels`."""

    backend: str
    status: BackendStatus
    csrc_extensions: frozenset[str]
    csrc_subdirs: tuple[str, ...] = ()

    @property
    def package_name(self) -> str:
        return f"evokernels.{self.backend}"

    @property
    def lib_prefix(self) -> str:
        return f"src/evokernels/{self.backend}/"

    @property
    def xengine_prefix(self) -> str:
        return f"worker/xengine_worker/kernels_{self.backend}/"

    @property
    def allowed_suffixes(self) -> frozenset[str]:
        return frozenset({".py"}) | self.csrc_extensions

    def is_allowed_relpath(self, relpath: str) -> bool:
        clean = relpath.strip().replace("\\", "/")
        if re.fullmatch(r"\w+\.py", clean, re.ASCII):
            return True
        if re.fullmatch(r"primitives/\w+\.py", clean, re.ASCII):
            return True
        ext_alt = "|".join(re.escape(ext.lstrip(".")) for ext in sorted(self.csrc_extensions))
        if re.fullmatch(rf"csrc/\w+\.(?:{ext_alt})", clean, re.ASCII):
            return True
        for subdir in self.csrc_subdirs:
            if re.fullmatch(
                rf"csrc/{re.escape(subdir)}/\w+\.(?:{ext_alt})", clean, re.ASCII
            ):
                return True
        return False


_CUDA_CSRC_EXTS: frozenset[str] = frozenset({".cpp", ".cu", ".cuh"})
_DCU_CSRC_EXTS: frozenset[str] = frozenset({".cpp", ".hip", ".cu", ".cuh", ".h", ".hpp"})
_ASCEND_CSRC_EXTS: frozenset[str] = frozenset({".cpp", ".h", ".hpp"})
_SAIL_CSRC_EXTS: frozenset[str] = frozenset({".cpp", ".cu", ".cuh", ".h", ".hpp"})

BACKEND_LAYOUTS: dict[str, BackendLayoutSpec] = {
    "sm120": BackendLayoutSpec("sm120", "active", _CUDA_CSRC_EXTS),
    "sm90": BackendLayoutSpec("sm90", "planned", _CUDA_CSRC_EXTS),
    "sm100": BackendLayoutSpec("sm100", "planned", _CUDA_CSRC_EXTS),
    "dcu": BackendLayoutSpec("dcu", "planned", _DCU_CSRC_EXTS),
    "ascend": BackendLayoutSpec("ascend", "planned", _ASCEND_CSRC_EXTS),
    "sail": BackendLayoutSpec(
        "sail", "planned", _SAIL_CSRC_EXTS, csrc_subdirs=("kernels",)
    ),
}


def backend_layout(backend: str) -> BackendLayoutSpec:
    clean = backend.strip().lower()
    spec = BACKEND_LAYOUTS.get(clean)
    if spec is None:
        raise ValueError(
            f"Unsupported EvoKernels backend `{backend}`; expected one of {sorted(BACKEND_LAYOUTS)}"
        )
    return spec


def installed_backends() -> tuple[str, ...]:
    """Return sorted backend names whose subpackage is present in the installed `evokernels` distribution."""
    present: list[str] = []
    for name, spec in sorted(BACKEND_LAYOUTS.items()):
        if importlib.util.find_spec(spec.package_name) is not None:
            present.append(name)
    return tuple(present)


def find_forbidden_imports(source: str, *, relpath: str, backend: str) -> tuple[str, ...]:
    """Verify a Python source file inside `evokernels.<backend>` has zero engine-coupled or out-of-package imports."""
    spec = backend_layout(backend)
    tree = ast.parse(source, filename=relpath)
    allowed_lib_top = PORTABLE_SHARED_MODULES | {spec.backend}
    rel_parts = tuple(p for p in relpath.strip().replace("\\", "/").split("/") if p)
    pkg_parts = ("evokernels", spec.backend, *(rel_parts[:-1] if rel_parts else ()))

    violations: list[str] = []
    seen: set[str] = set()

    def _record(item: str) -> None:
        if item not in seen:
            seen.add(item)
            violations.append(item)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] in {"xengine_worker", "zstep_worker"}:
                    _record(alias.name)
                elif parts[0] == "evokernels" and (
                    len(parts) == 1 or parts[1] not in allowed_lib_top
                ):
                    _record(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                if up >= len(pkg_parts):
                    _record(f"relative import level={node.level} escapes package")
                    continue
                base = pkg_parts[: len(pkg_parts) - up]
                if node.module:
                    resolved = base + tuple(node.module.split("."))
                    if len(resolved) >= 2 and resolved[1] not in allowed_lib_top:
                        _record(".".join(resolved[:2]))
                else:
                    for alias in node.names:
                        if alias.name == "*":
                            if len(base) == 1:
                                _record("evokernels.*")
                        else:
                            resolved = base + (alias.name,)
                            if len(resolved) >= 2 and resolved[1] not in allowed_lib_top:
                                _record(".".join(resolved[:2]))
            elif node.module:
                parts = node.module.split(".")
                if parts[0] in {"xengine_worker", "zstep_worker"}:
                    _record(node.module)
                elif parts[0] == "evokernels":
                    if len(parts) == 1:
                        for alias in node.names:
                            if alias.name == "*" or alias.name not in allowed_lib_top:
                                _record(f"evokernels.{alias.name}")
                    elif parts[1] not in allowed_lib_top:
                        _record(f"evokernels.{parts[1]}")
    return tuple(violations)


_IGNORED_CACHE_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo"})


def validate_backend_tree(root: Path, *, backend: str) -> list[str]:
    """Validate path layout and import portability across one backend directory tree."""
    spec = backend_layout(backend)
    errors: list[str] = []
    if not root.is_dir():
        return [f"Missing backend directory: {root}"]
    seen_files = 0
    resolved_root = root.resolve()
    for path in sorted(root.rglob("*")):
        if "__pycache__" in path.parts:
            continue
        if path.is_symlink():
            rel = path.relative_to(root).as_posix()
            errors.append(f"Symlink not allowed in {spec.backend}: {rel}")
            continue
        if not path.is_file():
            continue
        if path.suffix in _IGNORED_CACHE_SUFFIXES:
            continue
        seen_files += 1
        rel = path.relative_to(root).as_posix()
        if path.resolve() != resolved_root / rel or not spec.is_allowed_relpath(rel):
            errors.append(f"Unsupported path for {spec.backend}: {rel}")
            continue
        if path.suffix == ".py":
            bad = find_forbidden_imports(
                path.read_text(encoding="utf-8"), relpath=rel, backend=spec.backend
            )
            for item in bad:
                errors.append(f"Forbidden import `{item}` in {spec.backend}/{rel}")
    if seen_files == 0:
        errors.append(f"Empty backend directory: {root}")
    return errors


__all__ = [
    "BACKEND_LAYOUTS",
    "BackendLayoutSpec",
    "PORTABLE_SHARED_MODULES",
    "backend_layout",
    "find_forbidden_imports",
    "installed_backends",
    "validate_backend_tree",
]
