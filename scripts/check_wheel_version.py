"""Reject changed wheel inputs at an already used release version."""

import os
import re
import subprocess
from pathlib import Path
from zipfile import ZipFile


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def version(project):
    # The repository uses a single static X.Y.Z version (also on Python 3.10).
    match = re.findall(r'(?m)^version\s*=\s*"(\d+\.\d+\.\d+)"\s*$', project)
    if len(match) != 1:
        raise ValueError("Expected a single static X.Y.Z version in pyproject.toml")
    return tuple(map(int, match[0].split(".")))


def check(wheel):
    base = os.environ.get("EVOKERNELS_BASE_REF", "origin/main")
    commit = git("rev-parse", "--verify", f"{base}^{{commit}}")
    previous = version(git("show", f"{commit}:pyproject.toml"))
    current = version(Path("pyproject.toml").read_text())
    inputs = ("src/evokernels", "pyproject.toml", "README.md", "LICENSE")
    changed = git("diff", "--name-only", commit, "--", *inputs) or git(
        "ls-files", "--others", "--exclude-standard", "--", *inputs
    )
    if changed and current <= previous:
        release = ".".join(map(str, previous))
        raise SystemExit(
            f"Wheel inputs differ from {base} ({release}). "
            "Bump the project version above that release and rebuild."
        )

    with ZipFile(wheel) as package:
        files = {
            name
            for name in package.namelist()
            if name.startswith("evokernels/") and not name.endswith("/")
        }
        sources = {
            str(p.relative_to("src"))
            for p in Path("src/evokernels").rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        }
        if files != sources:
            raise SystemExit(
                f"Wheel file set differs from source: {sorted(files ^ sources)}"
            )
        for name in files:
            if package.read(name) != (Path("src") / name).read_bytes():
                raise SystemExit(f"Wheel content differs from source: {name}")
        print(f"Verified {len(files)} packaged sources against the checkout")


if __name__ == "__main__":
    import sys

    check(sys.argv[1])
