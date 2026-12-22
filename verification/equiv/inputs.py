"""Select a single immutable Git snapshot or a wheel without importing it."""

import hashlib
import io
import subprocess
import zipfile
import extract
from proof import require, sha

FILES = ["qwen35_ops.py", "csrc/qwen35_ops_kernels.cu"]


def load(wheel, ref):
    if wheel:
        raw = wheel.read_bytes()
        identity = {"wheel_sha256": hashlib.sha256(raw).hexdigest()}
        sources = []
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            for path in FILES:
                name = extract.root.removeprefix("src/") + path
                require(
                    archive.namelist().count(name) == 1, "missing or duplicate " + name
                )
                sources.append(archive.read(name).decode())
    else:
        commit = subprocess.check_output(
            [
                "git",
                "-C",
                str(extract.repo),
                "rev-parse",
                "--verify",
                "--end-of-options",
                (ref or "HEAD") + "^{commit}",
            ],
            text=True,
        ).strip()
        identity = {"commit": commit}
        sources = [extract.source(commit, path) for path in FILES]
    router = extract.router(sources[0])
    cuda = extract.cuda(sources[1])
    # No unreviewed input reaches Python exec or the Clang front end.
    require(
        sha(router)
        == "988ca5b566f1cbef7cf61a9c78e26a086b4924016538cf4e47d1dd9389deda0b",
        "review #6 router source drift",
    )
    require(
        sha(cuda) == "7ee182bceec2ff73d104a0dcae8aa9c7b28f044d0e8f2d3a98ecc5e135b40924",
        "review #7 grouping source drift",
    )
    return router, cuda, identity
