# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Stage pinned Python sources outside the live checkout. No network access."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

PR = "b298184d533eb4e31ecf1f3f6fe5461f961ba26a"
MAIN = "6f7845a96382dea2f148166876b7a2de4cc1e91b"
JOINT = "ea452a9a3f7bcddbd49a77ecd5e83dbe15abd257"
ROOT = Path(__file__).resolve().parent
OPS = Path("vllm/models/qwen4_exp/nvidia/ops")
EXTRAS = [
    "vllm/_version.py",
    "vllm/third_party/fmha_sm100",
    "vllm/third_party/tml_fa4",
    "vllm/third_party/triton_kernels",
    "vllm/vllm_flash_attn/cute",
    "vllm/vllm_flash_attn/layers",
    "vllm/vllm_flash_attn/ops",
]


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(*args, cwd=None):
    return (
        subprocess.check_output(
            ["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", *args], cwd=cwd
        )
        .decode()
        .strip()
    )


def extract(rev, path):
    path.mkdir(exist_ok=False)
    archive = path.parent / (path.name + ".tar")
    git(
        "archive",
        "--format=tar",
        f"--output={archive}",
        rev,
        "--",
        "vllm",
        "tests/models/qwen4_exp/test_tpsp.py",
    )
    with tarfile.open(archive) as tar:
        tar.extractall(path, filter="data")
    archive.unlink()


def expected(folder):
    for row in (ROOT / "expected.sha256").read_text().splitlines():
        h, file = row.split()
        if digest(folder / file) != h:
            raise RuntimeError(f"Unexpected experiment file {file}")
        compile((folder / file).read_bytes(), file, "exec")


def diagnostic(folder):
    # Diagnostic copy only. Marker files do not require server development APIs.
    for name, line, expression in (
        (
            "qsa_indexer.py",
            "        peer = tp_group.rank_in_group ^ 2",
            "f'directed-{tp_group.rank_in_group}'",
        ),
        (
            "qsa_grouped_prefill.py",
            "            apply_output_gate(output, output_gate)",
            "f'local_gate_direct_layout-{self.rank}'",
        ),
    ):
        path = folder / OPS / name
        body = path.read_text()
        if body.count(line) != 1:
            raise ValueError(name)
        indent = line[: len(line) - len(line.lstrip())]
        marker = (
            "from pathlib import Path as _Marker\n"
            + indent
            + "import os as _marker_os\n"
            + indent
            + "(_Marker(_marker_os.environ['QSA_MARKERS']) / "
            + expression
            + ").touch()"
        )
        path.write_text(body.replace(line, line + "\n" + indent + marker), newline="\n")
        compile(path.read_text(), str(path), "exec")


def main():
    dest = Path(sys.argv[1]).resolve()
    mode = sys.argv[2]
    dest.mkdir(exist_ok=True)
    if (
        subprocess.run(
            ["git", "rev-parse", "--git-dir"], cwd=dest, capture_output=True
        ).returncode
        == 0
    ):
        raise RuntimeError("Use a scratch directory outside any Git repository")
    try:
        parent = git("rev-parse", "--verify", JOINT + "~1^{commit}")
        base = git("rev-parse", "--verify", PR + "~2^{commit}")
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Fetch the experiment branch with at least five commits"
        ) from exc
    if (parent, base) != (PR, MAIN):
        raise RuntimeError("Unexpected experiment history")
    if git(
        "diff", "--name-only", JOINT, "HEAD", "--", "vllm", "tests/models/qwen4_exp"
    ):
        raise RuntimeError("Run from the matching experiment checkout")
    trees = ["pr", "joint"]
    extract(PR, dest / "pr")
    extract(JOINT, dest / "joint")
    if mode in {"check", "all", "matrix"}:
        extract(MAIN, dest / "main")
        trees.append("main")
    expected(dest / "joint")
    if mode in {"check", "route", "all"}:
        shutil.copytree(dest / "joint", dest / "diagnostic")
        diagnostic(dest / "diagnostic")
        trees.append("diagnostic")
    # Reuse build products only. All tracked sources came from the Git objects.
    package = Path(os.environ.get("QSA_NATIVE_DIR", "vllm")).resolve()
    native = []
    if mode != "check":
        native = [*package.glob("*.so"), *(package / "vllm_flash_attn").glob("*.so")]
        if not any(p.name.startswith("_C.") and p.is_file() for p in native):
            raise RuntimeError(
                "Build the checkout or set QSA_NATIVE_DIR to the vllm directory "
                "containing compatible _C*.so files"
            )
        extras = [package / Path(p).relative_to("vllm") for p in EXTRAS]
        for tree in trees:
            for source in [*native, *extras]:
                target = dest / tree / "vllm" / source.relative_to(package)
                if source.exists() and not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.symlink_to(
                        source.resolve(), target_is_directory=source.is_dir()
                    )
    details = {
        "main": MAIN,
        "pr": PR,
        "joint": JOINT,
        "staged": trees,
        "checkout": git("rev-parse", "HEAD"),
        "native": {str(x): digest(x) for x in native} if mode != "check" else {},
    }
    (dest / "sources.json").write_text(json.dumps(details, indent=2) + "\n")
    print(json.dumps(details), flush=True)


if __name__ == "__main__":
    main()
