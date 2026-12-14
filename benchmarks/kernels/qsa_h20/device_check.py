# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Preflight a dedicated TP4 launch in a staged source directory."""

import hashlib
import json
import socket
import sys
from pathlib import Path

import torch
import vllm._C
from prepare import expected

import vllm


def main():
    version = sys.version_info[:3]
    if not ((3, 13, 13) <= version < (3, 14) or version >= (3, 14, 4)):
        raise RuntimeError("Use Python 3.13.13+ in the 3.13 series, or 3.14.4+")
    root = Path.cwd()
    if Path(vllm.__file__).resolve().parent != root / "vllm":
        raise RuntimeError(f"Wrong source {vllm.__file__}")
    native = Path(vllm._C.__file__).resolve()
    if not any(p.resolve() == native for p in (root / "vllm").glob("_C.*so")):
        raise RuntimeError("Loaded a different vLLM native extension")
    if root.name == "joint":
        expected(root)
    if torch.accelerator.device_count() != 4:
        raise RuntimeError("Expose exactly four reserved H20 GPUs")
    gpus = []
    for i in range(4):
        prop = torch.cuda.get_device_properties(i)
        free, total = torch.accelerator.get_memory_info(torch.device("cuda", i))
        if "H20" not in prop.name or (prop.major, prop.minor) != (9, 0):
            raise RuntimeError(f"Expected H20. Got {prop.name}")
        if free < 0.93 * total:
            raise RuntimeError(f"Device {i} does not look idle")
        gpus.append(
            dict(
                name=prop.name,
                uuid=str(getattr(prop, "uuid", i)),
                free=free,
                total=total,
            )
        )
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 18061))
    h = hashlib.sha256(
        (root / "vllm/models/qwen4_exp/nvidia/qsa.py").read_bytes()
    ).hexdigest()
    print(
        "QSA_RUNTIME "
        + json.dumps(
            dict(
                python=version,
                torch=torch.__version__,
                cuda=torch.version.cuda,
                nccl=torch.cuda.nccl.version(),
                source=vllm.__file__,
                qsa=h,
                native=str(Path(vllm._C.__file__).resolve()),
                gpus=gpus,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
