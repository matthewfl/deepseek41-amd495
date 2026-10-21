#!/usr/bin/env python3
"""Launch the normal server inside its own delegated memory-controller leaf.

Run only through the documented systemd unit. This helper sets no memory limit;
the operator changes the server leaf's memory.high after startup completes.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path, PurePosixPath
import sys


def enter_server_leaf(cgroup_root: Path, membership: str, pid: int) -> Path:
    path = PurePosixPath(membership)
    if not path.is_absolute() or ".." in path.parts or path.name != "supervisor":
        raise ValueError("expected a delegated DelegateSubgroup=supervisor membership")
    delegated = cgroup_root.joinpath(*path.parts[1:]).parent
    if "memory" not in (delegated / "cgroup.controllers").read_text().split():
        raise ValueError("memory controller was not delegated to this unit")
    # The supervising process is already in its child, leaving the delegated
    # root empty as required by cgroup v2's no-internal-process rule.
    if (delegated / "cgroup.procs").read_text().strip():
        raise ValueError("delegated root contains processes; refusing to move them")
    (delegated / "cgroup.subtree_control").write_text("+memory\n")
    leaf = delegated / "server"
    leaf.mkdir(exist_ok=True)
    if not os.access(leaf / "memory.high", os.W_OK):
        raise PermissionError(f"memory controller leaf is not writable: {leaf}")
    (leaf / "cgroup.procs").write_text(f"{pid}\n")
    return leaf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    membership = next((line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                       if line.startswith("0::")), "")
    try:
        leaf = enter_server_leaf(Path("/sys/fs/cgroup"), membership, os.getpid())
    except (OSError, ValueError) as error:
        parser.exit(2, f"ds41 pressure qualification: {error}\n")
    print(f"ds41 pressure qualification cgroup: {leaf}", flush=True)
    launcher = Path(__file__).resolve().with_name("server.py")
    os.execv(sys.executable, [sys.executable, str(launcher), "--config", str(args.config.resolve())])


if __name__ == "__main__":
    main()
