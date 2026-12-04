# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Solve the placement pool of a Run in a separate process while Isaac Sim starts.

Placement is GPU math over asset bounding boxes and needs no running simulation, but it cannot share a process with
Isaac Sim's startup: the process would need the standalone ``pxr`` before Kit loads its own, and Kit then fails to load
its USD libraries. So the pool is solved by a child process that never starts Kit, and handed back as a
``PooledPlacementSnapshot`` through a pipe. The parent reads the pipe until the child closes it, so a pool is either
complete or absent; the Run then solves its pool itself.

Run as ``python -m isaaclab_arena.relations.placement_prefetch <write_fd>`` by ``PlacementPrefetch.start``.
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import threading
import time
import traceback
import types
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from isaaclab_arena.relations.pooled_placement_snapshot import PooledPlacementSnapshot


class PlacementPrefetch:
    """A placement pool being solved by a child process."""

    def __init__(self, process: subprocess.Popen, read_fd: int) -> None:
        self._process = process
        self._start_time = time.time()
        self._payload = bytearray()
        self._reader = threading.Thread(target=self._read_until_closed, args=(read_fd,), daemon=True)
        self._reader.start()

    @classmethod
    def start(cls, untyped_experiment: dict[str, Any], run_name: str, device: str) -> PlacementPrefetch:
        """Start solving the first-build placement pool of a Run in a child process.

        Args:
            untyped_experiment: The Experiment as read from its file, before typed configs are built.
            run_name: The Run whose pool to solve.
            device: Device the child solves on.
        """
        read_fd, write_fd = os.pipe()
        process = subprocess.Popen(
            [sys.executable, "-P", "-m", "isaaclab_arena.relations.placement_prefetch", str(write_fd)],
            stdin=subprocess.PIPE,
            pass_fds=(write_fd,),
            # The child imports Arena from the same places as this process, however they were put on the path.
            env={**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)},
        )
        os.close(write_fd)
        process.stdin.write(pickle.dumps((untyped_experiment, run_name, device)))
        process.stdin.close()
        return cls(process, read_fd)

    def _read_until_closed(self, read_fd: int) -> None:
        with os.fdopen(read_fd, "rb") as pipe:
            while chunk := pipe.read(1 << 20):
                self._payload.extend(chunk)

    def wait(self) -> PooledPlacementSnapshot | None:
        """Block until the child finishes and return its pool, or None when the child failed or found no placement."""
        self._reader.join()
        return_code = self._process.wait()
        if return_code != 0 or not self._payload:
            print(
                f"[placement-prefetch] child exited with code {return_code} and produced no pool; "
                "solving the placement pool in this process",
                flush=True,
            )
            return None
        snapshot = pickle.loads(bytes(self._payload))
        print(
            f"[placement-prefetch] pool received {time.time() - self._start_time:.1f}s after the child started",
            flush=True,
        )
        return snapshot


def _stub_kit_only_usd_modules() -> None:
    """Make the modules Arena imports at module level but only uses with a live stage importable without Kit."""
    import pxr

    if not hasattr(pxr, "PhysxSchema"):
        pxr.PhysxSchema = types.SimpleNamespace()


def _serve_remote_usd_from_local_mirror() -> None:
    """Open remote USD files from the local mirror Isaac Lab keeps under /tmp, since there is no Kit resolver."""
    from urllib.parse import urlparse

    from pxr import Usd

    stage_open = Usd.Stage.Open

    def open_from_mirror(path, *args, **kwargs):
        path = str(path)
        if path.startswith(("http://", "https://")):
            parsed = urlparse(path)
            path = os.path.join("/tmp", parsed.scheme, parsed.netloc, *parsed.path.lstrip("/").split("/"))
        return stage_open(path, *args, **kwargs)

    Usd.Stage.Open = staticmethod(open_from_mirror)


def _solve_first_build_pool(untyped_experiment: dict[str, Any], run_name: str, device: str):
    """Return the placement pool snapshot of the first build of a Run, or None when the Run places nothing live."""
    from isaaclab_arena.evaluation.arena_experiment_config_loader import build_arena_experiment_cfg
    from isaaclab_arena.evaluation.run_execution import (
        _cfg_for_rebuild,
        _episodes_per_rebuild,
        build_arena_builder_from_run_cfg,
    )
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSampler

    run_cfg = build_arena_experiment_cfg(untyped_experiment, device=device).runs[run_name]
    first_build_cfg = _cfg_for_rebuild(run_cfg, 0)
    first_build_cfg.environment_builder.num_episodes = _episodes_per_rebuild(run_cfg)[0]
    builder = build_arena_builder_from_run_cfg(first_build_cfg, rebuild_index=0)
    builder._apply_build_time_variations()
    sampler = builder._prepare_relation_placement(None)
    if not isinstance(sampler, PlacementSampler):
        return None
    return sampler.placement_pool.export_snapshot()


def _child_main(write_fd: int) -> None:
    untyped_experiment, run_name, device = pickle.load(sys.stdin.buffer)
    start_time = time.time()
    _stub_kit_only_usd_modules()
    _serve_remote_usd_from_local_mirror()
    snapshot = _solve_first_build_pool(untyped_experiment, run_name, device)
    print(f"[placement-prefetch] child solved the pool in {time.time() - start_time:.1f}s", flush=True)
    if snapshot is not None:
        with os.fdopen(write_fd, "wb") as pipe:
            pickle.dump(snapshot, pipe)


if __name__ == "__main__":
    try:
        _child_main(int(sys.argv[1]))
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
