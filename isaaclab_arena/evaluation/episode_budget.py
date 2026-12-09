# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Read the explicit episode budget of an Arena Run without loading the simulator."""


def requested_episodes_per_rebuild(
    num_rebuilds: int, num_episodes: int | None, num_episodes_per_rebuild: list[int] | None
) -> list[int | None]:
    """Split a total across rebuilds or use their explicit counts. A missing episode budget yields None per rebuild."""
    assert type(num_rebuilds) is int and num_rebuilds > 0, "num_rebuilds must be a positive integer"
    if num_episodes_per_rebuild is not None:
        assert len(num_episodes_per_rebuild) == num_rebuilds, "Expected one requested episode count per rebuild"
        assert all(type(count) is int and count > 0 for count in num_episodes_per_rebuild), "Invalid episode counts"
        assert num_episodes is None or sum(num_episodes_per_rebuild) == num_episodes, "Conflicting episode budgets"
        return list(num_episodes_per_rebuild)
    if num_episodes is None:
        return [None] * num_rebuilds
    assert type(num_episodes) is int and num_episodes >= num_rebuilds, "Expected at least one episode per rebuild"
    base, remainder = divmod(num_episodes, num_rebuilds)
    return [base + int(index < remainder) for index in range(num_rebuilds)]
