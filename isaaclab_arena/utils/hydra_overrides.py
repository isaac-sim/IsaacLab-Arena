# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Asserting that every leftover argparse ``unknown`` token is a Hydra override."""

from __future__ import annotations

import argparse

from hydra.core.override_parser.overrides_parser import OverridesParser


def find_non_hydra_overrides(args: list[str]) -> list[str]:
    """Return the args that are not Hydra overrides, in their original order.

    Args:
        args: The arguments to check, such as argparse's leftover ``unknown`` tokens.
    """
    overrides_parser = OverridesParser.create()
    # Parse token-by-token so that each token that is not an override can be named.
    non_hydra_overrides = []
    for arg in args:
        try:
            overrides_parser.parse_overrides([arg])
        except Exception:  # noqa: BLE001 -- Hydra raises its own parse exceptions
            non_hydra_overrides.append(arg)
    return non_hydra_overrides


def assert_hydra_overrides(args: list[str], parser: argparse.ArgumentParser) -> None:
    """Assert args are all Hydra overrides.

    Args:
        args: The arguments to assert are all Hydra overrides.
        parser: The parser the args came from; used to format the error.
    """
    non_hydra_overrides = find_non_hydra_overrides(args)
    if non_hydra_overrides:
        parser.error(f"Unrecognized arguments: {' '.join(non_hydra_overrides)}")
