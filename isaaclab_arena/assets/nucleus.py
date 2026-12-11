# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Asset roots for Arena-hosted assets."""

ARENA_STAGING_STORAGE_DIR: str = "ovstorage://isaac/Isaac/IsaacLab"
"""Internal Storage API upload root, available before publication to the S3 mirror."""

# The 6.3 asset release moved the SimReady props that the replicator kitchens reference, so the kitchens stay on 6.2.
# TODO(xyao, 2026-12-11): Load the kitchens from the 6.3 asset release once its kitchens reference the moved props.
REPLICATOR_KITCHEN_DIR: str = (
    "https://omniverse-content-staging.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/Environments/replicator_kitchen"
)
"""Replicator kitchen scenes in the staging bucket of the Isaac Sim 6.2 asset release."""
