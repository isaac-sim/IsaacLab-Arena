# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Base task for OSMO policy servers derived from Arena client policies."""

from dataclasses import dataclass

from isaaclab_arena.assets.registries import PolicyRegistry
from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg
from osmo.tasks.base_task import BaseTask, TaskCfg
from osmo.workflows.workflow_constants import POLICY_SERVER_PORT


@dataclass(frozen=True)
class PolicyServerWorkflowResources:
    """OSMO pool and resources of a policy server that runs in its own workflow."""

    pool: str
    """OSMO pool of the server workflow."""

    platform: str
    """Hardware platform of the server task."""

    cpus: int
    """CPU cores of the server task."""

    gpus: int
    """GPUs of the server task."""

    memory: str
    """Memory of the server task."""

    storage: str
    """Storage of the server task."""


@dataclass
class PolicyServerSubmissionCfg:
    """Submission settings for the policy servers of one client policy."""

    image: str
    """Container image that runs the policy server."""


class PolicyServerTask(BaseTask):
    """OSMO server task associated with one Arena client policy type."""

    policy_type: type[PolicyBase]
    """Client policy class served by this task."""

    separate_workflow_resources: PolicyServerWorkflowResources | None = None
    """Default pool and resources of the server's own OSMO workflow, for a server that cannot share a pool with
    the Experiment Runner. None runs the server in its Run's group, next to the Experiment Runner task."""

    @classmethod
    def task_cfg_for_policy(cls, policy_cfg: PolicyCfg) -> TaskCfg:
        """Build this server's task config from a client policy config."""
        assert PolicyRegistry().get_policy_type_for_cfg(policy_cfg) is cls.policy_type
        return cls.task_cfg_type()

    @classmethod
    def connect_client_policy(cls, policy_cfg: PolicyCfg, remote_host: str) -> None:
        """Point a client policy config at this server, reached at ``remote_host`` on ``POLICY_SERVER_PORT``.

        Args:
            policy_cfg: Client policy config, changed in place.
            remote_host: Host the Experiment Runner task reaches the server at.
        """
        policy_cfg.remote_host = remote_host
        policy_cfg.remote_port = POLICY_SERVER_PORT
