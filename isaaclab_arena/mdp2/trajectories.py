# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Record native MDP2 actions and pre-reset scene states in Lab's episode dataset format."""

from __future__ import annotations

import torch
from pathlib import Path
from typing import TYPE_CHECKING

from isaaclab.envs.mdp.recorders.recorders_cfg import InitialStateRecorderCfg, PostStepStatesRecorderCfg
from isaaclab.managers import RecorderManager, RecorderManagerBaseCfg, RecorderTerm, RecorderTermCfg
from isaaclab.utils import configclass
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab_arena.terms.recorders import EndEffectorPosesRecorderCfg
from isaaclab_arena.utils.configclass import combine_configclass_instances

if TYPE_CHECKING:
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.evaluation.arena_run import ArenaRunCfg


class MDP2ActionRecorder(RecorderTerm):
    """Read commands, applied targets and gripper state without an action manager."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # Bind once. These buffers hold the targets actually written after scaling and clipping.
        self.target_fields = []
        self.grippers = {}
        self.all_targets_known = True
        for slot in env.mdp.action_slots:
            action = env.cfg.task.actions.get(slot.name)
            if isinstance(action, mdp2.DirectAction):
                target, subset = action.target, action.subset
            elif isinstance(action, mdp2.Action) and action.term is mdp.binary_joint_position:
                target, subset = action.outputs["joint_pos_target"], action.inputs["joint_ids"]
            else:
                # Arbitrary Lab terms can write several fields or change them conditionally.
                self.all_targets_known = False
                continue
            ids = slice(None)
            if subset is not None:
                if subset.dim != "joints":
                    self.all_targets_known = False
                    continue
                ids = env.scene[subset.entity].find_joints(list(subset.patterns))[0]
            targets = env.scene_data.data(target.entity, target.field).torch
            self.target_fields.append((targets, ids))
            if isinstance(action, mdp2.Action):
                positions = env.scene_data.data(target.entity, "joint_pos").torch
                self.grippers[slot.name] = (positions, targets, ids, action.params)

    def _gripper_states(self, env_ids=None) -> dict:
        values = {}
        for name, (positions, targets, ids, params) in self.grippers.items():
            opened, closed = params["open_position"], params["close_position"]
            assert closed != opened, "Binary gripper open and close commands must be distinct"
            position = (positions[:, ids] - opened) / (closed - opened)
            state = {"position": position if env_ids is None else position[env_ids]}
            if env_ids is None:
                state["is_commanded_open"] = (targets[:, ids] == opened).all(dim=-1)
            values[name] = state
        return values

    def record_pre_step(self):
        return "actions", self._env.actions.torch

    def record_post_step(self):
        return "states/kinematics", self._gripper_states()

    def record_post_reset(self, env_ids):
        return "initial_state/kinematics", self._gripper_states(env_ids)

    def processed_actions(self) -> torch.Tensor | None:
        """Return targets only if every action has a known mapping to actuator buffers."""
        if self.all_targets_known and self.target_fields:
            return torch.cat([buffer[:, ids] for buffer, ids in self.target_fields], dim=1)
        return None


@configclass
class MDP2ActionRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = MDP2ActionRecorder


def requires_physics_step_recording(cfg: RecorderManagerBaseCfg) -> bool:
    """Check for recorder callbacks that must run after each physics substep."""
    default = RecorderTerm.record_post_physics_decimation_step
    return any(
        isinstance(term, RecorderTermCfg) and term.class_type.record_post_physics_decimation_step is not default
        for term in vars(cfg).values()
    )


def dataset_recorder_cfg(
    run: ArenaRunCfg, builder: ArenaEnvBuilder | None, results_path: Path, rebuild: int
) -> RecorderManagerBaseCfg | None:
    """Combine authored recorder terms with optional native state and action recording."""
    task_terms = embodiment_terms = None
    embodiment = None
    if builder is not None:
        embodiment = builder.arena_env.embodiment
        task_terms = builder.arena_env.task.get_recorder_term_cfg()
        if embodiment is not None:
            embodiment_terms = embodiment.get_recorder_term_cfg(record_trajectories=False)
    if not (run.environment_builder.record_trajectories or task_terms or embodiment_terms):
        return None
    cfg = combine_configclass_instances(
        "MDP2RecordersCfg", task_terms, embodiment_terms, bases=(RecorderManagerBaseCfg,)
    )
    if run.environment_builder.record_trajectories:
        # Lab's state recorders read the scene directly. Only the action and gripper data need MDP2 access.
        cfg.record_initial_state = InitialStateRecorderCfg()
        cfg.record_post_step_states = PostStepStatesRecorderCfg()
        cfg.record_mdp2_actions = MDP2ActionRecorderCfg()
        if embodiment is not None:
            for index, sensor in enumerate(embodiment.get_ee_frame_transformer_names()):
                term = EndEffectorPosesRecorderCfg(
                    frame_transformer_name=sensor, asset_name=embodiment.get_ee_frame_asset_name(sensor)
                )
                setattr(cfg, f"record_end_effector_poses_{index}", term)
    cfg.dataset_export_dir_path = str(results_path.parent)
    cfg.dataset_filename = f"dataset_{run.name}_rebuild{rebuild}"
    return cfg


class MDP2Trajectories(RecorderManager):
    """Use Lab's recorder buffers, dataset settings and exporter at MDP2 episode boundaries."""

    def get_episode(self, env_id):
        episode = super().get_episode(env_id)
        episode.seed = self._env.cfg.seed
        return episode

    def start(self, worlds: torch.Tensor) -> None:
        if len(worlds):
            self.reset(worlds)
            self.record_post_reset(worlds)

    def before_reset(self, lab) -> None:
        self.record_post_step()
        if "record_mdp2_actions" in self.active_terms:
            processed = self.get_term("record_mdp2_actions").processed_actions()
            if processed is not None:
                self.add_to_episodes("processed_actions", processed)
            if "policy" in lab.obs_buf:
                self.add_to_episodes("obs/policy", lab.obs_buf["policy"])
        ended = lab.transition.done.torch.nonzero().flatten()
        if len(ended):
            self.record_pre_reset(ended, force_export_or_skip=False)

    def finish(self, world: int, index: int, success: bool | None) -> None:
        ids = [world]
        identity = torch.tensor([world, index], device=self._env.device)
        self.add_to_episodes("episode_id", {"env_id": identity[:1], "episode_in_env": identity[1:]}, ids)
        self.set_success_to_episodes(
            ids, torch.tensor([-1 if success is None else int(success)], device=self._env.device)
        )
        self.export_episodes(ids)
