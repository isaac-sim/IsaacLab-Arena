# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run Arena-authored reset terms and retain their samples for the episode report."""
from __future__ import annotations

import torch
import weakref
from copy import copy, deepcopy
from typing import TYPE_CHECKING

from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv, MDP2RLEnvCfg, ResetStep, Stage

from isaaclab_arena.recording.common_terms import record_placement_sample, record_variation_samples

if TYPE_CHECKING:
    from isaaclab_arena.variations.variation_recorder import VariationRecorder
    from isaaclab_arena.variations.variation_replay_scheduler import VariationReplayScheduler


class ArenaResetEvents:
    """Keep Arena reset callbacks and their per-episode placement and variation draws together."""

    def __init__(
        self,
        recorder: VariationRecorder,
        replay: VariationReplayScheduler | None,
        scene_terms: list[EventTermCfg],
        variation_terms: list[EventTermCfg],
    ):
        self.variation_recorder = recorder
        self.replay = replay
        self.scene_terms = scene_terms
        self.variation_terms = variation_terms
        self.indices: dict[int, int] = {}
        self.finished_samples: dict[int, dict] = {}
        self.bound_scene_terms = []
        self.bound_variation_terms = []
        self.env = None
        self.ids = None

    def install(self, cfg: MDP2RLEnvCfg) -> None:
        """Run scene resets before placement and variation writes after Lab commits placement."""
        before = mdp2.Event(mdp2.Term(torch=self.begin, capturable=False))
        cfg.task = mdp2.compose(mdp2.TaskCfg(events={"arena_episode_start": before}), cfg.task)
        cfg.reset_step = list(cfg.reset_step)
        # The first reset binds the live scene before graph capture. Later calls return immediately,
        # so binding doesn't need to interrupt the CUDA graph on every step.
        cfg.reset_step.insert(cfg.reset_step.index(ResetStep.EVENTS), Stage(self.bind))
        if self.variation_terms:
            cfg.reset_step.insert(
                cfg.reset_step.index(ResetStep.COMMIT) + 1, Stage(self.apply_variations, capturable=False)
            )

    def bind(self, env: MDP2RLEnv) -> None:
        """Resolve sensor and asset names once per live scene, including after a rebuild."""
        if self.env is not None and self.env() is env:
            return
        self.env = weakref.ref(env)
        self.indices.clear()
        self.finished_samples.clear()
        if self.replay is not None:
            self.replay.reset()
        self.variation_recorder.bind_env(self)
        self.bound_scene_terms = self._bind_terms(self.scene_terms, env)
        self.bound_variation_terms = self._bind_terms(self.variation_terms, env)

    @staticmethod
    def _bind_terms(configs: list[EventTermCfg], env: MDP2RLEnv) -> list[EventTermCfg]:
        bound = []
        for config in configs:
            term = copy(config)
            term.params = dict(config.params)
            assert term.mode == "reset", f"Arena scene event {term.func} requires mode {term.mode}"
            for key, param in term.params.items():
                if isinstance(param, SceneEntityCfg):
                    term.params[key] = deepcopy(param)
                    term.params[key].resolve(env.scene)
            if isinstance(term.func, type):
                term.func = term.func(term, weakref.proxy(env))
            bound.append(term)
        return bound

    def begin(self, mask: torch.Tensor) -> None:
        """Save the previous samples before reset assigns a new layout to the same environment."""
        self.ids = mask.nonzero().flatten()
        worlds = self.ids.tolist()
        if not worlds:
            return
        previous = [world for world in worlds if world in self.indices]
        for world in previous:
            self.finished_samples[world] = self._samples(world)
            self.variation_recorder.release_episode(world, self.indices[world])
        if self.replay is not None:
            self.replay.complete_episodes(previous)
            self.replay.assign_new_episodes(worlds)
        for world in worlds:
            self.indices[world] = self.indices.get(world, -1) + 1
        for term in self.bound_scene_terms:
            term.func(self.env(), self.ids, **term.params)

    def apply_variations(self, env: MDP2RLEnv) -> None:
        if self.ids.numel():
            for term in self.bound_variation_terms:
                term.func(env, self.ids, **term.params)

    def get_episode_index(self, world: int) -> int:
        return self.indices[world]

    def _samples(self, world: int) -> dict:
        row = {}
        for key, reader in (("placement", record_placement_sample), ("variations", record_variation_samples)):
            sample = reader(self, world)
            if sample is not None:
                row[key] = sample
        if self.replay is not None:
            row["replay_source_record_index"] = self.replay.source_record_index_for_env(world)
        return row

    def episode_samples(self, world: int, episode: int) -> dict:
        """Read the finished episode, including a final episode that Lab did not replace."""
        if episode == self.indices[world]:
            return self._samples(world)
        assert episode + 1 == self.indices[world]
        return self.finished_samples.pop(world)
