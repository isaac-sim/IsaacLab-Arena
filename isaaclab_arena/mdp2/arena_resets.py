# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Record Arena episode samples and schedule scene changes in Lab's MDP2 reset sequence."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import TermContext

from isaaclab_arena.recording.common_terms import record_placement_sample, record_variation_samples
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, get_enabled_variations_by_key

if TYPE_CHECKING:
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.variations.variation_base import VariationBase
    from isaaclab_arena.variations.variation_recorder import VariationRecorder
    from isaaclab_arena.variations.variation_replay_scheduler import VariationReplayScheduler


def add_arena_reset_events(
    task: mdp2.TaskCfg,
    scene: Scene,
    variations: dict[str, list[VariationBase]],
    samples: EpisodeSamples | None,
) -> mdp2.TaskCfg:
    """Restore scene defaults before placement and apply variations to the resulting layout.

    The incoming task already contains the robot resets and any placement event.
    Preserve the previous episode's samples before placement or variations draw new ones.
    """
    from isaaclab_arena.mdp2.scene_events import scene_reset_event

    # A background can have all of its moving parts managed by scene objects.
    # Only unclaimed physics roots need a separate reset.
    for name, paths in scene.get_background_physics_paths().items():
        assert not paths, f"MDP2 cannot reset nested physics in background '{name}'"
    before = {}
    for asset in scene.assets.values():
        for name, event in asset.get_mdp2_events().items():
            assert name not in before, f"Duplicate MDP2 scene event '{name}'"
            before[name] = event

    if samples is not None:
        # Restoring poses does not draw samples. Finish those GPU writes first so the
        # host can advance the episode and sample its layout without splitting a CUDA graph.
        assert "arena_episode_start" not in before, "Duplicate MDP2 scene event 'arena_episode_start'"
        before["arena_episode_start"] = mdp2.Event(
            mdp2.Term(init=samples.startup, torch=samples.begin, capturable=False)
        )

    after = {}
    variation_resets = [
        variation.bind_reset
        for variation in get_enabled_variations_by_key(variations).values()
        if isinstance(variation, RunTimeVariationBase)
    ]
    if variation_resets:
        # These operations use the live assets. Commit earlier writes first so a variation
        # such as hiding an object takes precedence over its sampled layout.
        after["arena_variations"] = scene_reset_event(*variation_resets, commit=True)

    return mdp2.compose(mdp2.TaskCfg(events=before), task, mdp2.TaskCfg(events=after))


class EpisodeSamples:
    """Associate each episode with the layout and variations it actually used.

    A Lab reset can draw the next layout before step() returns the previous result.
    Keep one completed set of samples per environment until the report reads it.
    """

    def __init__(self, recorder: VariationRecorder, replay: VariationReplayScheduler | None):
        self.variation_recorder = recorder
        self.replay = replay
        self.indices: dict[int, int] = {}
        self.finished_samples: dict[int, dict] = {}

    def startup(self, ctx: TermContext) -> None:
        """Start a fresh episode count when Lab creates the environment."""
        self.indices.clear()
        self.finished_samples.clear()
        if self.replay is not None:
            self.replay.reset()
        self.variation_recorder.bind_env(self)

    def begin(self, mask: torch.Tensor) -> None:
        """Advance only the resetting environments, including their replay assignments."""
        worlds = mask.nonzero().flatten().tolist()
        if not worlds:
            return
        # The initial reset has no outgoing episode. Later resets can affect just part of the batch.
        previous = [world for world in worlds if world in self.indices]
        for world in previous:
            self.finished_samples[world] = self._samples(world)
            self.variation_recorder.release_episode(world, self.indices[world])
        if self.replay is not None:
            self.replay.complete_episodes(previous)
            self.replay.assign_new_episodes(worlds)
        for world in worlds:
            self.indices[world] = self.indices.get(world, -1) + 1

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
        """Read a finished episode's samples even if Lab has already started its replacement."""
        # An idle environment received no reset, so its last samples are still current.
        if episode == self.indices[world]:
            return self._samples(world)
        assert episode + 1 == self.indices[world]
        return self.finished_samples.pop(world)
