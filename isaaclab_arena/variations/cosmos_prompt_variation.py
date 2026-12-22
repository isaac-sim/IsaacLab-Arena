# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build-time variation that selects the prompt file of a Cosmos Transfer camera."""

from __future__ import annotations

from dataclasses import field
from pathlib import Path
from typing import Any

from isaaclab.utils.configclass import configclass

from isaaclab_arena.variations.sequential_sampler import SequentialSamplerCfg
from isaaclab_arena.variations.variation_base import BuildTimeVariationBase, VariationBaseCfg


@configclass
class CosmosPromptVariationCfg(VariationBaseCfg):
    """Configuration for CosmosPromptVariation."""

    prompt_files: list[str] = field(default_factory=list)
    """Paths of Cosmos prompt files, one prompt per file. A file's name without its extension is its label, for
    example ``green_apple`` for ``prompts/green_apple.json``, and episode results record the label. Required when the
    variation is enabled."""

    sampler_cfg: SequentialSamplerCfg = field(default_factory=SequentialSamplerCfg)
    """Labels in the order the rebuilds of a Run take them, starting over after the last. Defaults to the labels of
    ``prompt_files`` in their order. A label listed more than once is taken more often."""


class CosmosPromptVariation(BuildTimeVariationBase):
    """Select the prompt file of a Cosmos Transfer camera; every environment of a build uses the same prompt.

    Rebuild ``k`` of a Run takes the ``k``-th label of the sampler's choices. The variation sets the camera's Cosmos
    client configuration to read that label's prompt file, which the camera does when the environment is created, so
    the configuration must reach the camera after build-time variations run, for example through the environment's
    ``env_cfg_callback``. Arena does not import Cosmos: the client configuration needs only ``prompt`` and
    ``prompt_files`` attributes, as Isaac Lab's Cosmos Transfer client configuration has, where ``prompt_files``
    replaces ``prompt``.

    Args:
        client_cfg: Cosmos client configuration of the camera, such as a ``CosmosTransferClientCfg``. The variation
            sets its ``prompt_files`` in each build.
        cfg: Prompt settings. By default the variation is off.
        name: Name of the variation on its asset.
    """

    cfg: CosmosPromptVariationCfg

    def __init__(
        self,
        client_cfg: Any,
        cfg: CosmosPromptVariationCfg | None = None,
        name: str = "cosmos_prompt",
    ):
        super().__init__(cfg=cfg if cfg is not None else CosmosPromptVariationCfg(), name=name)
        assert hasattr(client_cfg, "prompt") and hasattr(client_cfg, "prompt_files"), (
            "CosmosPromptVariation needs a Cosmos client configuration with 'prompt' and 'prompt_files' attributes;"
            f" got {type(client_cfg).__name__}."
        )
        self._client_cfg = client_cfg
        self._rebuild_index = 0

    def configure_at_build_time(self, seed: int, variation_key: str, rebuild_index: int = 0) -> None:
        # VariationBase does not keep the index, which selects this build's label.
        self._rebuild_index = rebuild_index
        super().configure_at_build_time(seed, variation_key, rebuild_index)

    def validate_replay_samples(self, samples: list[Any]) -> None:
        """Fill in the default labels, then check that each recorded label names a prompt file."""
        self._set_prompt_file_choices()
        super().validate_replay_samples(samples)

    def _set_prompt_file_choices(self) -> dict[str, str]:
        """Use every label as a choice when the sampler lists none, and check the prompt files and choices.

        Returns:
            The paths of ``cfg.prompt_files`` keyed by file name without extension.
        """
        assert self.cfg.prompt_files, (
            f"CosmosPromptVariation '{self.name}' is enabled but cfg.prompt_files is empty. List one Cosmos prompt"
            " file per prompt, for example prompt_files=[prompts/default.json,prompts/green_apple.json]."
        )
        prompt_files_by_label: dict[str, str] = {}
        for prompt_file in self.cfg.prompt_files:
            # The Cosmos client also expands patterns, but a pattern would give several prompts one label.
            assert not any(character in prompt_file for character in "*?["), (
                f"CosmosPromptVariation '{self.name}' takes one file per prompt; list the files that {prompt_file}"
                " matches."
            )
            assert Path(prompt_file).suffix.lower() in (".txt", ".json"), (
                f"CosmosPromptVariation '{self.name}': the Cosmos prompt file {prompt_file} must be a .txt or .json"
                " file."
            )
            # Checking every file at the first build stops a Run before it simulates, not at the rebuild that needs it.
            assert (
                Path(prompt_file).expanduser().is_file()
            ), f"CosmosPromptVariation '{self.name}': the prompt file {prompt_file} does not exist."
            label = Path(prompt_file).stem
            assert label not in prompt_files_by_label, (
                f"CosmosPromptVariation '{self.name}' has two prompt files labelled {label!r}:"
                f" {prompt_files_by_label[label]} and {prompt_file}. Rename one; the file name is the recorded label."
            )
            prompt_files_by_label[label] = prompt_file
        if not self.sampler.choices:
            self.sampler.set_choices(list(prompt_files_by_label))
        labels_without_files = [label for label in self.sampler.choices if label not in prompt_files_by_label]
        assert not labels_without_files, (
            f"CosmosPromptVariation '{self.name}' has no prompt file for the labels {labels_without_files}. Labels"
            f" with a prompt file: {list(prompt_files_by_label)}."
        )
        return prompt_files_by_label

    def _realize_at_build_time(self) -> None:
        prompt_files_by_label = self._set_prompt_file_choices()
        # The sampler reports the label to the variation recorder and returns the recorded label during replay.
        label = self.sampler.sample(1, start_index=self._rebuild_index)[0]
        self._client_cfg.prompt_files = [prompt_files_by_label[label]]
        # The client reads prompt_files in place of prompt; clearing prompt leaves no other prompt in the config.
        self._client_cfg.prompt = None
