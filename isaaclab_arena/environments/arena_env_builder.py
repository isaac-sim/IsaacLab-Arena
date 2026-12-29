# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import datetime
import gymnasium as gym
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from isaaclab.devices.device_base import DevicesCfg
from isaaclab.envs import ManagerBasedRLMimicEnv
from isaaclab.envs.manager_based_env import ManagerBasedEnv
from isaaclab.envs.mdp import time_out
from isaaclab.managers import EventTermCfg, TerminationTermCfg
from isaaclab.managers.recorder_manager import RecorderManagerBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab_newton.physics import NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_teleop import IsaacTeleopCfg

import isaaclab_arena_curobo  # noqa: F401
from isaaclab_arena.assets.registries import DeviceRegistry, PolicyRegistry
from isaaclab_arena.embodiments.no_embodiment import NoEmbodiment
from isaaclab_arena.environment_spec.env_cfg_override import apply_env_cfg_override
from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg, CameraResolutionMode, EnvType
from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import (
    ArenaPhysicsCfg,
    IsaacArenaManagerBasedMimicEnvCfg,
    IsaacLabArenaManagerBasedRLEnvCfg,
)
from isaaclab_arena.environments.relation_solver_interface import (
    make_placement_event,
    prepare_live_relation_placement,
    prepare_recorded_relation_placement,
)
from isaaclab_arena.progress_tracking.task_progress_cfg import TaskProgressCfg
from isaaclab_arena.recording.common_terms import PlacementEpisodeRecorderTermCfg, VariationEpisodeRecorderTermCfg
from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderTermCfg
from isaaclab_arena.recording.progress_terms import ProgressEpisodeRecorderTermCfg
from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
from isaaclab_arena.relations.placement_diagnostics import PlacementDiagnostics
from isaaclab_arena.relations.relation_solver_params import RelationSolverParams
from isaaclab_arena.relations.runtime.placement_events import PLACEMENT_RESET_EVENT_NAME
from isaaclab_arena.relations.runtime.placement_sampler import (
    PlacementSampler,
    RecordedPlacementSampler,
    serialize_placement_samples,
    supports_recorded_placement,
)
from isaaclab_arena.tasks.no_task import NoTask
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.tasks.terminations import task_success_from_progress
from isaaclab_arena.terms.events import ResetBackgroundPhysics
from isaaclab_arena.terms.recorders import ArenaEnvRecorderManagerCfg
from isaaclab_arena.utils.configclass import combine_configclass_instances, make_configclass
from isaaclab_arena.utils.isaaclab_utils.newton_warp_renderer import configure_arena_newton_warp_renderer
from isaaclab_arena.utils.isaaclab_utils.simulation_app import configure_simulation_launch, prepare_standalone_runtime
from isaaclab_arena.utils.multiprocess import get_local_rank
from isaaclab_arena.utils.physics_backend import PhysicsBackend
from isaaclab_arena.variations import variations_hydra, variations_printing
from isaaclab_arena.variations.recorded_variation_replay import configure_recorded_variation_replay
from isaaclab_arena.variations.variation_base import (
    BuildTimeVariationBase,
    RunTimeVariationBase,
    VariationBase,
    get_enabled_variations_by_key,
)
from isaaclab_arena.variations.variation_recorder import VariationRecorder
from isaaclab_arena.variations.variation_replay_scheduler import VariationReplayScheduler

if TYPE_CHECKING:
    from isaaclab_experimental.envs import MDP2RLEnv, MDP2RLEnvCfg

    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.policy.policy_base import PolicyCfg
    from isaaclab_arena.tasks.task_base import TaskBase


class ArenaEnvBuilder:
    """Build Isaac Lab configurations and registered environments from an Arena environment.

    ``cfg.env_type`` selects a manager-based environment or an experimental Isaac Lab MDP2 environment.
    """

    def __init__(
        self,
        arena_env: IsaacLabArenaEnvironment,
        cfg: ArenaEnvBuilderCfg,
        hydra_overrides: list[str] | None = None,
        rebuild_index: int = 0,
        policy_cfg: PolicyCfg | None = None,
    ):
        """Create a builder for one Arena environment.

        Args:
            arena_env: The composed Arena environment to build.
            cfg: Builder options such as the environment count and camera resolution mode.
            hydra_overrides: Variation overrides applied when the environment config is composed.
            rebuild_index: Index of this build among the rebuilds of an Experiment Run; 0 for a single build.
            policy_cfg: Config of the registered policy that will drive the environment. Required by
                ``cfg.cameras.resolution_mode`` ``policy_default`` to fit the embodiment cameras to the policy.
        """
        self.arena_env = arena_env
        self.cfg = cfg
        self.hydra_overrides = hydra_overrides
        self.rebuild_index = rebuild_index
        self.policy_cfg = policy_cfg
        # Prompt variations and the camera must use the same settings for this build.
        self.cosmos_client_cfg = self._make_cosmos_client_cfg()
        self.interactive_scene_cfg = InteractiveSceneCfg(
            num_envs=cfg.num_envs, env_spacing=cfg.env_spacing, replicate_physics=False
        )
        # How live relation placement filled its pool in the last build_env_cfg(), or None when that build solved no
        # relations or failed.
        self.placement_diagnostics: PlacementDiagnostics | None = None
        self._build_time_variation_samples: dict[str, Any] = {}

    @property
    def build_time_variation_samples(self) -> dict[str, Any]:
        """Return an independent JSON-ready copy of the last build's samples keyed by ``<asset>.<variation>``."""
        return deepcopy(self._build_time_variation_samples)

    def _apply_camera_resolution_mode(self) -> None:
        """Resize the embodiment camera rig as selected by ``cfg.cameras.resolution_mode``."""
        if self.cfg.cameras.resolution_mode == CameraResolutionMode.EMBODIMENT_DEFAULT:
            return
        assert self.cfg.cameras.resolution_mode == CameraResolutionMode.POLICY_DEFAULT
        embodiment = self.arena_env.embodiment
        assert embodiment is not None, "cameras.resolution_mode 'policy_default' requires an environment embodiment"
        assert (
            embodiment.enable_cameras
        ), "cameras.resolution_mode 'policy_default' requires embodiment cameras to be enabled"
        assert (
            embodiment.camera_config is not None
        ), "cameras.resolution_mode 'policy_default' requires an embodiment camera rig"
        assert self.policy_cfg is not None, "cameras.resolution_mode 'policy_default' requires the policy config"
        policy_type = PolicyRegistry().get_policy_type_for_cfg(self.policy_cfg)
        policy_image_size = policy_type.default_image_size(self.policy_cfg)
        assert policy_image_size is not None, (
            "cameras.resolution_mode 'policy_default' requires a policy that declares a default image size"
            f" (PolicyBase.default_image_size), but {policy_type.__name__} declares none; select"
            " 'embodiment_default' instead"
        )
        scale = self.cfg.cameras.resolution_scale
        scaled_image_size = tuple(round(side * scale) for side in policy_image_size)
        embodiment.camera_config.fit_resolution(*scaled_image_size)

    def _apply_camera_renderer(self) -> None:
        """Select the renderer of the embodiment camera rig as ``cfg.cameras.renderer`` asks."""
        embodiment = self.arena_env.embodiment
        if embodiment is not None and embodiment.camera_config is not None:
            # Set the default too: the rig belongs to the environment, which a later build may reuse.
            embodiment.camera_config.set_renderer(self.cfg.cameras.renderer)

    def _make_cosmos_client_cfg(self) -> Any | None:
        """Prepare the optional client settings before the builder collects variations."""
        cfg = self.cfg.cameras.cosmos
        if cfg is None:
            return None
        if cfg.prompt_file is not None:
            path = Path(cfg.prompt_file).expanduser()
            assert path.suffix.lower() in (".txt", ".json"), "cameras.cosmos.prompt_file must be a .txt or .json file"
            assert path.is_file(), f"Cosmos prompt file does not exist: {path}"
        try:
            from isaaclab_cosmos_transfer import CosmosTransferClientCfg
        except ModuleNotFoundError as error:
            if error.name not in ("isaaclab_cosmos_transfer", "isaaclab_neural_bridge"):
                raise
            raise ImportError(
                "Cosmos cameras require the isaaclab_demos client packages. Install them from the Arena repository"
                " root with 'uv sync --frozen --inexact --only-group cosmos-transfer'."
            ) from error

        client = CosmosTransferClientCfg(prompt_files=cfg.prompt_file)
        if cfg.endpoint is not None:
            client.endpoint = cfg.endpoint
        return client

    def _apply_cosmos_camera(self, env_cfg: IsaacLabArenaManagerBasedRLEnvCfg) -> None:
        """Replace one scene camera's RGB with Cosmos output at the original observation size."""
        cfg = self.cfg.cameras.cosmos
        if cfg is None:
            return
        from isaaclab_cosmos_transfer import cosmos_camera, episode_frame_budget

        # A callback or override can change the scene after the builder config was validated.
        assert env_cfg.scene.num_envs == 1, "Cosmos Transfer requires scene.num_envs=1"
        camera = getattr(env_cfg.scene, cfg.camera, None)
        assert isinstance(camera, CameraCfg), (
            f"cameras.cosmos.camera {cfg.camera!r} is not a scene camera. "
            "Enable cameras in the environment and check the camera name."
        )
        client = self.cosmos_client_cfg
        assert client is not None
        # The callback and overrides can change both the episode duration and capture period.
        _, _, client.max_episode_frames = episode_frame_budget(env_cfg, camera.update_period)
        generated_camera = cosmos_camera(camera, client, near=cfg.near, far=cfg.far)
        # The budget counts control steps. Eager sensors would also capture on physics substeps.
        generated_camera.render_on_demand = True
        setattr(env_cfg.scene, cfg.camera, generated_camera)

    @property
    def resolved_physics_backend(self) -> PhysicsBackend:
        """Return the physics backend selected for this build (CLI preset or environment default)."""
        return self.cfg.presets if self.cfg.presets is not None else self.arena_env.default_physics_backend

    def _prepare_relation_placement(
        self,
        scheduler: VariationReplayScheduler | None,
    ) -> PlacementSampler | RecordedPlacementSampler | None:
        """Prepare live or recorded relation placement.

        Recorded placement validates and binds native samples without constructing
        a solver pool. Live placement collects constrained assets and solves a pool.

        Live reset behaviour depends on ``ObjectPlacerParams.resolve_on_reset``.
        When the environment does not provide placer parameters, the builder creates
        them from ``ArenaEnvBuilderCfg``.

        * **True** (default) — registers a reset event that draws a fresh layout
          from the pool for each resetting environment.
        * **False** — assigns one fixed layout per environment and reuses it.

        Args:
            scheduler: Shared recorded-variation scheduler, if replay is enabled.

        Returns:
            The prepared live or recorded placement sampler, or ``None`` when placement is disabled.
        """
        if scheduler is not None and scheduler.variation_record.has_placement_samples:
            return prepare_recorded_relation_placement(
                replay_assets=self.arena_env.get_placement_assets(),
                scheduler=scheduler,
                num_envs=self.cfg.num_envs,
            )

        if not self.cfg.solve_relations:
            return None
        # Reachability constraints are defined in the task, so apply them before placement.
        if self.arena_env.task is not None:
            self.arena_env.task.apply_reachability_constraints()
        placement_assets = self.arena_env.scene.get_objects_with_relations()
        embodiment = self.arena_env.embodiment
        if embodiment is not None and embodiment.get_relations():
            placement_assets.append(embodiment)

        placer_params = self.arena_env.placer_params
        if placer_params is None:
            placer_params = ObjectPlacerParams(
                solver_params=RelationSolverParams(verbose=False, save_position_history=False),
            )
        if self.cfg.placement_seed is not None:
            placer_params.placement_seed = self.cfg.placement_seed
        if self.cfg.resolve_on_reset is not None:
            placer_params.resolve_on_reset = self.cfg.resolve_on_reset

        # Delists itself unless the embodiment has a registered cuRobo config.
        # TODO(xinjieyao, 2026-07-22): updated once robot-object co-placement is merged.
        placer_params.reachability_config.embodiment = self.arena_env.embodiment
        return prepare_live_relation_placement(
            placement_assets,
            num_envs=self.cfg.num_envs,
            placer_params=placer_params,
            scene_assets=self.arena_env.scene.assets.values(),
        )

    def get_all_variations(self) -> dict[str, list[VariationBase]]:
        """Return ``{asset_name: [variation, ...]}`` for every variation host in the env.

        Merges scene variations with the embodiment own variations.
        """
        scene_and_embodiment_variations = self.arena_env.scene.get_asset_variations()
        if self.arena_env.embodiment is not None:
            embodiment_variations = self.arena_env.embodiment.get_variations()
            scene_and_embodiment_variations[self.arena_env.embodiment.name] = embodiment_variations
        return scene_and_embodiment_variations

    def get_variations_catalogue_as_string(self) -> str:
        """Return a human-readable catalog of Hydra-configurable variations for this env."""
        variations: dict[str, list[VariationBase]] = self.get_all_variations()
        return variations_printing.get_variations_catalogue_as_string(variations, hydra_overrides=self.hydra_overrides)

    def get_variations_with_overrides(self) -> dict[str, list[VariationBase]]:
        """Apply this builder's Hydra overrides and return its scene and embodiment variations.

        Updates variation configs and samplers without sampling or applying their effects to assets.

        Returns:
            Variations grouped by asset name, with the configured overrides applied.
        """
        variations = self.get_all_variations()
        if self.hydra_overrides:
            variations_hydra.apply_overrides(variations, self.hydra_overrides)
        return variations

    def _build_variation_events_cfg(self, runtime_variations: list[RunTimeVariationBase]) -> Any | None:
        """Build a configclass with one EventTermCfg per enabled run-time variation.

        Returns ``None`` when no run-time variation is enabled.
        """
        # Assemble all the variations together into a single configclass.
        fields: list[tuple[str, type, EventTermCfg]] = []
        added_event_names: set[str] = set()
        for variation in runtime_variations:
            event_name, event_cfg = variation.build_event_cfg()
            assert event_name not in added_event_names, (
                f"Duplicate variation event term name '{event_name}'. "
                "Each variation must produce a unique name; consider prefixing with the asset name."
            )
            added_event_names.add(event_name)
            fields.append((event_name, EventTermCfg, event_cfg))
        if not fields:
            return None
        VariationsEventCfg = make_configclass("VariationsEventCfg", fields)
        return VariationsEventCfg()

    def _modify_recorder_cfg_dataset_filename(self, recorder_cfg: RecorderManagerBaseCfg) -> RecorderManagerBaseCfg:
        """Modify the recorder dataset filename to include the timestamp and rank."""
        base = getattr(recorder_cfg, "dataset_filename", "dataset")
        recorder_cfg.dataset_filename = (
            f"{base}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_rank{get_local_rank()}"
        )
        return recorder_cfg

    def _build_termination_manager_cfg(
        self,
        task_termination_cfg: TaskTerminationCfg,
    ) -> object:
        """Translate TaskTerminationCfg into an Isaac Lab termination configclass.

        Args:
            task_termination_cfg: Task-owned success criteria, failures, and timeout.

        Returns:
            A configclass containing the requested failure, timeout, and success terms.
        """
        termination_terms = dict(task_termination_cfg.failures)
        if task_termination_cfg.timeout_s is not None:
            termination_terms["time_out"] = TerminationTermCfg(func=time_out, time_out=True)
        success_criteria = task_termination_cfg.success

        # Install the shared success term when the task defines success criteria.
        if success_criteria:
            success_term = TerminationTermCfg(func=task_success_from_progress)
            termination_terms["success"] = success_term
        termination_fields = [(name, TerminationTermCfg, term) for name, term in termination_terms.items()]
        return make_configclass("TerminationsCfg", termination_fields)()

    def _build_episode_recorders_cfg(
        self,
        task_terms: dict[str, EpisodeRecorderTermCfg],
        environment_terms: dict[str, EpisodeRecorderTermCfg],
    ) -> object:
        """Build a configclass container with one EpisodeRecorderTermCfg field per episode recorder term.

        The built-in placement, variations, and progress terms come first, then the task's terms, then the
        environment's terms. Each name becomes a top-level key of the episode record, so names must be unique.

        Args:
            task_terms: The task's episode recorder terms, keyed by term name.
            environment_terms: The environment's episode recorder terms, keyed by term name.
        """
        terms: dict[str, EpisodeRecorderTermCfg] = {
            "placement": PlacementEpisodeRecorderTermCfg(),
            "variations": VariationEpisodeRecorderTermCfg(),
            "progress": ProgressEpisodeRecorderTermCfg(),
        }
        for added_terms in (task_terms, environment_terms):
            for name, term_cfg in added_terms.items():
                assert name not in terms, (
                    f"Episode recorder term name '{name}' is already used by a built-in or task term; choose another"
                    " name."
                )
                terms[name] = term_cfg
        fields = [(name, EpisodeRecorderTermCfg, term_cfg) for name, term_cfg in terms.items()]
        return make_configclass("EpisodeRecorderManagerCfg", fields)()

    def build_env_cfg(self) -> tuple[IsaacLabArenaManagerBasedRLEnvCfg | MDP2RLEnvCfg, dict[str, Any]]:
        """Build the environment configuration and constructor arguments without registering it.

        Applies variation overrides and build-time variations, prepares relation placement,
        and combines scene, embodiment, and task settings. Updates the components of ``arena_env`` in place.
        ``cfg.env_type`` selects a manager-based or an MDP2 config; an MDP2 environment takes no constructor arguments.

        Returns:
            An (env_cfg, env_kwargs) tuple, with constructor arguments to forward to gym.make.
        """
        prepare_standalone_runtime()
        # A failed build reports no placement diagnostics, so they are set only once the build succeeds.
        self.placement_diagnostics = None
        self._build_time_variation_samples = {}
        # Start from the configured file even if a previous build sampled a different prompt.
        if self.cfg.cameras.cosmos is not None:
            assert self.cosmos_client_cfg is not None
            self.cosmos_client_cfg.prompt_files = self.cfg.cameras.cosmos.prompt_file
        is_mdp2 = self.cfg.env_type is EnvType.MDP2
        if is_mdp2:
            from isaaclab_arena.mdp2.env_builder import assert_mdp2_buildable, build_mdp2_env_cfg

            assert_mdp2_buildable(self)

        variations = self.get_variations_with_overrides()
        enabled_variations = get_enabled_variations_by_key(variations)
        # Check the renderer independently of the environment type before sampling changes the scene.
        for variation in enabled_variations.values():
            if is_mdp2:
                variation.assert_supported_in_mdp2()
            variation.assert_supported_by_renderer(self.cfg.cameras.renderer)

        variation_replay_scheduler = None
        if self.cfg.recorded_variation_samples_path is not None:
            variation_replay_scheduler = configure_recorded_variation_replay(
                self.cfg.recorded_variation_samples_path, variations, for_mdp2=is_mdp2
            )

        listener_variations = variations
        if is_mdp2:
            # Only build-time draws use Arena's sampler listeners in MDP2.
            # Isaac Lab draws runtime samples on the device and records them as task quantities.
            listener_variations = {}
            for asset_name, asset_variations in variations.items():
                listener_variations[asset_name] = [v for v in asset_variations if isinstance(v, BuildTimeVariationBase)]
        variation_recorder = VariationRecorder()
        variation_recorder.attach(listener_variations)

        # Build-time variations can change geometry. Apply them before placement and scene construction.
        for key, variation in enabled_variations.items():
            variation.configure_at_build_time(seed=self.cfg.seed, variation_key=key, rebuild_index=self.rebuild_index)

        runtime_variations = {k: v for k, v in enabled_variations.items() if isinstance(v, RunTimeVariationBase)}
        placement_sampler = self._prepare_relation_placement(variation_replay_scheduler)
        embodiment, task, scene_cfg = self._configure_components_and_build_scene_cfg()

        env_kwargs: dict[str, Any] = {}
        if is_mdp2:
            env_cfg = build_mdp2_env_cfg(
                self.arena_env.scene,
                embodiment,
                task,
                scene_cfg,
                placement_sampler,
                runtime_variations,
                self.cfg.seed,
                physics_backend=self.resolved_physics_backend,
                env_cfg_callback=self.arena_env.env_cfg_callback,
                env_cfg_override=self.cfg.env_cfg_override,
                episode_records=(
                    variation_replay_scheduler.variation_record.episode_records if variation_replay_scheduler else ()
                ),
            )
            # Detect metrics that would be missing from the report before starting the simulation.
            recorded = {name for name, term in env_cfg.task.quantities.items() if term and term.record}
            missing = (
                task.get_episode_recorder_terms().keys() | self.arena_env.episode_recorder_terms.keys()
            ) - recorded
            assert not missing, f"Define MDP2 quantities with record=True for episode metrics {sorted(missing)}."
        else:
            # A RigidObjectSet's selected member is absent from pose-only samples, so skip unreplayable records.
            if placement_sampler is not None and supports_recorded_placement(self.arena_env.get_placement_assets()):
                variation_recorder.attach_placement_sampler(placement_sampler, serialize_placement_samples)
            env_cfg = self._build_manager_based_env_cfg(
                embodiment, task, scene_cfg, placement_sampler, list(runtime_variations.values())
            )
            env_kwargs = {
                "variation_recorder": variation_recorder,
                "variation_replay_scheduler": variation_replay_scheduler,
            }

        # Include cameras added by the environment callback when converting Arena's lights to radiance.
        configure_arena_newton_warp_renderer(env_cfg.scene)
        configure_simulation_launch(env_cfg, visualizer=self.cfg.visualizer, device=self.cfg.device)
        self._set_placement_diagnostics(placement_sampler)
        self._build_time_variation_samples = variation_recorder.build_time_samples()
        return env_cfg, env_kwargs

    def _build_manager_based_env_cfg(
        self,
        embodiment: EmbodimentBase,
        task: TaskBase,
        scene_cfg: Any,
        placement_sampler: PlacementSampler | RecordedPlacementSampler | None,
        runtime_variations: list[RunTimeVariationBase],
    ) -> IsaacLabArenaManagerBasedRLEnvCfg:
        """Build the manager-based config from the configured components, placement and run-time variations."""
        resolved_physics_backend = self.resolved_physics_backend
        observation_cfg = combine_configclass_instances(
            "ObservationCfg",
            self.arena_env.scene.get_observation_cfg(),
            embodiment.get_observation_cfg(),
            task.get_observation_cfg(),
        )
        placement_event_cfg = None
        if placement_sampler is not None:
            PlacementEventCfg = make_configclass(
                "PlacementEventCfg",
                [(PLACEMENT_RESET_EVENT_NAME, EventTermCfg, make_placement_event(placement_sampler))],
            )
            placement_event_cfg = PlacementEventCfg()
        variations_event_cfg = self._build_variation_events_cfg(runtime_variations)
        task_termination_cfg = task.get_termination_cfg()
        assert isinstance(
            task_termination_cfg, TaskTerminationCfg
        ), "Tasks must return TaskTerminationCfg with success criteria, failures, and timeout_s."
        background_physics_events_cfg = None
        background_physics_paths = self.arena_env.scene.get_background_physics_paths()
        if background_physics_paths:
            reset_background_physics = EventTermCfg(
                func=ResetBackgroundPhysics,
                mode="reset",
                params={
                    "background_prim_paths": self.arena_env.scene.get_background_physics_prim_paths(),
                    "physics_paths": background_physics_paths,
                    "referenced_paths": self.arena_env.scene.get_background_physics_referenced_paths(),
                },
            )
            BackgroundPhysicsEventsCfg = make_configclass(
                "BackgroundPhysicsEventsCfg",
                [("reset_background_physics", EventTermCfg, reset_background_physics)],
            )
            background_physics_events_cfg = BackgroundPhysicsEventsCfg()
        # Keep the background term first so its one-time snapshot observes the
        # composed startup state before any reset event can mutate scene entities.
        events_cfg = combine_configclass_instances(
            "EventsCfg",
            background_physics_events_cfg,
            embodiment.get_events_cfg(),
            self.arena_env.scene.get_events_cfg(),
            task.get_events_cfg(),
            placement_event_cfg,
            variations_event_cfg,
        )
        termination_cfg = combine_configclass_instances(
            "TerminationsCfg",
            self._build_termination_manager_cfg(task_termination_cfg),
            embodiment.get_termination_cfg(),
        )
        task_progress_cfg = None
        tracked_events = task.get_tracked_events()
        assert not tracked_events or task_termination_cfg.success, "Tracked events require task success criteria."
        if task_termination_cfg.success:
            task_progress_cfg = TaskProgressCfg(
                success_criteria=task_termination_cfg.success,
                subtasks_are_sequential=task_termination_cfg.subtasks_are_sequential,
                desired_subtask_success_state=task_termination_cfg.desired_subtask_success_state,
                tracked_events=tracked_events,
            )
        actions_cfg = embodiment.get_action_cfg()
        xr_cfg = embodiment.get_xr_cfg()
        isaac_teleop_cfg = None
        teleop_devices_cfg = None
        if self.arena_env.teleop_device is not None:
            device_registry = DeviceRegistry()
            device_cfg = device_registry.get_teleop_device_cfg(self.arena_env.teleop_device, self.arena_env.embodiment)
            if isinstance(device_cfg, IsaacTeleopCfg):
                isaac_teleop_cfg = device_cfg
            # Lab looks up an explicitly named device here, including Isaac Capture devices.
            teleop_devices_cfg = DevicesCfg(devices={self.arena_env.teleop_device.name: device_cfg})
        # Base has to be specified explicitly to avoid type errors and not lose inheritance.
        recorder_manager_cfg = combine_configclass_instances(
            "RecorderManagerCfg",
            task.get_recorder_term_cfg(),
            embodiment.get_recorder_term_cfg(record_trajectories=self.cfg.record_trajectories),
            bases=(RecorderManagerBaseCfg,),
        )
        recorder_manager_cfg = self._modify_recorder_cfg_dataset_filename(recorder_manager_cfg)
        # Eval runs overwrite the timestamped default so rebuilds do not clobber each other.
        if self.cfg.recorder_dataset_filename is not None:
            recorder_manager_cfg.dataset_filename = self.cfg.recorder_dataset_filename
        if self.cfg.recorder_dataset_export_dir_path is not None:
            recorder_manager_cfg.dataset_export_dir_path = self.cfg.recorder_dataset_export_dir_path

        rewards_cfg = combine_configclass_instances(
            "RewardsCfg",
            self.arena_env.scene.get_rewards_cfg(),
            embodiment.get_rewards_cfg(),
            task.get_rewards_cfg(),
        )

        curriculum_cfg = combine_configclass_instances(
            "CurriculumCfg",
            self.arena_env.scene.get_curriculum_cfg(),
            embodiment.get_curriculum_cfg(),
            task.get_curriculum_cfg(),
        )

        commands_cfg = combine_configclass_instances(
            "CommandsCfg",
            self.arena_env.scene.get_commands_cfg(),
            embodiment.get_commands_cfg(),
            task.get_commands_cfg(),
        )

        episode_recorders_cfg = self._build_episode_recorders_cfg(
            task.get_episode_recorder_terms(), self.arena_env.episode_recorder_terms
        )

        viewer_cfg = task.get_viewer_cfg()

        episode_length_s = task_termination_cfg.timeout_s
        if episode_length_s is None:
            # Isaac Lab still needs a numeric episode length without timeout termination.
            episode_length_s = task.get_episode_length_s()

        task_description = self.cfg.language_instruction or task.get_task_description()

        demo_recorder_config = ArenaEnvRecorderManagerCfg() if embodiment.enable_cameras else None

        # Build the environment configuration
        if not self.cfg.mimic:
            env_cfg = IsaacLabArenaManagerBasedRLEnvCfg(
                observations=observation_cfg,
                actions=actions_cfg,
                events=events_cfg,
                scene=scene_cfg,
                terminations=termination_cfg,
                task_progress=task_progress_cfg,
                rewards=rewards_cfg,
                curriculum=curriculum_cfg,
                commands=commands_cfg,
                xr=xr_cfg,
                isaac_teleop=isaac_teleop_cfg,
                teleop_devices=teleop_devices_cfg,
                recorders=recorder_manager_cfg,
                demo_recorder_config=demo_recorder_config,
                episode_recorders=episode_recorders_cfg,
                task_description=task_description,
                viewer=viewer_cfg,
            )
            # Tasks always resolve to a concrete episode length.
            env_cfg.episode_length_s = episode_length_s
        else:
            assert not isinstance(embodiment, NoEmbodiment), "Mimic mode requires an embodiment to be specified"
            assert not isinstance(task, NoTask), "Mimic mode requires a task to be specified"
            task_mimic_env_cfg = task.get_mimic_env_cfg(arm_mode=self.arena_env.embodiment.arm_mode)
            mimic_recorder_config = task_mimic_env_cfg.mimic_recorder_config
            if mimic_recorder_config is None:
                mimic_recorder_config = demo_recorder_config
            env_cfg = IsaacArenaManagerBasedMimicEnvCfg(
                observations=observation_cfg,
                actions=actions_cfg,
                events=events_cfg,
                scene=scene_cfg,
                terminations=termination_cfg,
                task_progress=task_progress_cfg,
                rewards=rewards_cfg,
                curriculum=curriculum_cfg,
                commands=commands_cfg,
                xr=xr_cfg,
                isaac_teleop=isaac_teleop_cfg,
                teleop_devices=teleop_devices_cfg,
                demo_recorder_config=demo_recorder_config,
                # Mimic stuff
                datagen_config=task_mimic_env_cfg.datagen_config,
                subtask_configs=task_mimic_env_cfg.subtask_configs,
                task_constraint_configs=task_mimic_env_cfg.task_constraint_configs,
                mimic_recorder_config=mimic_recorder_config,
                # NOTE(alexmillane, 2025-09-25): Recorders excluded from mimic env,
                # I assume that they're not needed for the mimic env.
                # recorders=recorder_manager_cfg,
                task_description=task_description,
                viewer=viewer_cfg,
            )

        # Set seed for Isaac Lab env.
        env_cfg.seed = self.cfg.seed

        arena_physics = ArenaPhysicsCfg()
        if resolved_physics_backend is PhysicsBackend.PHYSX:
            env_cfg.sim.physics = arena_physics.physx
        elif resolved_physics_backend is PhysicsBackend.NEWTON:
            env_cfg.sim.physics = arena_physics.newton
            # replicate_physics=False is not supported for Newton, so force it to True here.
            # submodules/IsaacLab/source/isaaclab/isaaclab/scene/interactive_scene_cfg.py:120
            env_cfg.scene.replicate_physics = True

        if self.arena_env.env_cfg_callback is not None:
            env_cfg = self.arena_env.env_cfg_callback(env_cfg)
        if self.cfg.env_cfg_override:
            env_cfg = apply_env_cfg_override(env_cfg, self.cfg.env_cfg_override)
        self._apply_cosmos_camera(env_cfg)
        if resolved_physics_backend is PhysicsBackend.PHYSX:
            assert isinstance(
                env_cfg.sim.physics, OvPhysxCfg
            ), "Environment configuration changed the physics backend away from PhysX."
        elif resolved_physics_backend is PhysicsBackend.NEWTON:
            assert isinstance(
                env_cfg.sim.physics, NewtonCfg
            ), "Environment configuration changed the physics backend away from Newton."
        return env_cfg

    def _configure_components_and_build_scene_cfg(self) -> tuple[EmbodimentBase, TaskBase, Any]:
        """Configure the embodiment and task for this build and return them with the merged scene config.

        Returns:
            An (embodiment, task, scene_cfg) tuple; a missing embodiment or task is replaced by its no-op version.
        """
        embodiment = self.arena_env.embodiment or NoEmbodiment()
        embodiment.configure_physics_backend(self.resolved_physics_backend)
        # Fit the cameras and select their renderer before embodiment.get_scene_cfg() and the observation cfgs read
        # their dimensions.
        self._apply_camera_resolution_mode()
        self._apply_camera_renderer()
        task = self.arena_env.task or NoTask()
        task.configure_for_embodiment(embodiment)
        scene_cfg = combine_configclass_instances(
            "SceneCfg",
            self.interactive_scene_cfg,
            self.arena_env.scene.get_scene_cfg(),
            embodiment.get_scene_cfg(),
            task.get_scene_cfg(),
        )
        return embodiment, task, scene_cfg

    def _set_placement_diagnostics(self, placement_sampler: PlacementSampler | RecordedPlacementSampler | None) -> None:
        """Record how live relation placement filled its pool, once the build has succeeded."""
        # Only live placement solves a pool. The sampler is a RecordedPlacementSampler when the build replays recorded
        # layouts, and None when it solves no relations; neither has diagnostics.
        if isinstance(placement_sampler, PlacementSampler):
            self.placement_diagnostics = placement_sampler.placement_pool.last_fill_diagnostics

    def get_entry_point(self) -> str | type[ManagerBasedRLMimicEnv]:
        """Return the entry point of the environment."""
        if self.cfg.env_type is EnvType.MDP2:
            return "isaaclab_experimental.envs:MDP2RLEnv"
        if self.cfg.mimic:
            embodiment = self.arena_env.embodiment
            assert embodiment is not None and not isinstance(
                embodiment, NoEmbodiment
            ), "Mimic mode requires an embodiment to be specified"
            return embodiment.get_mimic_env()
        else:
            return "isaaclab_arena.environments.isaaclab_arena_manager_based_env:IsaacLabArenaManagerBasedRLEnv"

    def build_registered(
        self,
        env_cfg: None | IsaacLabArenaManagerBasedRLEnvCfg | MDP2RLEnvCfg = None,
        env_kwargs: dict[str, Any] | None = None,
    ) -> tuple[str, IsaacLabArenaManagerBasedRLEnvCfg | MDP2RLEnvCfg, dict[str, Any]]:
        """Build env cfg and register the env with gym. Stop short of env.make().

        The default operation is to call with no arguments, in which case the env_cfg is built from the
        Arena description passed to the builder at construction.
        The registered constructor supplies env_kwargs even when the caller only passes cfg to gym.make.
        A registration shares samplers across constructions; close its current env before making another.
        Each construction starts fresh runtime recording and restarts recorded replay.

        Args:
            env_cfg: The optional environment cfg to use.
            env_kwargs: The optional environment kwargs to use.

        Returns:
            A ``(name, cfg, env_kwargs)`` tuple.
        """
        name = self.arena_env.name
        if env_cfg is None:
            env_cfg, env_kwargs = self.build_env_cfg()
        elif env_kwargs is None:
            env_kwargs = {}
        self.arena_env.scene.validate_simulation_cfg(env_cfg.sim)
        entry_point = self.get_entry_point()
        # The registered factory retains runtime objects for Gym-only callers.
        # VariationRecorder holds the env weakly, so the recorder does not keep a closed simulation alive.

        def create_env(**kwargs):
            # Sampler callbacks capture these objects, so preserve their identity across Gym's kwargs deepcopy.
            env_type = (
                gym.envs.registration.load_env_creator(entry_point) if isinstance(entry_point, str) else entry_point
            )
            return env_type(**(env_kwargs | kwargs))

        kwargs = {
            "env_cfg_entry_point": env_cfg,
        }
        # MDP2 configs have no demo recorder.
        demo_recorder_config = getattr(env_cfg, "demo_recorder_config", None)
        if demo_recorder_config is not None:
            kwargs["demo_recorder_cfg_entry_point"] = demo_recorder_config
        if self.arena_env.rl_framework_entry_point is not None:
            kwargs[self.arena_env.rl_framework_entry_point] = self.arena_env.rl_policy_cfg
        gym.register(
            id=name,
            entry_point=create_env,
            kwargs=kwargs,
            disable_env_checker=True,
        )
        cfg = parse_env_cfg(
            name,
            device=self.cfg.device,
            num_envs=self.cfg.num_envs,
            use_fabric=not self.cfg.disable_fabric,
        )
        return name, cfg, env_kwargs

    def make_registered(
        self,
        env_cfg: None | IsaacLabArenaManagerBasedRLEnvCfg | MDP2RLEnvCfg = None,
        env_kwargs: dict[str, Any] | None = None,
        render_mode: str | None = None,
    ) -> ManagerBasedEnv | MDP2RLEnv:
        """Build env cfg, register the env with gym, and make the env.

        The default operation is to call with no arguments, in which case the env_cfg is built from the
        Arena description passed to the builder at construction.

        Args:
            env_cfg: The optional environment cfg to use.
            env_kwargs: The optional environment kwargs to use.
            render_mode: The optional render mode to use.

        Returns:
            The environment.
        """
        env, _ = self.make_registered_and_return_cfg(env_cfg, env_kwargs, render_mode=render_mode)
        return env

    def make_registered_and_return_cfg(
        self,
        env_cfg: None | IsaacLabArenaManagerBasedRLEnvCfg | MDP2RLEnvCfg = None,
        env_kwargs: dict[str, Any] | None = None,
        render_mode: str | None = None,
    ) -> tuple[ManagerBasedEnv | MDP2RLEnv, IsaacLabArenaManagerBasedRLEnvCfg | MDP2RLEnvCfg]:
        """Build env cfg, register the env with gym, and make the env.

        The default operation is to call with no arguments, in which case the env_cfg is built from the
        Arena description passed to the builder at construction.

        Args:
            env_cfg: The optional environment cfg to use.
            env_kwargs: The optional environment kwargs to use.
            render_mode: The optional render mode to use.

        Returns:
            A tuple containing the environment and the environment configuration.
        """
        # Only the experiment runner attaches recorders and passes instructions to a policy.
        if self.cfg.env_type is EnvType.MDP2:
            assert not (
                self.cfg.record_trajectories
                or self.cfg.recorder_dataset_filename is not None
                or self.cfg.recorder_dataset_export_dir_path is not None
                or self.cfg.language_instruction is not None
            ), "Use the Experiment Runner for MDP2 trajectory recording or language instructions."
        name, cfg, _ = self.build_registered(env_cfg, env_kwargs)
        env = gym.make(name, cfg=cfg, render_mode=render_mode)
        return env, cfg
