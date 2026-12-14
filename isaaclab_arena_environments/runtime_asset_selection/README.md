# Runtime rigid-object selection

This example varies the **pick object and destination at episode reset**, within one
persistent Newton simulation. Four parallel environments select a pear or red apple
and a blue bowl or deep rectangular tray on a desk. These assets come from the pinned Isaac
Lab heterogeneous tabletop catalog. Arena registers all 100 props and nine work
surfaces in its SimReady object library and uses its own `PickAndPlaceTask` and
placement relations for this example.

![Four environments changing pick objects and destinations across four episodes](../../docs/images/runtime_object_selection_2x2.gif)

The props use `simready_<lowercase Lab catalog label>` as their registry keys. Tables
use `simready_<lowercase USD filename stem without sm_>`. For example,
`simready_red_delicious_apple_a01` and `simready_desk_a01_01` can be used directly
in another Arena scene.

After syncing the checkout's Lab submodule and uv environment:

```bash
uv run python isaaclab_arena/evaluation/experiment_runner.py \
  --experiment_config isaaclab_arena_environments/runtime_asset_selection/experiment_configs/selection.yaml \
  --viz none
```

The experiment runs 16 episodes across four environments with the task's **30-second
timeout**. The default policy sends zero actions. To reproduce the short reset
preview, append `runs.reset_selection.environment_builder.env_cfg_override.episode_length_s=1.0`.
The Experiment selects Newton Warp for the DROID cameras. Add
`--record_camera_video` to the command above to enable the cameras and save
one video per camera, environment and episode. The checked-in preview tiles the
external camera recordings in environment order (0–3), with four episodes per tile.
Use `--viz newton` for the interactive Newton OpenGL viewer. The Kit viewer and
RTX cameras cannot display the reset-time mesh switches on this Lab pin.

To evaluate OpenPI with camera recording, start the [DROID π0.5 server](../../docs/pages/quickstart/running_a_real_policy/openpi.rst)
and run:

```bash
uv run python isaaclab_arena/evaluation/experiment_runner.py \
  --experiment_config isaaclab_arena_environments/runtime_asset_selection/experiment_configs/selection.yaml \
  --viz none --experience isaaclab.python.headless.kit --record_camera_video \
  runs.reset_selection.environment_builder.cameras.resolution_mode=policy_default \
  runs.reset_selection.policy.type=isaaclab_arena_openpi.policy.pi0_remote_policy.Pi0RemotePolicy
```

This launch uses Newton Warp for all three camera views and fits them to the
policy input size while preserving their aspect ratio (224×126 for DROID).

Lab loads the selected USD packages from the public Isaac Sim asset root on demand.
The Experiment writes recordings to a fresh timestamped directory.

## Configuration and API

The existing variation keeps `mode: build` as its default. Opt into reset selection
in an Experiment's `variations` mapping:

```yaml
pick_object.asset_selection.enabled: true
pick_object.asset_selection.mode: reset
pick_object.asset_selection.sampler_cfg.random_choice: true
pick_object.asset_selection.sampler_cfg.choices: [simready_pear_a01, simready_red_delicious_apple_a01]
destination.asset_selection.enabled: true
destination.asset_selection.mode: reset
destination.asset_selection.sampler_cfg.random_choice: true
destination.asset_selection.sampler_cfg.choices: [simready_kitchenware_bowl_d01, simready_tray_a01]
```

The example draws each role independently with a seeded random sampler. Repeated
names retain their sampling weight. Set `sampler_cfg.random_choice: false` for
sequential sampling in list order across episode starts.
Initial selections are reserved for construction and consumed at first reset, not
sampled twice. Partial resets update only their environment IDs; Arena's environment
reset entrypoint sorts those IDs before assigning episode records.

Python callers can query the stable scene role without changing its shared identity:

```python
pick_object.get_selected_registry_names(env_ids=[3, 1])
env.unwrapped.arena_world.get_aabb_in_local_frame("pick_object")
```

The latter returns each selected asset's bounds in its rigid-body frame. All existing
spatial predicates using `ArenaWorld` consequently see the current geometry. The
role's `registry_name`, task references and scene key stay unchanged. The default
pick-and-place instruction becomes object-neutral; per-environment policy prompts
are not implemented.

## Placement and replay

The builder chooses the reset variation after Hydra overrides and before binding
recorders. It preloads a `MultiAssetSpawnerCfg(static=False)` catalogue. A reset event
calls Lab's `write_mesh_variant_to_sim()` before pose resets, relation placement and
other runtime variations. This changes collision geometry and inertial properties,
not just visual meshes.

Placement uses concrete copies of the scene roles with the selected bounds and
meshes, including spawn scale, USD variant selections and rigid-body offsets. The
existing solver and IK validator run on those copies. Each encountered asset
combination owns an ordinary layout pool within the build's fixed placement context.
The first use can therefore pause for solving; subsequent uses reuse that pool.
With `resolve_on_reset: false`, fixed layouts are retained per geometry combination
and absolute environment ID, so A → B → A restores A's layout. Pools reject invalid
fallback layouts rather than silently changing the sampled assets.

Episode JSONL stores selected registry names under `variations`, and each recorded
`placement` adds `selected_assets` with registry names and spawn-configuration
fingerprints. Replay uses the existing `recorded_variation_samples_path` option,
selects the assigned recorded names, and validates geometry fingerprints before
writing the recorded poses. A cache/source-path or configuration change can require
new recordings. Pose-only legacy records remain valid for scenes without runtime
selection; they cannot replay runtime-selected geometry safely.

## Scope

- Newton GPU MJWarp with external contacts (`use_mujoco_contacts: false`), or XPBD.
  MJWarp sleeping is off by default and incompatible with the external-contact path.
- Rigid objects only; no articulation, deformable or nested body-reference switching.
- All candidates remain preloaded, so memory grows with the catalogue. Placement
  pool count grows with the combinations actually encountered.
- Placement context is frozen per build. Rebuild after changing relations, anchors
  or candidate geometry. This is not a runtime scene/task scheduler.
- `newton.yaml` holds shared solver settings; the example preserves normal task
  failure and completion predicates.

The offline placement tools currently assume a single geometry pool. For reset-selected
assets, record placements through Experiment Runner; those tools reject this mode.

## Validation

The regression tests cover MJWarp and XPBD physics, mass and bounds after selection,
reordered partial resets, fixed-layout reuse, geometry fingerprints and replay,
USD variants and body offsets, and lazy placement-pool construction during a rollout.
The camera test checks Newton Warp RGB and depth against the selected geometry and
verifies that unaffected environments retain their images. Run the camera test in a
separate pytest process:

```bash
uv run python -m pytest -q isaaclab_arena/tests/test_runtime_asset_selection_variation.py -m 'not with_cameras'
uv run python -m pytest -q isaaclab_arena/tests/test_runtime_asset_selection_variation.py -m with_cameras
```

The example's 16-episode, four-environment smoke run exercised each of the four
pick-object/destination pairs four times, with multiple selections in every
environment. All episodes completed their one-second timeout; the zero-action policy
produced no task successes.
