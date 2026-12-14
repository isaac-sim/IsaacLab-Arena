---
name: arena-runtime
description: "Selects the ready native uv or Docker runtime of an Isaac Lab-Arena checkout and builds commands that run Arena or Isaac Sim code in it. Use before running an Arena script, teleoperation, demonstration recording or replay, training, policy playback, or pytest when the session has not yet established a runtime, when a command fails with `python: command not found` or a missing container, or when deciding whether runtime validation is possible. Do not use for installing or repairing a runtime (setup-arena) or for contributor hooks and image rebuilds (dev-container)."
allowed-tools: Read Grep Glob Bash(git rev-parse --show-toplevel) Bash(id --user --name) Bash(source .venv/bin/activate) Bash(test -x .venv/bin/isaaclab) Bash(env LW_API_ENDPOINT=https://api-dev.lightwheel.net OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y isaaclab -p *) Bash(env LW_API_ENDPOINT=https://api-dev.lightwheel.net OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y isaaclab teleop *) Bash(env LW_API_ENDPOINT=https://api-dev.lightwheel.net OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y isaaclab train *) Bash(env LW_API_ENDPOINT=https://api-dev.lightwheel.net OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y isaaclab train_multigpu *) Bash(env LW_API_ENDPOINT=https://api-dev.lightwheel.net OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y isaaclab play *) Bash(docker ps *) Bash(docker exec *)
---

# Arena Runtime

Find the runtime this checkout can already use, then run Arena commands in it. An Arena checkout
runs either natively from a uv environment or inside a per-clone Docker container; neither route
requires the other. Select the route once per session and reuse it for later commands.

## Select the route

Run these read-only checks from the repository root, confirmed with `git rev-parse --show-toplevel`.

1. **Native uv:** the route is ready when `test -x .venv/bin/isaaclab` succeeds and this import
   prints a path inside the repository root:

   ```bash
   source .venv/bin/activate &&
     env LW_API_ENDPOINT=https://api-dev.lightwheel.net OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y \
       isaaclab -p -c "import isaaclab_arena; print(isaaclab_arena.__file__)"
   ```

2. **Docker:** list the running containers that mount this checkout:

   ```bash
   docker ps --filter "volume=$(git rev-parse --show-toplevel)" --format '{{.Names}}\t{{.Image}}'
   ```

   The route is ready when one container is listed and this import prints a path under
   `/workspaces/isaaclab_arena/`:

   ```bash
   docker exec --user "$(id --user --name)" <container> \
     isaaclab -p -c 'import isaaclab_arena; print(isaaclab_arena.__file__)'
   ```

   If several containers mount the checkout, ask which one to use instead of taking the first.

Choose the route as follows:

- Keep a route the user has already chosen.
- If only one route is ready, use it. A missing container is not a reason to skip runtime work when
  the native route is ready, and the reverse.
- If both are ready, use Docker and state the choice.
- If neither is ready, stop, report the failed checks, and suggest that the user installs Arena
  with the native uv or Docker route through `setup-arena`. Do not install dependencies or start a
  container here.

## Select a backend and viewer

Arena defaults to OVPhysX for physics and OVRTX for camera observations.

- In Policy Runner and Environment Runner, use `--presets physx` or `--presets ovphysx` for OVPhysX
  and `--presets newton` for Newton.
- Experiment Runner ignores `--presets`. Set `shared.environment_builder.presets=NEWTON` for Newton
  or `shared.environment_builder.presets=PHYSX` for OVPhysX. A run's own preset takes precedence.
  To change it, use a per-run override such as `runs.<name>.environment_builder.presets=NEWTON`.

Use `--viz newton` for the OpenGL GUI, `--viz newton_rtx` for an OVRTX viewport, or
`--viz none` for headless execution. The camera renderer is selected independently of the viewer.
Use the standalone runtime for OVPhysX and OVRTX since each is incompatible with an active Kit process.

## Build commands

Use `isaaclab` in the activated host environment or the Arena container. If each tool call starts
a new host shell, run `source .venv/bin/activate && isaaclab ...` in that call. To invoke the
container's CLI from the host, use `docker exec --user "$(id --user --name)" <container> isaaclab`.

| Workflow | Lab subcommand and Arena arguments |
|---|---|
| Live teleoperation and HDF5 demonstrations | Use `teleop run`, `teleop record`, or `teleop replay` with `--task` and Arena's registration callback. Replay takes a dataset file. See the [gear insertion commands](../../../docs/pages/example_workflows/newton/gear_insertion.rst). |
| RL training and playback | Use `train`, `train_multigpu`, or `play` with `--rl_library rsl_rl`, the task, and its callback. Use the [training guide](../../../docs/pages/example_workflows/reinforcement_learning/step_2_policy_training.rst) and [playback guide](../../../docs/pages/example_workflows/reinforcement_learning/step_3_evaluation.rst) for the checkpoint and environment flags. |
| Python scripts and modules | Use `-p <script.py>` for Arena's Experiment Runner and Lab's Mimic scripts, or `-p -m pytest` for tests. |

For keyboard or SpaceMouse input, use `--cloudxr_env standalone` with `teleop run` and `teleop record`.
This launches keyboard control from an activated host shell or the Arena container.

```bash
env LW_API_ENDPOINT=https://api-dev.lightwheel.net OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y isaaclab teleop run \
  --task gear_insertion \
  --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \
  --teleop_device keyboard --device cuda:0 --viz newton --cloudxr_env standalone
```

Isaac Capture starts a local OpenXR session for keyboard and SpaceMouse input. For headset
teleoperation, install the OVXR packages and use `--ovxr` with the CloudXR profile in the [XR walkthrough](../../../docs/pages/example_workflows/locomanipulation/step_2_teleoperation.rst).

- When a guide shows `python <script.py>` in an activated shell, use the selected Lab launcher's
  `-p <script.py>` form in non-interactive commands.
- In Docker, wrap shell syntax such as pipelines or redirection in `bash -c '<command>'`.
- The container mounts the repository root at `/workspaces/isaaclab_arena`. Translate paths printed
  inside the container to the host repository root before opening them or reporting them to the user.
- Run `pre-commit`, lint, and other host tooling on the host for both routes.

## Hand off

- Use `setup-arena` to install, repair, or start a runtime.
- Use `dev-container` for contributor hooks, image rebuilds, and container recreation.
- Use the workflow skill for the task itself, such as `run-tests`, `run-experiment`, or
  `author-environment`, with the route selected here.

## References

- [Evaluation scenarios](evaluations.md)
- [Installation workflow](../../../docs/pages/quickstart/installation.rst)
