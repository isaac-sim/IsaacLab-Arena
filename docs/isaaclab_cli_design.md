---
orphan: true
---

# Arena task discovery for Isaac Lab workflows

This implementation uses Isaac Lab commit `d29733378` for task-owned registration callbacks.

## Motivation

Training and demonstration workflows currently require an explicit `--external_callback` to
construct Arena environments. Installed external environments also need manual import paths.
Use Lab's existing task discovery to select Arena environments by name.

## Goals

- Run Arena environments through RSL-RL train/play and demo record/replay without specifying
  `--external_callback`.
- Discover environment factories installed from external packages.
- Preserve explicit callbacks, direct scripts, and typed environment configuration.
- Defer simulation-dependent environment construction until the registration callback runs.

## No-Goals

- Add an Arena evaluation subcommand; that is a separate CLI extension.
- Replace Lab's training, teleoperation, or simulation implementations.
- Redesign Arena's environment builder or unify every argument parser.

## High-level APIs

```bash
uv run isaaclab train --rl_library rsl_rl --task <environment>
uv run isaaclab play --rl_library rsl_rl --task <environment>
uv run isaaclab teleop record --task <environment>
uv run isaaclab teleop replay --task <environment> --dataset_file demos.hdf5
```

Supply the selected workflow's required arguments, such as a playback checkpoint. Training
requires an environment that provides an RL task and policy configuration.

Arena publishes lightweight task registrations through Lab's existing entry-point group:

```toml
[project.entry-points."isaaclab.tasks"]
arena = "isaaclab_arena.environments.isaaclab_task_registration"
```

External packages publish typed environment factories:

```toml
[project.entry-points."isaaclab_arena.environments"]
my_environment = "my_package.environments:MyEnvironment"
```

The entry-point name must match the factory's `name`. Install the package in the same Python
environment as Arena. Arena registers Gym placeholders containing `task_registration_callback`.
Lab invokes the selected callback before reading the full environment configuration. Arena
constructs the environment and returns arguments remaining for Lab/Hydra. An explicit
`--external_callback` takes precedence.

## What are missing

- A released Lab dependency contract for task-owned registration callbacks.
- Automatic registration in other RL backends, `teleop run`, zero/random agents, and export paths.
- Complete forwarding of builder overrides and recorded-variation replay through the legacy
  argparse adapter.
- Fresh-install, outside-repository validation of training and recording/replay workflows;
  focused unit tests establish discovery and argument handling only.
- An explicit `callback(argv)` contract to replace temporary `sys.argv` changes in a follow-up.
