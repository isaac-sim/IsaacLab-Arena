---
orphan: true
---

# Arena task discovery for Isaac Lab workflows

This implementation uses Isaac Lab's task-owned registration callbacks in Gym metadata.

## Motivation

Training and demonstration workflows currently require an explicit `--external_callback` to
construct Arena environments. Installed external environments also need manual import paths.
Use Lab's existing task discovery to select Arena environments by name.

## Goals

- Run Arena environments through RSL-RL train/play and teleop run/record/replay without specifying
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
uv run isaaclab teleop run --task <environment>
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

External packages use Arena's shared plugin registration:

```toml
[project.entry-points."isaaclab_arena.plugins"]
my_package_environments = "my_package.environments"
```

The plugin module registers its factories with `@register_environment`. Entry points must name
modules, not functions or other module attributes. One plugin can register
multiple environments, assets, and tasks; its entry-point name need not match an environment's
`name`. Install the package in the same Python environment as Arena.

Lab loads Arena's `isaaclab.tasks` entry point, which loads the installed Arena plugins and
registers Gym placeholders containing `task_registration_callback` for their environments.
When plugins are installed, discovery runs in a short-lived subprocess and returns only
environment names. This keeps standalone USD imports from the shared asset catalog out of
the process that will launch Kit. The selected callback loads the plugins in that process
after simulation startup. Plugin registration must therefore be repeatable across processes;
it should declare components, not download assets or start simulation.
This adds one catalog-import process per Lab CLI invocation with installed plugins. Built-in
tasks take the in-process path when no plugins are installed.
Lab invokes the selected callback before preset parsing and task configuration lookup. Arena
constructs the environment and returns arguments remaining for Lab/Hydra. An explicit
`--external_callback` takes precedence.

## What are missing

- A released Lab dependency contract for task-owned registration callbacks.
- Automatic registration in other RL backends, zero/random agents, and export paths.
- Complete forwarding of builder overrides and recorded-variation replay through the legacy
  argparse adapter.
- Fresh-install, outside-repository validation of recording/replay workflows. The regression
  test covers plugin discovery through one short RSL-RL training iteration and checkpoint creation.
- An explicit `callback(argv)` contract to replace temporary `sys.argv` changes in a follow-up.
