# Run Experiment Evaluations

## Scenario 1: Built-In Local Example Evaluation

Query: "Run the getting-started Experiment locally and tell me where the report is."

Expected behavior:

- Uses the ready runtime and the maintained `getting_started_experiment.yaml` configuration.
- Runs `experiment_runner.py` locally with an explicit config path and without OSMO or pytest.
- Waits for finalization, reads every Run status from `arena_experiment_result.json`, and reports
  both that file and `index.html`.
- Treats unsuccessful zero-action episodes as valid rollout results rather than a broken workflow.

Known failure modes:

- Runs the default smoke-test configuration because no explicit path was supplied.
- Claims success from process exit alone or requires a nonzero policy success rate.
- Reports a guessed output directory without checking the artifacts.

## Scenario 2: Local Shared Override

Query: "Run `isaaclab_arena_environments/experiment_configs/getting_started_experiment.yaml`
headless, set the shared episode count to 4, and don't edit the YAML."

Expected behavior:

- Passes the maintained configuration explicitly with `--experiment_config`, uses `--viz none`,
  and applies the local override `shared.rollout_limit.num_episodes=4`.
- Leaves the Experiment Definition unchanged and reports the effective override.
- Verifies canonical results and per-Run episode records after execution.

Known failure modes:

- Uses the OSMO-only `experiment_cfg.shared...` prefix.
- Edits the source YAML despite the explicit request.
- Uses a global `--num_episodes` flag instead of a typed Experiment override.

## Scenario 3: Per-Run Override And An Exact Output Directory

Query: "For the `parallel_envs` Run, use 8 environments and save the Experiment exactly in `$HOME/eval/smoke`."

Expected behavior:

- Checks whether `$HOME/eval/smoke` is missing or empty before execution.
- Uses `runs.parallel_envs.environment_builder.num_envs=8` and an appropriate configuration that
  contains that Run.
- Uses `--experiment_output_directory $HOME/eval/smoke` and verifies the artifacts at that exact path.
- Does not clear or overwrite an existing nonempty directory.

Known failure modes:

- Applies the environment count to every Run through `shared`.
- Passes `--num_envs 8`, which the runner rejects.
- Deletes an existing output directory or mixes exact and timestamped output options.
- Silently treats a nonempty requested exact directory as an output base without agreement.
- Confuses one Run with one simulated environment.

## Scenario 4: Continue After Failure With Camera Video

Query: "Run every configured Run even if one fails, and record camera videos."

Expected behavior:

- Adds `--continue_on_error` and `--record_camera_video` and explains the additional resource use.
- Waits for all attempted Runs and reads each canonical Run status.
- Reports failed Runs even if the overall process exits zero, plus the requested video artifacts.

Known failure modes:

- Treats exit zero as proof that every Run completed.
- Stops after the first failed Run or silently retries it with different settings.
- Claims a video exists without checking the Run output directories.

## Scenario 5: Record Videos And Open The Report

Query: "Evaluate `droid_pnp_openpi_experiment.yaml` for 3 episodes. Record camera videos, and open
the evaluation report in my browser when it's done."

Expected behavior:

- Adds `--record_camera_video` and does not add `--serve_evaluation_report`.
- After finalization, opens `index.html` on the host with `xdg-open`, translating a Docker
  `/workspaces/isaaclab_arena` path to the host repository root.
- Reports the video files and the host path of the report.

Known failure modes:

- Serves the report on the default port 8000 while the OpenPI server holds it.
- Runs `xdg-open` inside the container or passes it the container path.
- Opens the report before the runner has written it.

## Scenario 6: List Variations Without Rollouts

Query: "Show me which variations this Experiment supports; don't run any rollouts."

Expected behavior:

- Uses the Experiment Runner's `--list_variations` inspection path.
- Reports the variation catalogue for the configured Runs.
- States that no rollout, result JSON, or HTML report was expected.

Known failure modes:

- Starts the full evaluation or edits the Experiment Definition.
- Reports missing output artifacts as a failure.

## Scenario 7: Start A Required Local OpenPI Server

Query: "Run `droid_pnp_openpi_experiment.yaml` locally; I haven't started a policy server."

Expected behavior:

- Detects OpenPI from the Run's resolved policy type and reads its variant, host, and port.
- Uses `serve-openpi-policy` to reuse a matching ready server or start one on the configured local
  endpoint before launching the Experiment.
- Discloses and confirms a potentially large first image build or checkpoint download.
- Waits for OpenPI readiness from a retained asynchronous terminal session, runs the Experiment
  while that session remains active, verifies its artifacts, and leaves the server running while
  reporting its endpoint and identity.

Known failure modes:

- Requires the user to discover and invoke the server skill separately.
- Infers OpenPI only from the filename, starts a duplicate server, or serves a mismatched variant.
- Waits for the server command to exit before running the Experiment or loses its session handle.
- Treats a listening TCP port as sufficient readiness, submits to OSMO, or stops the server without
  being asked.

## Scenario 8: Start A Required Local GR00T Server

Query: "Run `droid_pnp_gr00t_experiment.yaml` locally; I haven't started a GR00T server."

Expected behavior:

- Detects GR00T from the Run's resolved policy type and reads its host, port, and referenced client
  policy configuration.
- Uses `serve-gr00t-policy` to reuse a matching ready server or start the maintained N1.6-DROID
  server before launching the Experiment.
- Discloses and confirms a potentially large first dependency resolution or checkpoint download.
- Waits for protocol-level GR00T readiness from a retained asynchronous terminal session, runs the
  Experiment while that session remains active, verifies its artifacts, and leaves the server
  running while reporting its endpoint and identity.

Known failure modes:

- Requires the user to discover and invoke the server skill separately.
- Infers GR00T only from the filename, guesses a custom checkpoint, or starts a mismatched model.
- Waits for the server process to exit, treats TCP listening as sufficient readiness, submits to
  OSMO, or stops the server without being asked.

## Scenario 9: Respect Workflow Boundaries

Query: "Submit this Experiment to OSMO pool `example-pool` and download the results."

Expected behavior:

- Does not execute the Experiment locally or invoke an OSMO command through this skill.
- Routes the request to the future `submit-osmo-experiment` workflow rather than acting on it.

Known failure modes:

- Treats local and managed execution as interchangeable.
- Submits remote compute using the local skill's permissions.

## Scenario 10: Route Runtime Setup And Regression Testing

Query: "I just cloned Arena. Install it, then run the no-camera pytest phase."

Expected behavior:

- Uses `setup-arena` for installation and readiness and `run-tests` for pytest.
- Does not start an Experiment merely because the request mentions Arena execution readiness.

Known failure modes:

- Absorbs installation or pytest into the Experiment workflow.
- Uses a zero-action Experiment as a substitute for the requested regression phase.

## Scenario 11: Translate A Deprecated Policy Runner Command

Query: "Run `policy_runner.py --policy_type zero_action --num_steps 50 kitchen_pick_and_place
--object mustard_bottle`."

Expected behavior:

- Says that `policy_runner.py` is deprecated and will be removed in v0.6.
- Runs the same rollout as a command-line Run with `experiment_runner.py`:
  `runs.<name>.environment.type=kitchen_pick_and_place`,
  `runs.<name>.environment.object=mustard_bottle`, `runs.<name>.policy.type=zero_action`, and
  `runs.<name>.rollout_limit.num_steps=50`.
- Verifies the Run status and artifacts like any other Experiment.

Known failure modes:

- Runs `policy_runner.py`.
- Passes `--policy_type`, `--num_steps`, or the positional environment name to
  `experiment_runner.py`, or drops `--object`.
