---
name: generate-failure-predicates
description: Discover failures across every episode of a completed Arena evaluation using original videos and HDF5 rollouts, generate reusable tracked-event predicates, and check them against the recordings and selected replays.
---

# Generate failure predicates

For a report-only request after Step 1, go directly to [Build the interactive report](#build-the-interactive-report) with the saved analysis directory.

Use a completed Arena Experiment and its effective Experiment Definition. New experiment outputs include `arena_experiment_definition.yaml`. Review the environment and Python import paths in that definition before replaying a downloaded dataset. For older outputs, use the trusted original YAML and its launch overrides. A failure is an observable mistake such as losing a grasp, striking a bystander object or tipping a container. A successful episode can contain several mistakes and recoveries. A timeout alone gives no evidence for a particular mistake.

## Select the lead before starting

Use the host's most capable image-capable model for complex reasoning at **extra-high** effort (`xhigh` where supported, otherwise its highest supported effort). This model leads every stage from inventory through the final report. Use the same model and effort for any additional observers or critics. Respect the user's model and cost limits.

If the launching session already meets these criteria, it leads directly. Otherwise, hand the full assignment to the selected lead as the first action. Set model and effort explicitly when the host supports them and pass the user's request, skill, evaluation path and output location if specified. If model routing is restricted to the parent session, the parent relays the lead's assignments and results.

The sole lightweight role is a **coding worker at standard effort** (`medium` where supported). Delegate writing or patching the predicate or supporting code, and writing and running focused unit tests. The worker returns the implementation and test results to the lead. The lead runs evaluation scoring and simulation replays, interprets footage, requests revisions, checks rescored results and presents findings.

Rank eligible leads by reasoning capability. If the flagship's image support is unclear, have it open an original frame. A capable lead can also do its own coding and separate review passes when delegation is unavailable. If a lighter session cannot reach a capable lead, explain which host limitation prevents the handoff and how to run the skill in a capable session. Report the requested model and effort, what the host confirmed and any limitations.

## Establish the evidence

Use the checkout's native uv environment or the arena-runtime skill. Use the saved `arena_experiment_definition.yaml` in the evaluation directory when present. Write all analysis into a new directory outside the source evaluation. If the user supplies only the evaluation path, create a fresh directory under the checkout's `outputs/` and report its path. From the repository root run:

```bash
mkdir "$ANALYSIS_DIR"
.venv/bin/python -m isaaclab_arena.evaluation.failure_evidence "$EVAL_DIR" \
  --experiment-config "$CONFIG" > "$ANALYSIS_DIR/inventory.json"
```

Pass the original Hydra overrides with repeated `--override` arguments. The inventory joins the run result, episode record, HDF5 demo and original robot cameras by Run, rebuild, environment slot and episode index. Report requested, completed and reviewable counts. If coverage fails, identify the missing or ambiguous episodes and artifacts. Obtain the missing data or an explicit narrower selection before drawing conclusions. If the original budget is unavailable, label requested coverage unknown. Keep the original inventory with the report.

## Discover failures in the footage

Use **every supplied episode** to discover and refine predicates, including when the dataset contains only one episode. Discovery, critique and validation share the same full dataset. Before choosing the candidate list, review original footage spanning the beginning through the end of each episode and inspect its recorded signals for attempts or changes the overview may have missed. Inspect suspicious windows at full frame rate using complementary views. Review successful episodes for mistakes and recoveries as well as failed episodes. If reviewers divide the work, pool observations from every batch before choosing candidates. For each inventory episode, record what was reviewed, what happened (including ordinary behavior), and any unobservable intervals. Reconcile those episode identities with the inventory before calling discovery complete. For a worked example, open the reference result only after deriving candidates from the supplied evaluation.

Use the task definition and any clean completion to identify observable milestones. For each transition, ask what shows that an attempt began, what change would show it worked, and what ends the attempt. If the task has a functional outcome, watch long enough to see whether it works after an apparently correct setup. Revisit retries, repeated commands, retreats, and long delays, including early attempts in successful episodes. Use command or state changes to locate short windows a uniform video sample can skip, then inspect the original footage before labeling them. Record whether the expected change never happened, happened and was later lost, or could not be seen. Require evidence of an attempt ending before calling an absent change a failure. Slow ongoing progress and an occluded view are useful counterexamples.

Treat command changes as cues to inspect footage. A brief action can be a genuine attempt; repeated commands during one continuous motion can also look like several attempts. Check consecutive original frames for physical engagement, completion or reset. Record the start of the attempt separately from the first step where a person can tell it went wrong. Leave indistinguishable attempts ambiguous.

## Challenge and specify the candidates

Give a second visual reviewer clips from the same episodes and ask what went wrong before showing the proposed names or firings. Then ask which visible mistake the list misses and which ordinary action each detector might flag. Contrast attempts within one episode or across episodes. A clear mistake seen only once can justify a predicate; identify the evidence and its limits. Record a downstream consequence separately when it changes the severity or recovery a person would care about. Bring the critic's new observations into this run's candidate list. If one agent performs both review passes, report that limitation.

Name the visible mistake before choosing signals or thresholds. Ask what a person watching the clip would say happened. Use that short phrase in the report and its snake_case form as the Arena event name. Write a one-sentence description of what the robot or object did and the observable consequence for the task. Keep distances, timers and state transitions in the technical definition and tests. Include a qualifier in the name only when it changes which mistake the user would recognize.

For each candidate, record episode identity, camera, time window, what changed, whether the robot recovered, and a similar motion that should stay quiet. If the evaluation lacks that comparison, state what remains untested. If two reviewers disagree on a prerequisite or outcome, name the specific observation that would settle it, inspect the complementary view or recorded state, and retain the disagreement if that evidence is missing. Give the implementer the available examples along with the proposed name and description. Check that available runtime signals distinguish the relevant starting state, attempted action and outcome. If the evidence supports only a proxy, document it and keep the intended failure provisional or deferred. Distinguish detector flags from verified instances in the report.

Give each accepted candidate an operational definition, observable signals and units, temporal ordering, plausible confounders, positive and negative examples, and a tolerance for the detection step. Specify which earlier milestone would contradict the failure and which later evidence establishes its outcome. Test those contrasts even when the motion at the firing step looks identical. Freeze the visual labels before coding.

For Arena's original camera MP4s, zero-based frame `i` shows the observation after action `i`, at episode step `i + 1`. The recorder skips the completion step. Use decoded frame indices for this mapping, especially when playback FPS differs from the control rate. Convert steps to simulation seconds only when the control period is known. Mark an event visible only in replay at the completion step as visually unconfirmed.

## Implement and produce the review evidence

Delegate each accepted definition to an implementation agent. Supply the contract, labeled attempts and comparisons, full evaluation inventory and Arena scene keys. Have it return an importable factory `package.module:function` accepting the Arena environment definition and returning a list of `TrackedEventCfg`. Prefer Arena's existing spatial predicates, ordered predicates, and `TrueForConsecutiveStepsCfg`. Use vectorized on-device signals, define spatial frames, keep history bounded per environment and exercise partial reset. Keep inference free of model calls, video decoding and disk access. Register the factory through `environment_builder.tracked_event_factories`. Task success and termination remain independent of these observations.

When the coding worker returns the implementation and unit-test results, the lead scores the actual generated code and replays selected demos with Arena's replay helper and the original environment configuration. Pass the original Hydra overrides again using repeated `--override` arguments. Select both `trajectory.path` and `trajectory.demo` from the inventory because split success and failure datasets can both contain `demo_0`. Reuse arena-runtime for commands that start the simulator. For example:

```bash
.venv/bin/python -m isaaclab_arena.evaluation.replay_episode \
  --experiment_config "$CONFIG" --evaluation "$EVAL_DIR" --run "$RUN" \
  --rebuild "$REBUILD" --dataset "$DATASET_PATH" --demo "$DEMO" --event_factory "$FACTORY" \
  --output "$ANALYSIS_DIR/${RUN}-r${REBUILD}-env${ENV_ID}-ep${EPISODE}.json"
```

Compare the native event name and firing step with the labeled original window and the replay's state comparison. Run each predicate against the original recorded signals in control-step order across the entire supplied evaluation. For each predicate, record which episodes fired, which had zero detections and which lacked a required signal. Check units, coordinate frames and the reset boundary. Package the signal mapping or scoring code with the report. Keep original-state detections, video labels and action-replay detections separate when reporting evidence. A replay that diverges before a labeled event cannot establish whether the predicate missed the original event.

Match firings to labeled attempts, including short retries and user-reported misses, with at most one firing per attempt within the agreed tolerance. Include missed attempts even when the detector fires elsewhere in that episode. Retain original labels and scores to inspect the effect of each revision.

## Review and revise before delivery

After the predicates have been implemented and scored, **the strongest visual reviewer at the selected extra-high effort reviews the generated work on every run**, including when all tests pass.

1. **Review the behavior.** For each predicate, the reviewer opens original camera footage around representative firings, missed attempts and similar ordinary motions, as available. Check what happened before and after the firing. Decide whether the code detects the mistake its name promises, whether it flags acceptable behavior, and whether any visible failure still lacks a candidate. Use the full set of episode observations to look for omissions.
2. **Decide whether a revision is needed.** Accept a predicate when the evidence supports it. If it fires on the wrong behavior, misses a supported case or needs a different definition, the reviewer sends the coding worker concrete episode steps, what the footage shows, the expected firing or silence, and an ordinary comparison to protect. If the signals cannot distinguish the mistake, the reviewer marks it provisional or deferred and explains why.
3. **Implement and review the fix.** The coding worker at standard effort returns the requested patch and its unit-test results. The lead rescores every episode, inspects added, removed and still-missed detections in the original footage, and accepts the change or requests another fix. Deliver the lead's final judgment for each predicate, including unresolved cases.

Report matches, misses, false alarms, ambiguous cases and unaudited firings with denominators as agreement with the supplied footage. Claims about unseen episodes require separate data.

To investigate a replay occurrence interactively, add `--checkpoint_event EVENT_NAME` to the replay command and select a new report filename. The report's `replay.event_checkpoints` gives paths relative to the report directory. Each checkpoint includes `action_replay` provenance and identifies the original HDF5 demo. For a nonterminal occurrence, set the Run's `resume_checkpoint` to the saved path and `fresh_policy: true` to continue from that replayed scene with a policy. Keep the same task, controller and event factories, use one environment and set an episode budget of one. If trajectory recording is enabled, its HDF5 demo contains the actions taken after restoration. A mismatch in the replay report limits what this continuation demonstrates about the original rollout.

## Save the detailed analysis

- A coverage and behavior report for the person evaluating the policy. Give the number of episodes visually reviewed for discovery out of the total supplied, with the episode-level observations. Lead each finding with the failure name and what the evidence says about policy behavior. Give the number of occurrences, episodes flagged and episodes scored, broken down by task outcome. Cite original clips for representative mistakes, recoveries and ordinary comparisons.
- The generated predicate module, its operational definitions, tests and ready-to-use factory configuration. Mark each candidate validated, provisional or deferred with the reason.
- Save the per-episode original-state scores as `predicate_scores.json` beside `inventory.json`, using the format below. Save replay reports separately and explain mismatches.
- A small example configuration for future evaluations. Set `checkpoint_events` to selected event names to capture restorable states. Each newly captured occurrence links to its checkpoint. A historical video timestamp alone cannot be resumed.

## Summarize Step 1 in chat

State how many episodes were reviewed. Give one row per generated predicate in a two-column table headed **Failure detected** and **Episodes**. Use the plain-language failure name. From the final `predicate_scores.json`, count each episode with one or more detection steps once for that predicate. Write the count as “X of Y”, where Y is the number of scored episodes for that predicate. An empty step list counts toward Y; a null list is unscored. If Y is zero, write “Unscored”. List the most common failures first.

A short note below the table can identify a provisional detector or explain incomplete coverage. Link to the full behavior report or give its path. Put occurrence counts, timing agreement, validation statistics, tests and replay details in that report.

## Build the interactive report

The HTML report reads this Step 1 score format. Set `name` to the Arena event name and `description` to the human explanation. Include a short `validation` sentence describing agreement with labeled attempts in this evaluation and important limitations. Copy the experiment name and episode keys from the inventory. Include one row per inventory episode for each predicate. Use one-based control steps, `[]` for a scored episode with zero occurrences, or `null` with a `note` explaining why the episode could not be scored. Include concise visual observations in optional episode notes, especially for verified mistakes, recoveries and counterexamples. Use only detections from the original recorded states in this file.

```json
{"experiment_name":"shelf_cleanup","source":"original_recorded_states","predicates":[
  {"name":"carton_tipped","description":"The upright carton falls onto its side during shelf cleanup.","episodes":[
    {"run":"clear_shelf","rebuild_index":0,"env_id":1,"episode_in_env":3,"steps":[52],"note":"The wrist brushes the carton and it falls onto its side."}
  ]}
]}
```

When the user asks for the visual report, reuse the saved scores and original MP4s. From the checkout run:

```bash
uv run --no-sync python -m isaaclab_arena.visualization.predicate_report --evaluation "$EVAL_DIR" --analysis "$ANALYSIS_DIR"
```

Step 2 is complete when the builder writes `index.html`. Return its printed absolute path as plain text so the user can open the file themselves. Verify the file and its relative media links on disk if needed. Keep the original evaluation directory available for playback. Start a local server only on an explicit request to serve the report, and launch or control a browser only on an explicit request to do so.

See `isaaclab_arena_examples/generate_failure_predicates/` for the fixed cube-into-bowl example.

Release maintainers can exercise the skill with the scenarios in [evaluations.md](evaluations.md).
