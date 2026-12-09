Generate failure predicates from a cube evaluation
==================================================

This workflow starts with **100 completed π0.5 episodes** of a DROID robot
picking up a Rubik's cube and putting it in a bowl. The lead agent reviews the
original camera videos, identifies undesirable behavior, delegates tracked-event
implementation and checks the predicates against recorded actions. Once enabled in a future evaluation,
the event runs at each control step without an agent or video model.

Open the fixed evaluation
-------------------------

Save ``cube_into_bowl_v1.tar`` and ``cube_into_bowl_v1.tar.sha256`` under
``~/datasets/isaaclab_arena/generate_failure_predicates/``. This follows Arena's
default host dataset layout. The extracted ``cube_into_bowl_v1/`` directory is
the input to the skill. It contains ``arena_experiment_result.json`` at its root.
The archive includes the collection config, per-episode outcomes, camera footage,
and HDF5 trajectories. Use an Arena checkout with a working native uv installation
for the commands below. You can analyze the completed evaluation and replay its
actions with the OpenPI server offline.
The fixed run contains 92 successful episodes and eight unsuccessful episodes.
The SHA-256 of the 705,843,200-byte tar is
``be0c69f1c81cf0ae8abc5dfa5f8159c29ca4365babcf497e7541abd20239e475``.

If the evaluation is already extracted, skip to **Run the skill**. For a new
download, verify and extract the archive once.

.. code-block:: bash

   export DATASET_DIR="$HOME/datasets/isaaclab_arena/generate_failure_predicates"
   (cd "$DATASET_DIR" && sha256sum -c cube_into_bowl_v1.tar.sha256 && tar -xf cube_into_bowl_v1.tar)

Run the skill
-------------

Open Codex in the Arena checkout and enter this prompt. If you extracted the
evaluation elsewhere, substitute its directory. In another coding agent that
supports Arena skills, invoke the same skill by name.

.. code-block:: text

   Use $generate-failure-predicates on ~/datasets/isaaclab_arena/generate_failure_predicates/cube_into_bowl_v1

The skill reads the saved experiment definition and checks all 100 episodes for
matching trajectories and original footage from the three cameras. Reviewers
examine all 100 episodes before choosing which failures to turn into predicates,
including mistakes the policy recovers from. A second reviewer checks candidate
failures against the same recordings. Findings from any episode can introduce
or refine a predicate. The skill scores each predicate across all 100 episodes,
identifying any episode that lacks a signal it needs. The skill writes
the inventory and results to a fresh directory under ``outputs/`` and reports
the path. A lightweight session hands the whole workflow to the strongest
available visual reasoning model at extra-high effort. The lead delegates only
code changes and their unit tests to a coding worker at standard effort.
The lead scores the returned predicates, checks detections and missed attempts
in the original footage, and requests any necessary fixes. It rescores the
revised predicates before reporting its findings. The Step 1 reply lists each
failure and how many episodes it was detected in. Multiple detections of the
same failure in one episode count once. The full report includes individual
occurrences and validation details.

See what the predicates found across all 100 episodes
----------------------------------------------------

Once the agent returns its findings and predicate code, enter this follow-up
in the same session.

.. code-block:: text

   Create the interactive HTML report for this run and print its file path.

Open the printed ``index.html`` path when you want to view the report.
The overview shows how many episodes each predicate flagged, split by task
outcome. The validation note beside each predicate
summarizes how its detections compared with the reviewed footage.
Choose a predicate to browse its flagged
episodes. The episode timeline places each predicate on its own row along a
shared control-step ruler. Click a diamond to move the playhead and all camera
views to that detection. Drag along the ruler or a row to scrub, use the arrows
to jump between detections, or press play to watch what happened next.
An event on the terminal step has no original frame.

You can also build the same report directly. Set ``ANALYSIS`` to the folder
printed by Step 1, which contains ``inventory.json`` and ``predicate_scores.json``.

.. code-block:: bash

   uv run --no-sync python -m isaaclab_arena.visualization.predicate_report \
     --evaluation "$HOME/datasets/isaaclab_arena/generate_failure_predicates/cube_into_bowl_v1" \
     --analysis "$ANALYSIS"

Each build prints the path to a fresh ``predicate_report-*/index.html`` under
the analysis folder. Keep the original evaluation MP4s available for playback
through the report's relative media links.

Inspect a reference event
-------------------------

After reviewing the original footage, open the companion report
``cube_into_bowl_worked_result_v1.html`` or extract
``cube_into_bowl_worked_result_v1.tar``. The worked archive includes the
reviewed frames, source-state detections, replay reports and reusable Python
factories. Its ``artifact_manifest.json`` pins the source archive and gives
the SHA-256 of every included file.

The separate ``reference_predicates.py`` shows an example deliverable. Its
``cube_settled_outside_bowl_after_lift`` event records a cube that clears the
table by 5 cm and subsequently rests back at tabletop height outside the bowl,
with the gripper more than 10 cm from the cube origin. It requires three
consecutive slow steps and complete separation of the cube and bowl bounds
along a horizontal axis. A later successful placement can share the same
episode. Brief bounces, misses before lift, and ambiguous positions at the rim
fall outside this event's scope.

``reference_evidence.json`` identifies original episodes in the fixed archive,
including successful recoveries, a normal placement and a cube falling off the
table. The cube event's initial thresholds came from an earlier ETL pilot.
On the original HDF5 states it fired 26 times in 21 episodes, including
17 episodes that ultimately succeeded. That earlier reference study held out
eight visually labelled windows. Its predicate fired in all four landing
windows and stayed quiet in all four comparison windows. The worked report
gives the sampling details.

A second factory, ``bowl_tip_predicate:bowl_tip_events``, tracks the bowl itself.
Its ``bowl_tipped`` event fires when a previously upright bowl tips more than 45
degrees from the tabletop normal for two consecutive control steps. The bowl
can rock upright again before the episode succeeds. To check both events in
one replay, add
``--event_factory isaaclab_arena_examples.generate_failure_predicates.bowl_tip_predicate:bowl_tip_events``
to the command below.

On the original states this event fired three times, once in a held-out
episode. In rebuild 1, ``demo_31``, compare the original two external views
and wrist camera around step 188 to see the bowl tip and right itself.

To inspect a particular trajectory, choose its HDF5 demo name and rebuild from
the inventory. This command checks ``demo_9`` in rebuild 0, the original
successful episode in slot 2 that includes a drop and a recovery.

.. code-block:: bash

   export EVAL="$HOME/datasets/isaaclab_arena/generate_failure_predicates/cube_into_bowl_v1"
   export ANALYSIS="$PWD/outputs/cube_into_bowl_reference"
   mkdir -p "$ANALYSIS"
   uv run --no-sync python -m isaaclab_arena.evaluation.replay_episode \
     --experiment_config "$EVAL/cube_into_bowl.yaml" --evaluation "$EVAL" \
     --run droid_cube_into_bowl --rebuild 0 --demo demo_9 \
     --event_factory isaaclab_arena_examples.generate_failure_predicates.reference_predicates:cube_events \
     --output "$ANALYSIS/replay_rebuild0_demo9.json"

Compare the replay report with that episode's original footage. Replaying
actions can produce different contacts, especially around a release. Report
source annotations and replay detections separately when their trajectories diverge.

Continue a policy from a detected mistake
-----------------------------------------

In the worked example, replaying rebuild 0 ``demo_19`` produced a nonterminal
cube event at control 142. To capture occurrences in a new replay, select
that demo and request the event by name.

.. code-block:: bash

   uv run --no-sync python -m isaaclab_arena.evaluation.replay_episode \
     --experiment_config "$EVAL/cube_into_bowl.yaml" --evaluation "$EVAL" \
     --run droid_cube_into_bowl --rebuild 0 --demo demo_19 \
     --event_factory isaaclab_arena_examples.generate_failure_predicates.reference_predicates:cube_events \
     --checkpoint_event cube_settled_outside_bowl_after_lift \
     --output "$ANALYSIS/replay_rebuild0_demo19.json"

Under ``replay.event_checkpoints`` in that report, choose an occurrence with
``terminal: false``. Its ``path`` is relative to the report directory. Set
``CHECKPOINT`` to the full path. You can also use the captured checkpoint
from the worked archive. From the directory containing the extracted
``cube_into_bowl_worked_result_v1/`` folder, run

.. code-block:: bash

   export WORKED="$PWD/cube_into_bowl_worked_result_v1"
   export CHECKPOINT="$WORKED/replays/event_checkpoints/r0-env0-ep0-step142-ff0748945aed4cda93225aebf96a5daa.pt"

Start the π0.5 OpenPI server, then run this command from the checkout to see
whether a fresh policy can recover from the detected state.

.. code-block:: bash

   uv run --no-sync python isaaclab_arena/evaluation/experiment_runner.py \
     --experiment_config "$EVAL/cube_into_bowl.yaml" --record_camera_video \
     'runs.droid_cube_into_bowl.environment_builder.tracked_event_factories=[isaaclab_arena_examples.generate_failure_predicates.reference_predicates:cube_events]' \
     runs.droid_cube_into_bowl.environment_builder.num_envs=1 \
     runs.droid_cube_into_bowl.environment_builder.record_trajectories=false \
     runs.droid_cube_into_bowl.num_rebuilds=1 \
     runs.droid_cube_into_bowl.rollout_limit.num_episodes_per_rebuild=null \
     runs.droid_cube_into_bowl.rollout_limit.num_episodes=1 \
     runs.droid_cube_into_bowl.fresh_policy=true \
     "runs.droid_cube_into_bowl.resume_checkpoint=$CHECKPOINT"

For the packaged checkpoint the first fresh policy action was step 143.
The branch ran 908 more actions and timed out at episode step 1050.
Its result, resume origin and three camera videos are in ``policy_branch/``
inside the worked archive. A branch from replayed actions inherits the
replayed scene, including any differences from the original rollout.

Collect another evaluation
--------------------------

To monitor future π0.5 evaluations, append this override to the collection
command below. The event then appears in the episode's progress record when it fires.

.. code-block:: bash

   'runs.droid_cube_into_bowl.environment_builder.tracked_event_factories=[isaaclab_arena_examples.generate_failure_predicates.reference_predicates:cube_events]'

To start a local π0.5 server for collection or a policy branch, run this in a
separate terminal and wait for the server to listen on port 8000. Batch sizes 1
and 4 cover the single-slot branch and the four-slot producer.

.. code-block:: bash

   ./isaaclab_arena_policies/isaaclab_arena_openpi/docker/run_openpi_server.sh -v pi05 -p 8000 -b 1,4

With the server ready, run the example's producer configuration.

.. code-block:: bash

   uv run --no-sync python isaaclab_arena/evaluation/experiment_runner.py \
     --experiment_config isaaclab_arena_examples/generate_failure_predicates/cube_into_bowl.yaml \
     --record_camera_video

The configuration uses four parallel environments and a total of 100 episodes.
Rebuild 0 uses seed 42 and records 67 episodes. Rebuild 1 uses seed 43 and
records 33 episodes. This matches the fixed collection, whose first process
stopped after 67 completed episodes. The remaining episodes were collected
in a fresh process and retained with their own rebuild identity.
Both task outcomes are eligible for recording. Retain the original YAML and
checkout revision with the data so reviewers can reconstruct the run.
