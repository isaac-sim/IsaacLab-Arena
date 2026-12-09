Record and Replay Experiments
=============================

Recording
---------

Variation recording is automatic during a normal live Experiment Runner
evaluation. Each rebuild writes ``episode_results_rebuild<N>.jsonl`` in the
Run's output directory. Every completed-episode row can contain:

* ``variations`` for enabled build-time and run-time samples;
* ``placement`` when relation placement is active.

Build-time samples are constant within a rebuild. Run-time and placement
samples belong to individual episodes. Rows are written as parallel episodes
finish, so their order need not match environment IDs.

See :doc:`Run an Evaluation with Recorded Variations
<../example_workflows/analysis/recorded_variations>` for a complete workflow.
For independent placement recording and replay, see
:ref:`placement-recording-replay`.

.. _event-checkpoint-continuation:

Continue a policy from a tracked event
--------------------------------------

An event checkpoint lets you branch a closed-loop evaluation from a specific
occurrence. For example, if a cube settles outside the bowl on control step 84,
the first action in the branch is step 85. Enable the tracked event on the
source Run and add its name to the Run's ``checkpoint_events`` list. This
recording is opt-in and works independently of trajectory and camera recording.
For example, if a task defines a tracked event named ``cube_dropped`` in its
``get_tracked_events()`` method, enable capture on a Run named ``pickup`` with
this Experiment Runner override:

.. code-block:: bash

   'runs.pickup.checkpoint_events=[cube_dropped]'

You can also supply events without editing the task. Set
``runs.pickup.environment_builder.tracked_event_factories`` to a list of
trusted ``module:function`` names. Each function takes the Arena environment
definition and returns a list of ``TrackedEventCfg`` objects.

Look in the Run's ``event_checkpoints/index-0.jsonl`` for rebuild zero, or in
the completed episode's ``event_checkpoints`` field. Each entry gives the
source Run, rebuild, parallel slot, episode, one-based post-action step, event
names, terminal status, and checkpoint path relative to the Run directory.
Simultaneous selected events share one file. The index is written at capture
time, so a user can inspect a checkpoint even after interrupting an episode.
Each occurrence stores the selected slot's tensors on disk. Camera observations
can dominate file size. Capture reads the batched scene once per event-bearing
phase of a step, so high-frequency events also add simulation overhead.

To continue from an entry with ``terminal: false``, use the same environment
and event definitions. For the same Run, append these overrides:

.. code-block:: bash

   runs.pickup.environment_builder.num_envs=1 \
   runs.pickup.num_rebuilds=1 \
   runs.pickup.rollout_limit.num_episodes_per_rebuild=null \
   runs.pickup.rollout_limit.num_episodes=1 \
   "runs.pickup.resume_checkpoint=$CHECKPOINT"

Set ``CHECKPOINT`` to the full path from the source Run. The branch creates its
own output directory, writes ``resume_origin_rebuild0.json`` at startup and
records ``resumed_from`` when the episode finishes.
Its step counter and timeout include the original prefix. A step budget limits
the additional actions and also stops at the source episode's end. Policy Runner
exposes the same controls through repeatable ``--checkpoint_event NAME``,
``--resume_checkpoint PATH`` and ``--fresh_policy``.

If trajectory recording is enabled, the branch's HDF5 demo starts in the restored
scene and contains only the new actions. Its first action has source step
``resumed_from.step + 1``. Camera video also covers the branch suffix. Keep the
source evaluation for full-episode analysis.

The file contains the Isaac Lab scene state relative to the slot origin, joint
targets, last actions, episode clock, Arena progress and episode metrics,
placement and variation samples, local random-number generator states and,
for a nonterminal occurrence, the next policy observation. The zero-action and remote chunk policies have adapters.
A π0.5 branch reuses its remaining action chunk, then requests a new one from
the inference server. To try another policy from this point, explicitly set
``fresh_policy=true``. Its first decision uses the saved observation.

Use compatible environment definitions and assets. This version supports
joint-action controllers, one destination slot and native Arena progress.
Physics solver contact caches, sensor internals and remote server randomness can
cause subsequent trajectories to differ. Tasks that randomize physical properties
should record those settings with Arena variations so the branch can reconstruct them.
A terminal occurrence can be inspected
as a saved tensor dictionary with ``torch.load(path, map_location="cpu",
weights_only=True)``. Choose an earlier occurrence to run a continuation.

When the original ran in several slots, the branch places its relative scene
in slot zero. The first policy input is the saved observation. Later observations
that use absolute world positions use the destination origin.


Complete and Partial Replay
---------------------------

Recorded keys are replayed; enabled variations absent from the JSONL are
sampled live. A **complete replay** records every enabled variation. A
**partial replay** records only the subset that must be reproduced.

Replay follows these rules:

* The Experiment Definition must enable every recorded variation. Unknown keys
  and build-time/run-time lifecycle mismatches are rejected.
* Recorded values must satisfy the configured sampler: categorical values must
  belong to its choices, uniform samples must fall within the inclusive
  ``low``/``high`` bounds in every dimension, and Bernoulli samples must be
  booleans. Continuous samples must also fit the configured per-sample shape.
* A run-time variation must appear in every row or no rows.
* A recorded build-time variation must appear in every row with one constant
  value.
* Placement must appear in every row or no rows. When absent, the environment
  uses its configured live or fixed placement behavior.
* When rows have ``placement`` samples, they must also record every enabled
  :ref:`asset selection <asset-selection-variation>`, because the recorded
  poses were solved for the recorded assets.

These rules prevent a component from switching between recorded and live values
within one rebuild.


One Replay File and One Rebuild
-------------------------------

For one rebuild, set
``environment_builder.recorded_variation_samples_path``:

.. code-block:: yaml

   runs:
     replay:
       environment:
         type: my_environment
       environment_builder:
         num_envs: 4
         recorded_variation_samples_path: outputs/record/episode_results_rebuild0.jsonl
       policy:
         type: zero_action
       rollout_limit:
         num_episodes: 7

The replay scheduler assigns source rows globally in episode-start order, not
separately for each environment ID. The first started episode receives source
row 0, then row 1, and wraps after the final row. The
``replay_source_record_index`` output field identifies the assigned source row.

``environment_builder.num_envs`` only controls concurrency. If fewer episodes
are requested than there are environment slots, only the needed slots start.

.. list-table::
   :header-rows: 1
   :widths: 25 30 45

   * - JSONL rows
     - ``rollout_limit.num_episodes``
     - Source indices assigned
   * - 10
     - omitted
     - ``0, 1, ..., 9``
   * - 10
     - 6
     - ``0, 1, ..., 5``
   * - 2
     - 7
     - ``0, 1, 0, 1, 0, 1, 0``

With no episode limit, the rebuild runs one episode per JSONL row. An explicit
limit can consume a prefix or wrap the recording.


Multiple Rebuilds
-----------------

Use ``recorded_variation_samples_paths`` on the Run to supply one ordered
JSONL per rebuild:

.. code-block:: yaml

   runs:
     replay:
       environment:
         type: my_environment
       environment_builder:
         num_envs: 3
       recorded_variation_samples_paths:
         - outputs/record/episode_results_rebuild0.jsonl
         - outputs/record/episode_results_rebuild1.jsonl
       policy:
         type: zero_action
       rollout_limit:
         num_episodes: 8

The list length determines ``num_rebuilds``. Rebuild ``i`` receives path
``i`` and starts its own scheduler at source row 0.
Variation values in all replay files are validated before the first rebuild starts.

Without ``rollout_limit.num_episodes``, each rebuild consumes every row in its
file. An explicit limit is one total budget, split evenly across rebuilds with
the remainder assigned to earlier rebuilds. File lengths and
``environment_builder.num_envs`` do not affect this split.

.. list-table::
   :header-rows: 1
   :widths: 24 20 24 32

   * - JSONL row counts
     - Total episode limit
     - Rebuild budgets
     - Result
   * - ``[4, 6]``
     - omitted
     - ``[4, 6]``
     - Every row in each file is replayed once.
   * - ``[2, 3]``
     - 7
     - ``[4, 3]``
     - The first rebuild wraps its two-row file once.
   * - ``[5, 5, 5]``
     - 10
     - ``[4, 3, 3]``
     - The first rebuild receives the remainder.

The total episode limit must be at least the number of rebuilds, so every
rebuild runs at least one episode. The Run-level
``recorded_variation_samples_paths`` parameter cannot be combined with
``environment_builder.recorded_variation_samples_path``.

.. note::

   To reuse one JSONL across rebuilds, set
   ``environment_builder.recorded_variation_samples_path`` and the Run-level
   ``num_rebuilds``; leave ``recorded_variation_samples_paths`` unset. The
   default is one complete pass over the JSONL in every rebuild. An explicit
   total episode limit is instead split across rebuilds.

All recorded replay requires ``rollout_limit.num_steps`` and
``rollout_limit.num_episodes_per_rebuild`` to be unset and a policy without a
fixed action-sequence length. When set, ``rollout_limit.num_episodes`` must be
at least ``num_rebuilds``.
