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


Compare Runs on the Same Starts
-------------------------------

Runs that replay the same JSONL start each episode from the same recorded row,
so their episodes pair up on ``replay_source_record_index``. Comparing two
runs, such as two policies or two checkpoints, start by start counts only the
starts where one run succeeds and the other fails. This is more sensitive than
comparing overall success rates when the starts that are hard for one run are
also hard for the other.

To compare runs:

#. Record the starts once, in a live run or with
   :ref:`placement recording <placement-recording-replay>`. If the environment
   uses relation placement, keep the placement in the file; otherwise each run
   solves its own layouts and paired episodes do not share them.
#. Replay the file in every run you compare, with the same
   ``environment_builder.seed``, so that build-time variations not in the file
   take the same values, and at most one episode per row, which is the
   default. The run that recorded the file cannot be the baseline: its rows
   have no ``replay_source_record_index`` or, if it replayed a placement
   recording, indices into that other file.
#. Compare the same rebuild of each run:

   .. code-block:: bash

      python -m isaaclab_arena.analysis.paired_comparison \
          --baseline pi05=outputs/<timestamp>/pi05/episode_results_rebuild0.jsonl \
          --treatment gr00t=outputs/<timestamp>/gr00t/episode_results_rebuild0.jsonl

The command stops with an error if:

* the runs cover different rows;
* a run has more than one episode for a row;
* paired episodes used different seeds, from different
  ``environment_builder.seed`` values or different rebuilds;
* paired episodes started from different placements, as they do when the runs
  replayed different files or a file without placement.

When the runs recorded no placement, the command cannot check the layouts and
prints a note below the table.

Repeat ``--treatment`` to compare several runs with the same baseline. Each
row of the printed table gives the number of starts, both success rates, their
difference with a 95% confidence interval, the starts where only one run
succeeded, and an exact McNemar p-value: the chance that those starts split at
least this unevenly if both runs succeed equally often. With five or fewer such
starts, the p-value cannot fall below 0.05. Each p-value covers one
comparison: the more treatments you compare, the more likely one of them falls
below 0.05 by chance.

A large p-value does not show that the runs succeed equally often. Read the
interval for how large a difference the comparison leaves possible. For
example, 32 starts where both runs succeed on 20, only the baseline on 2, only
the treatment on 7 and neither on 3 give a difference of +0.156 with p = 0.18,
and an interval from -0.034 to +0.336.

The test counts every row as a separate start. A file that repeats starts, such
as one recorded with ``resolve_on_reset`` off and few environments, where each
environment keeps one layout, makes the p-value too small.

A replay repeats only what the file records. Every run draws these again:

* enabled variations that are not in the file;
* object poses drawn from a pose range at reset (``PoseRange``);
* robot joints: DROID and Franka add random noise to the arm joints at every
  reset, so paired episodes can start from slightly different arm
  configurations;
* randomness inside the policy.

These make paired episodes less alike, so the comparison detects small
differences less often.

Some start state belongs to the environment, not the row: the member of a
:doc:`RigidObjectSet <scene/concept_rigid_object_set>` and a start pose given
per environment. Rows go to whichever environment is free next, so paired
episodes can run in different environments and start with different objects.
Arena records no placement for scenes with a ``RigidObjectSet``, so the command
cannot catch this. Pair such environments only with
``environment_builder.num_envs`` set to 1.
