.. _first-arena-experiment:

First Arena Experiment
======================

The previous page launched three versions of the Maple-table scene and previewed 64 parallel
copies. Here, those four setups become four named Runs in one YAML file. The zero-action policy
keeps the example quick and needs no model weights.

Together, those Runs form an Arena Experiment. The YAML file is its **Experiment Definition**.


Define the Experiment
---------------------

The four Runs collect the three setups you launched and the parallel setup you previewed:

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: ``baseline``
      :class-card: sd-shadow-sm

      .. image:: ../../images/default_srl_pnp.png
         :alt: Baseline DROID pick-and-place environment with a Rubik's cube and bowl

      Uses the shared environment settings without changes.

   .. grid-item-card:: ``swap_objects``
      :class-card: sd-shadow-sm

      .. image:: ../../images/swap_objects.gif
         :alt: DROID pick-and-place environment with a mustard bottle and wooden bowl

      Replaces the bowl with a wooden bowl and builds the scene once for each pick-up object in its
      list: a mustard bottle, an orange and a Rubik's cube.

   .. grid-item-card:: ``change_background_hdr``
      :class-card: sd-shadow-sm

      .. image:: ../../images/swap_hdr.gif
         :alt: DROID pick-and-place environment with a billiard-hall background

      Replaces the home-office background with a billiard hall.

   .. grid-item-card:: ``parallel_envs``
      :class-card: sd-shadow-sm

      .. image:: ../../images/scale_up.gif
         :alt: Many copies of the DROID pick-and-place environment running in parallel

      Runs 64 copies of the baseline environment in parallel.

The four setups above are defined together in one YAML file:

.. literalinclude:: ../../../isaaclab_arena_environments/experiment_configs/getting_started_experiment.yaml
   :language: yaml
   :start-at: shared:

There are three ideas to notice:

* Values below ``shared`` are used by every Run.
* The keys below ``runs`` are the Run names.
* ``baseline: {}`` uses the shared values as written. The other Runs list only what they change.

The shared ``episode_length_s: 1.5`` value is a short timeout in simulated time. Together with
the one-episode rollout limit, it lets this zero-action example finish quickly and produce episode
results.


Run the Experiment locally
--------------------------

:runtime_setup_tabs:

Then run the Experiment:

.. code-block:: bash

   python isaaclab_arena/evaluation/experiment_runner.py \
     --viz kit \
     --experiment_config isaaclab_arena_environments/experiment_configs/getting_started_experiment.yaml

The Experiment Runner loads the Runs in YAML order and reuses one SimulationApp. It builds a fresh
environment for every Run, then closes that environment before starting the next one.

.. note::

   The four Runs execute one after another on your machine. The 64 environments in
   ``parallel_envs`` are different: they are copies inside that one Run, and they step in parallel.

By default, Arena saves the result as
``outputs/YYYY-MM-DD_HH-MM-SS/arena_experiment_result.json`` and prints the exact path. The file
records the Experiment name, every Run, its status, and its episode results. Each Run also records
``requested_episodes_per_rebuild``. A null entry means the Run used a step limit or an implicit
episode budget. The sibling ``arena_experiment_definition.yaml`` preserves the Run definitions
with shared values, command-line overrides and camera selection applied.

When episodes record string or boolean variation values, such as a selected asset, Arena also
prints a table with one row for each completed Run, variation, and value. Each row shows the
episode count and success rate across all rebuilds of the Run. Only values that episodes drew get a
row; a value that no episode drew is not listed. In this Experiment, only ``swap_objects`` has rows,
one per selected pick-up object.


Read the episode results
------------------------

Open ``baseline/episode_results_rebuild0.jsonl`` in the Experiment output directory. The file
has one JSON object per finished episode. Here is the zero-action episode, formatted with
some fields omitted.

.. code-block:: json

   {
     "env_id": 0,
     "episode_in_env": 0,
     "success": false,
     "episode_length": 23,
     "progress": {
       "overall_score": 0.0,
       "criteria_by_name": {
         "pick_and_place": {
           "is_complete": false,
           "active_predicates": {
             "default_sequence": "object_is_above_height(object_name='pick_up_object', use_settled_state=True)"
           }
         }
       },
       "events": [],
       "consecutive_step_summary": [
         {"status": "waiting", "consecutive_steps": 0, "required_steps": 1}
       ]
     }
   }

* ``success: false`` records the task outcome. The episode reached the time limit with the
  pick-and-place task still incomplete.
* ``control_step_dt`` gives simulated seconds per control step. Multiply it by a predicate's
  episode-local step to obtain its simulation time. MP4 frame rates describe video playback.
* ``progress.events`` is empty and ``overall_score`` is ``0.0``: the cube was never lifted, so the episode
  completed neither of the two equally weighted stages.
* ``active_predicates`` shows that lifting the cube was the next stage. The placement check in
  ``consecutive_step_summary`` was still ``waiting`` because it only starts after the lift is complete.

For the same episode in the HTML report, open ``index.html`` in the Experiment output directory.
Select **baseline** under **Runs**, then open the episode. **Task completion summary** shows the
placement check as **Not reached**. The ``pick_and_place`` criteria below it show the lift check
as the next stage.

.. image:: ../../images/first_arena_experiment_episode_summary.png
   :width: 100%
   :alt: Baseline episode 0 in the HTML report, marked no progress with placement Not reached.

See :doc:`Predicates and Subtask Progress Tracking <../concepts/task/concept_progress_tracking_design>`
for how Arena records subtask progress and :ref:`consecutive-step-episode-summary` for the
meaning of each status in **Task completion summary**.


Change values from the command line
-----------------------------------

You can change values without editing the YAML. This command changes the shared episode
limit inherited by every Run:

.. code-block:: bash

   python isaaclab_arena/evaluation/experiment_runner.py \
     --viz kit \
     --experiment_config isaaclab_arena_environments/experiment_configs/getting_started_experiment.yaml \
     shared.rollout_limit.num_episodes=4

A value written directly inside a Run would still take priority over this shared override. To
change only one Run, start the path with ``runs.<name>``. This command reduces the number of
parallel environments in ``parallel_envs``:

.. code-block:: bash

   python isaaclab_arena/evaluation/experiment_runner.py \
     --viz kit \
     --experiment_config isaaclab_arena_environments/experiment_configs/getting_started_experiment.yaml \
     runs.parallel_envs.environment_builder.num_envs=8

This changes only ``environment_builder.num_envs`` in the ``parallel_envs`` Run. An override can
set any path below ``shared`` or below a Run the file declares, with dots for nesting. OSMO uses
the same paths below ``experiment_cfg``; for example, the shared override above becomes
``experiment_cfg.shared.rollout_limit.num_episodes=4`` at submission time. To run an Experiment
without a file, see :ref:`experiment-without-file`.

See :doc:`Arena Experiments <../concepts/concept_arena_experiments>` for the full
precedence order and configuration rules.


Next steps
----------

* Continue to :doc:`environment_variations` to sample controlled environment changes.
* Continue to :doc:`running_a_real_policy/index` to evaluate a trained policy.
