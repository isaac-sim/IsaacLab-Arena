Arena Experiments
=================

An Arena Experiment groups one or more named Runs into one evaluation. Each Run selects an
existing Environment Definition and combines it with a policy and the settings that control the
rollout.

The **Experiment Definition** is the YAML file that describes those Runs. It is the main interface
for evaluation: run the same definition locally with the Experiment Runner, or submit it to OSMO
for managed execution.

.. note::

   A Run can reuse either form of Arena :doc:`Environment Definition
   <environment/environment_definition>`:

   * a registered Python environment, selected by name in ``environment.type``; or
   * an existing ``ArenaEnvGraphSpec`` YAML file, selected by its path in ``environment.type``.

   A Run can also load a registered Isaac Lab MDP2 environment directly.
   See :ref:`experiment-mdp2`. Different Runs in the same Experiment can use different forms.

   The Experiment Definition describes the evaluation. The Environment Definition describes the
   scene, embodiment, and task. Each Run builds a fresh runtime environment from that definition.

.. grid:: 1 1 3 3
   :gutter: 2

   .. grid-item-card:: Experiment Definition
      :class-card: sd-shadow-sm

      The typed YAML file. It holds shared values and one or more named Runs.

   .. grid-item-card:: Run
      :class-card: sd-shadow-sm

      One Environment Definition combined with one policy and rollout settings. A Run can contain
      many parallel simulated environments.

   .. grid-item-card:: Execution
      :class-card: sd-shadow-sm

      The Experiment Runner executes locally. OSMO schedules the same Runs on managed compute.


The Experiment Definition
-------------------------

The YAML has a required ``runs`` mapping. A ``shared`` mapping is optional. When present, its
values are reused by every Run. An optional top-level ``name`` string names the Experiment; if it is not
given, the name is taken from the YAML file name (without extension). An optional top-level ``kpi_exporters``
list names the registered KPI exporters (see the `KPI exporter registry
<https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_benchmarking/benchmarks/registry.py>`_)
that write the Experiment's KPI records once every Run has completed. An empty list exports no KPIs. KPIs are
aggregated over all Runs of the Experiment. Each key below ``runs`` is a Run name:

.. code-block:: yaml

   name: my_experiment
   kpi_exporters: [success_rate, timing]
   shared:
     environment:
       type: pick_and_place_maple_table
       embodiment: droid_rel_joint_pos
       hdr: home_office_robolab
     policy:
       type: zero_action
     rollout_limit:
       num_steps: 50

   runs:
     baseline: {}

     billiard_hall:
       environment:
         hdr: billiard_hall_robolab

``baseline`` inherits all shared values. ``billiard_hall`` inherits them too, then replaces only
the background. The Run name comes from its key below ``runs``; there is no separate ``name``
field. Arena uses this name in command-line overrides, output directories, and reports.

``rollout_limit`` sets when a Run stops. ``num_rebuilds`` is a Run field next to it that sets how
many times the Run builds a fresh environment. These settings give:

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Settings
     - Result
   * - ``num_steps: 50``
     - Each rebuild runs 50 environment steps.
   * - ``num_episodes: 30``, ``num_rebuilds: 3``
     - 10 / 10 / 10 episodes. With 31, the first rebuild gets the extra one: 11 / 10 / 10.
   * - ``num_episodes_per_rebuild: [20, 5, 5]``, ``num_rebuilds: 3``
     - 20 / 5 / 5 episodes.
   * - ``num_episodes: 30``, ``num_episodes_per_rebuild: [20, 5, 5]``, ``num_rebuilds: 3``
     - 20 / 5 / 5 episodes. ``num_episodes`` matches the sum of the list.
   * - No limit
     - The policy's own length. Only a policy with a fixed action-sequence length supports this.

These combinations are rejected:

* ``num_steps`` with ``num_episodes`` or ``num_episodes_per_rebuild``.
* ``num_episodes`` smaller than ``num_rebuilds``.
* ``num_episodes_per_rebuild`` with a length other than ``num_rebuilds``.
* ``num_episodes`` that differs from the sum of ``num_episodes_per_rebuild``.
* ``num_episodes_per_rebuild`` with replay from recorded variation samples.

``num_rebuilds`` sits at the Run level, beside ``rollout_limit``:

.. code-block:: yaml

   num_rebuilds: 3
   rollout_limit:
     num_episodes_per_rebuild: [20, 5, 5]   # rebuild 0: 20, rebuild 1: 5, rebuild 2: 5

See :doc:`Record and Replay Experiments <experiment_record_replay>` for variation recording,
partial and complete replay, and episode scheduling across one or more rebuilds.

Runs keep their YAML order and execute locally in that order.


.. _experiment-mdp2:

Evaluate a policy on MDP2
--------------------------

Arena uses manager-based environments by default. To run a policy on Isaac Lab's experimental
``MDP2RLEnv``, choose how the Run gets its scene, robot and task.

**Use an Arena environment**

Keep the Arena environment name and set ``environment_builder.env_type`` to ``mdp2``.
The task and embodiment must both provide MDP2 terms. Arena currently builds these environments
with Newton. For camera observations, select the Newton Warp renderer.

.. code-block:: yaml

   environment:
     type: pick_and_place_maple_table
     embodiment: droid_abs_joint_pos
     enable_cameras: true
   environment_builder:
     env_type: mdp2
     presets: newton
     cameras:
       renderer: newton_warp

Use the complete cube example below for DROID's physics settings, camera resolution and
policy configuration. Start the :doc:`OpenPI server <../quickstart/running_a_real_policy/openpi>`
with the default pi05 checkpoint on port 8000, then run this command from the repository root.

.. code-block:: bash

   isaaclab -p isaaclab_arena/evaluation/experiment_runner.py \
     --experiment_config isaaclab_arena_examples/mdp2/cube_into_bowl.yaml \
     --viz kit --record_camera_video

The example runs three episodes and enables HDF5 trajectory recording. Open
``outputs/<timestamp>/index.html`` to inspect the lift and placement milestones and camera videos.
The Run directory ``cube_into_bowl/`` contains the episode records, videos and dataset.
Use ``--viz none`` to run headless. Omit ``--record_camera_video`` to skip encoding clips
and set ``environment_builder.record_trajectories`` to ``false`` to skip trajectory recording.
The policy still receives its camera observations. Recording a trajectory saves the actions and
scene states. MDP2 runs do not support replaying recorded variation samples or layouts yet.

**Episode results and tracked events**

With ``num_episodes``, Lab assigns episode IDs and records outcomes, quantities and milestone
times. With ``num_steps``, Arena captures those values before each automatic reset. Only completed
episodes appear in the report.

For repeated events, Arena normally reads Lab's occurrence flags and keeps the timestamps for
the current episodes. If the environment enables ``record_episode_events`` with an episode budget
and time limit, Arena reads Lab's event history instead. Lab reserves 12 bytes per possible
step per episode for each repeating task, so large evaluations can benefit from the default.

**Use a registered Isaac Lab environment**

Set ``environment.type`` to ``lab_mdp2`` and supply the Gym ID. An optional module prefix
imports the registration before lookup. For example, this complete Experiment runs without
a policy server.

.. code-block:: yaml

   runs:
     balance:
       environment:
         type: lab_mdp2
         gym_id: isaaclab_tasks_experimental:Isaac-Cartpole-MDP2
       environment_builder:
         num_envs: 2
       policy:
         type: zero_action
       rollout_limit:
         num_episodes: 3

The registration supplies the full ``MDP2RLEnvCfg``, including its cameras. Use
``environment_builder.env_cfg_override`` to adjust its Lab settings. Arena placement
requires an Arena-built scene. For a task without a
termination named ``success``, Arena leaves the episode outcome unknown and reports
any quantities the task marks for recording.


.. _sequential-batch-experiment-runner:

One definition, two execution paths
-----------------------------------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Local — Experiment Runner
      :class-card: sd-shadow-sm

      Loads the YAML once and executes its Runs in order in one process and one
      SimulationApp. Every Run builds a fresh environment. The runner stops at the first failure
      unless ``--continue_on_error`` is set.

   .. grid-item-card:: Managed — OSMO
      :class-card: sd-shadow-sm

      Turns every Run into an independently scheduled group. Runs can execute at the same time
      when resources are available. OSMO then collects their outputs into one combined result.

The CLI override root depends on the execution path:

.. tab-set::

   .. tab-item:: Run locally

      The Experiment Runner receives the Experiment Definition directly.

      * Use ``shared.<path>=<value>`` to change a shared value.
      * Use ``runs.<name>.<path>=<value>`` to change one Run.
      * Use ``kpi_exporters=[<name>,<name>,...]`` to change the KPI exporters.

      .. code-block:: bash

         python isaaclab_arena/evaluation/experiment_runner.py \
           --experiment_config path/to/experiment.yaml \
           shared.rollout_limit.num_steps=100

   .. tab-item:: Preview an OSMO workflow

      OSMO nests the Experiment below ``experiment_cfg``, so Experiment overrides need that prefix.

      * Use ``experiment_cfg.shared.<path>=<value>`` to change a shared value.
      * Use ``experiment_cfg.runs.<name>.<path>=<value>`` to change one Run.
      * Use ``experiment_cfg.kpi_exporters=[<name>,<name>,...]`` to change the KPI exporters.

      .. code-block:: bash

         python -m osmo.submit_arena_experiment \
           --experiment_cfg path/to/experiment.yaml \
           --dry_run \
           experiment_cfg.shared.rollout_limit.num_steps=100

Both commands set the same ``shared.rollout_limit.num_steps`` field. A value written inside an
individual Run still takes priority over the shared override.

.. _experiment-without-file:

Run an Experiment without a file
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Overrides change the Experiment the same way editing its YAML file would. Without
``--experiment_config``, they start from an empty Experiment. This command runs one Run named
``quick``:

.. code-block:: bash

   python isaaclab_arena/evaluation/experiment_runner.py \
     runs.quick.environment.type=kitchen_pick_and_place \
     runs.quick.environment.object=mustard_bottle \
     runs.quick.policy.type=zero_action \
     runs.quick.rollout_limit.num_steps=50

The Experiment is named ``<timestamp>_experiment``, for example
``2026-11-27_14-42-54_experiment``, unless you pass ``name=<name>``.

``python -m osmo.submit_arena_experiment`` accepts the same overrides without ``--experiment_cfg``,
each prefixed with ``experiment_cfg.``.

Override rules
~~~~~~~~~~~~~~

* ``path=value`` sets a value and ``~path`` removes one, for example ``~runs.<name>`` drops a Run.
  ``+path=value`` and ``++path=value`` mean the same as ``path=value``.
* These Hydra forms are rejected: sweeps such as ``path=1,2``, ``~path=value``,
  ``path@package=value``, and ``extend_list(...)``. Write a list as ``path=[1,2]``.
* With a file, an override can set ``name``, ``kpi_exporters``, and any path below ``shared`` or
  below a Run the file declares. It cannot add a Run, and a misspelled Run name fails with the list
  of Runs in the file.
* A mapping value replaces the whole mapping. Use it to switch a Run to another type, for example
  ``'runs.x.policy={type:replay,replay_file_path:demo.hdf5}'``. Quote it, because the shell expands
  braces.

For remote policies, configure the policy client inside its Run like any other policy. Start the
policy server separately for local execution. OSMO can co-schedule a server for supported policy
types.

Follow :doc:`First Arena Experiment <../quickstart/arena_experiment>` for a complete local
example.
For OSMO setup and submission options, see :doc:`Multi-node Evaluation
<../example_workflows/multi_node_evaluation/multi_node_evaluation>`.

.. _experiment-several-gpus:

Use several GPUs on one machine
-------------------------------

The Experiment Runner uses one GPU. To use several GPUs, start one Experiment Runner per GPU and
give each one some of the Runs:

* ``CUDA_VISIBLE_DEVICES=<gpu>`` selects the GPU. Keep ``--device`` at its default, ``cuda:0``.
* ``'~runs.<name>'`` leaves a Run out. Keep the quotes.
* ``--experiment_output_directory`` gives each Experiment Runner its own output folder, which must
  be new or empty.

For example, these commands split the Runs of the :doc:`First Arena Experiment
<../quickstart/arena_experiment>` over two GPUs. Run them in two terminals:

.. code-block:: bash

   # Terminal 1: GPU 0
   CUDA_VISIBLE_DEVICES=0 python isaaclab_arena/evaluation/experiment_runner.py \
     --experiment_config isaaclab_arena_environments/experiment_configs/getting_started_experiment.yaml \
     --experiment_output_directory outputs/two_gpus/gpu0 \
     '~runs.swap_objects' '~runs.parallel_envs'

   # Terminal 2: GPU 1
   CUDA_VISIBLE_DEVICES=1 python isaaclab_arena/evaluation/experiment_runner.py \
     --experiment_config isaaclab_arena_environments/experiment_configs/getting_started_experiment.yaml \
     --experiment_output_directory outputs/two_gpus/gpu1 \
     '~runs.baseline' '~runs.change_background_hdr'

Each Experiment Runner writes the results of its own Runs. To see all Runs in one report, run this
after both have finished:

.. code-block:: bash

   python isaaclab_arena/visualization/report.py --video_dir outputs/two_gpus

Reuse values with ``shared``
----------------------------

``shared`` removes repetition. Arena applies these values to every Run, then places each Run's
own values on top. A Run only needs to declare what is different.

Values are applied in this order, from lowest to highest priority:

.. code-block:: text

   typed configuration defaults
                 ↓
   shared values, including shared.* CLI overrides
                 ↓
   values written in an individual Run
                 ↓
   runs.<name>.* CLI overrides

.. dropdown:: Configuration rules
   :animate: fade-in

   * The only top-level fields are ``name``, ``kpi_exporters``, ``shared``, and ``runs``.
   * ``runs`` must contain at least one Run.
   * A Run name starts with a letter or underscore. It can then contain letters, numbers,
     underscores, or hyphens.
   * Each ``kpi_exporters`` name must be a registered KPI exporter and appear once.


Choosing a runner
-----------------

.. note::

   Use the **Experiment Runner** for policy evaluations defined in YAML. Use the **Environment
   Runner** (``isaaclab_arena/scripts/environment_runner.py``) to inspect and physically manipulate
   an environment without a policy. An environment that an :ref:`Arena plugin <arena-plugins>`
   registers runs in the Experiment Runner.


Related concepts
----------------

* :doc:`Environment Design <environment/index>`
* :doc:`Policy Design <policy/index>`
* :doc:`Environment Variations <variations/index>`

.. toctree::
   :hidden:
   :maxdepth: 1

   experiment_record_replay
