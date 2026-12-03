Migrating from v0.4 to v0.5
===========================

This guide lists the changes to Arena's public interfaces after ``v0.4.0``.
For new features, see the :doc:`release notes <release_notes>`.


Python environment API
----------------------

Breaking changes
^^^^^^^^^^^^^^^^

Lightwheel USD sources
~~~~~~~~~~~~~~~~~~~~~~

``LightwheelUsdSource`` was split by asset kind. Use ``LightwheelObjectUsdSource(...)`` for objects and
``LightwheelFloorplanUsdSource(...)`` for floorplans.

``LightwheelObjectUsdSource`` requires a ``file_name`` that pins one specific asset, so the same file is
returned every time. ``registry_name`` is an optional category filter.

A Lightwheel asset found in the SDK cache (``~/.cache/lightwheel_sdk``) is used without calling the
Lightwheel servers.


Script entry points
-------------------

Breaking changes
^^^^^^^^^^^^^^^^

External environments are Arena plugins
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``--external_environment_class_path`` was removed from every script. Declare the module that defines
your environment as an :ref:`Arena plugin <arena-plugins>` in your package's ``pyproject.toml``, and
install the package with ``docker/external_project/install_package.sh``, as
:doc:`../arena_in_your_repo/external_installation` shows. A minimal ``pyproject.toml``:

.. code-block:: toml

   [build-system]
   requires = ["setuptools"]
   build-backend = "setuptools.build_meta"

   [project]
   name = "my_package"
   version = "0.1.0"

   [project.entry-points."isaaclab_arena.plugins"]
   my_package = "my_package.franka_table_environment"

Decorate every environment factory with ``@register_environment``, as
:doc:`../arena_in_your_repo/external_environments` shows. The flag registered the class it named; a
plugin only registers the factories that its module decorates. A module that is only on
``PYTHONPATH`` cannot be a plugin, because no entry points are recorded for it.

Every script then finds the environment by its name, without a flag (#1804): ``experiment_runner.py``,
``policy_runner.py``, ``environment_runner.py``, ``train.py``, and Isaac Lab scripts started with
``--external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback``.

.. code-block:: bash

   # v0.4
   python isaaclab_arena/evaluation/policy_runner.py \
     --policy_type zero_action \
     --num_steps 50 \
     --external_environment_class_path my_package.franka_table_environment:ExternalFrankaTableEnvironment \
     franka_table \
     --object tomato_soup_can

   # v0.5
   python isaaclab_arena/evaluation/experiment_runner.py \
     runs.eval.environment.type=franka_table \
     runs.eval.environment.object=tomato_soup_can \
     runs.eval.policy.type=zero_action \
     runs.eval.rollout_limit.num_steps=50

.. _experiment-runner-removed-flags:

Experiment Runner flags
~~~~~~~~~~~~~~~~~~~~~~~

``experiment_runner.py`` used to accept the environment builder flags, such as ``--num_envs`` and
``--seed``, and ignore them. It now stops before Isaac Sim starts when it gets one of the flags
below, and prints the replacement:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Flag
     - Replacement
   * - ``--num_envs``, ``--env_spacing``, ``--seed``, ``--placement_seed``, ``--disable_fabric``,
       ``--mimic``, ``--presets``, ``--camera_renderer``, ``--language_instruction``
     - ``shared.environment_builder.<field>=<value>`` for every Run that does not set the field, or
       ``runs.<name>.environment_builder.<field>=<value>`` for one Run. The field has the flag's
       name, for example ``runs.<name>.environment_builder.num_envs=8``. A flag without a value,
       such as ``--mimic``, becomes ``=true``.
   * - ``--no_solve_relations``
     - ``environment_builder.solve_relations=false``
   * - ``--resolve_on_reset``, ``--no-resolve_on_reset``
     - ``environment_builder.resolve_on_reset=true``, ``environment_builder.resolve_on_reset=false``
   * - ``--policy_type``
     - ``runs.<name>.policy.type=<registered policy name or policy class path>``
   * - ``--num_steps``, ``--num_episodes``
     - ``runs.<name>.rollout_limit.num_steps=<steps>``,
       ``runs.<name>.rollout_limit.num_episodes=<episodes>``
   * - ``--env_spec``
     - ``runs.<name>.environment.type=<path>.yaml``, and ``runs.<name>.environment.<flag>=<value>``
       for each override flag that the YAML declares
   * - ``--distributed``
     - Not supported. See :ref:`distributed-evaluation-deprecation`.
   * - ``--external_environment_class_path``
     - Install the environment as an :ref:`Arena plugin <arena-plugins>`, then set
       ``runs.<name>.environment.type=<environment name>``

``--record_camera_video`` also stops the runner before startup when a Run does not set
``environment.enable_cameras: true``, and names those Runs. Before, such a Run failed after its
environment was built.

OSMO submission
~~~~~~~~~~~~~~~

``osmo/submit_evaluation_workflow.py`` and its Policy Runner workflows were removed. Submit an
Experiment with ``python -m osmo.submit_arena_experiment``, from a file with ``--experiment_cfg`` or
with the Runs given as overrides (see :ref:`experiment-without-file`). OSMO still starts the policy
server of each pi0, GR00T, Cosmos and DreamZero Run.

.. code-block:: bash

   # v0.4
   python -m osmo.submit_evaluation_workflow \
     --policy zero_action \
     --arena_env kitchen_pick_and_place \
     --arena_env_args '--object cracker_box --embodiment franka_ik' \
     --policy_runner_args '--num_episodes 5'

   # v0.5
   python -m osmo.submit_arena_experiment \
     experiment_cfg.runs.eval.environment.type=kitchen_pick_and_place \
     experiment_cfg.runs.eval.environment.object=cracker_box \
     experiment_cfg.runs.eval.environment.embodiment=franka_ik \
     experiment_cfg.runs.eval.policy.type=zero_action \
     experiment_cfg.runs.eval.rollout_limit.num_episodes=5

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - ``osmo.submit_evaluation_workflow``
     - ``osmo.submit_arena_experiment``
   * - ``--policy``
     - ``experiment_cfg.runs.<name>.policy.type``, with the policy types listed below
   * - ``--arena_env``, ``--arena_env_args``
     - ``experiment_cfg.runs.<name>.environment.type``,
       ``experiment_cfg.runs.<name>.environment.<field>``
   * - ``--policy_runner_args``
     - Fields below ``experiment_cfg.runs.<name>``, as in the
       :ref:`policy_runner.py table <policy-runner-deprecation>`
   * - ``--variation_args``
     - ``experiment_cfg.runs.<name>.variations.<path>=<value>``
   * - ``--workflow_name``, ``--pool``, ``--platform``, ``--priority`` and the other workflow options
     - ``osmo.workflow_name``, ``osmo.pool``, ``osmo.platform``, ``osmo.priority``, and so on.
       ``--dry_run`` stays a flag.
   * - ``--image``
     - ``experiment_runner.image``
   * - DreamZero: ``--server_pool``, ``--server_platform``, ``--server_cpus``, ``--server_memory``,
       ``--server_storage``, ``--server_image``
     - ``policy_server_osmo.pool``, ``policy_server_osmo.platform``, ``policy_server_osmo.cpus``,
       ``policy_server_osmo.memory``, ``policy_server_osmo.storage``, ``policy_server_osmo.image``
   * - DreamZero: ``--osmo_token_credential``
     - ``experiment_runner.osmo_token_credential``

The ``--policy`` values become these policy types:

- ``zero_action``: ``zero_action``
- ``pi0``: ``isaaclab_arena_openpi.policy.pi0_remote_policy.Pi0RemotePolicy``
- ``gr00t``: ``isaaclab_arena_gr00t.policy.gr00t_remote_closedloop_policy.Gr00tRemoteClosedloopPolicy``
- ``cosmos``: ``isaaclab_arena_cosmos.policy.cosmos_remote_policy.CosmosRemotePolicy``
- ``dreamzero``: ``isaaclab_arena_dreamzero.policy.dreamzero_remote_policy.DreamZeroRemotePolicy``

Other changes:

- ``experiment_runner.record_camera_video`` now defaults to ``false``. Set
  ``experiment_runner.record_camera_video=true`` to record camera videos. Every Run then needs
  ``environment.enable_cameras: true``.
- A GR00T Run must set ``policy.policy_config_yaml_path``. The removed GR00T workflow defaulted to
  the DROID config,
  ``isaaclab_arena_policies/isaaclab_arena_gr00t/policy/config/droid_manip_gr00t_closedloop_config.yaml``.
- DreamZero still runs its server in a separate workflow, submitted before the Experiment workflow.
  See :doc:`DreamZero <../development_team_internal/dreamzero>`.
- The submission builds the Runs on your machine, so an environment from an Arena plugin must be
  installed there and in the ``experiment_runner.image`` container.
- ``isaaclab_arena_environments/robolab/run_benchmark/submit_osmo_workflows.py`` submits one
  Experiment, with one Run per task and policy (``<task>_pi0``, ``<task>_gr00t``), instead of one
  workflow each. ``download_osmo_workflows.py`` and ``run_benchmark/plot_success_rates.py`` were
  removed. Download the results with ``osmo data download`` and plot them with
  ``python -m isaaclab_arena.visualization.plot_success_rates``, as
  :doc:`Multi-node Evaluation <../example_workflows/multi_node_evaluation/multi_node_evaluation>` shows.

Deprecations
^^^^^^^^^^^^

.. _policy-runner-deprecation:

policy_runner.py
~~~~~~~~~~~~~~~~

``policy_runner.py`` prints a ``FutureWarning`` and will be removed in v0.6. Use
``experiment_runner.py`` with an Experiment YAML file, or give the Run on the command line, as in
:ref:`experiment-without-file`.

.. code-block:: bash

   # v0.4
   python isaaclab_arena/evaluation/policy_runner.py \
     --policy_type zero_action \
     --num_episodes 10 \
     --num_envs 4 \
     kitchen_pick_and_place \
     --object mustard_bottle

   # v0.5
   python isaaclab_arena/evaluation/experiment_runner.py \
     runs.eval.environment.type=kitchen_pick_and_place \
     runs.eval.environment.object=mustard_bottle \
     runs.eval.environment_builder.num_envs=4 \
     runs.eval.policy.type=zero_action \
     runs.eval.rollout_limit.num_episodes=10

Each ``policy_runner.py`` option becomes a Run field or keeps its flag. ``eval`` is the Run name:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - ``policy_runner.py``
     - ``experiment_runner.py``
   * - ``<environment>``, or ``--env_spec <spec>.yaml``
     - ``runs.eval.environment.type=<environment>``, or ``runs.eval.environment.type=<spec>.yaml``
   * - Environment flags, such as ``--object mustard_bottle``, and the override flags of a graph YAML
     - ``runs.eval.environment.object=mustard_bottle``. A flag with several values becomes a list:
       ``runs.eval.environment.object_set=[cracker_box,sugar_box]``.
   * - ``--enable_cameras``
     - ``runs.eval.environment.enable_cameras=true``
   * - ``--policy_type <policy>``
     - ``runs.eval.policy.type=<policy>``
   * - Policy flags, such as ``--replay_file_path demo.hdf5``
     - ``runs.eval.policy.replay_file_path=demo.hdf5``
   * - ``--device cuda:1``
     - ``--device cuda:1`` sets the simulation device only. A policy with a ``device`` field, such as
       ``replay`` or ``rsl_rl``, keeps its default ``cuda:0`` unless the Run sets
       ``runs.eval.policy.device=cuda:1``.
   * - ``--num_steps 100``, ``--num_episodes 10``
     - ``runs.eval.rollout_limit.num_steps=100``, ``runs.eval.rollout_limit.num_episodes=10``
   * - ``--num_envs 4``
     - ``runs.eval.environment_builder.num_envs=4``. ``--num_envs`` and ``--mimic`` also set the
       environment field of the same name, if it has one. For such an environment, set both, for
       example ``runs.eval.environment.num_envs=4`` for ``gr1_table_multi_object_no_collision``.
   * - Other environment builder flags, such as ``--seed 7``
     - ``runs.eval.environment_builder.seed=7``. See the :ref:`Experiment Runner flags
       <experiment-runner-removed-flags>` for each flag.
   * - Variation overrides, such as ``light.hdr_image.enabled=true``
     - ``runs.eval.variations.light.hdr_image.enabled=true``
   * - ``--list_variations``
     - ``--list_variations``. The Run also needs a policy type, for example
       ``runs.eval.policy.type=zero_action``.
   * - ``--record_camera_video``
     - ``--record_camera_video``. The Run also needs ``runs.eval.environment.enable_cameras=true``.
   * - ``--viz``, ``--record_viewport_video``, ``--output_base_dir``, ``--serve_evaluation_report``,
       ``--evaluation_report_port``
     - Unchanged
   * - ``--distributed``
     - Not supported. See :ref:`distributed-evaluation-deprecation`.

The Experiment Runner writes each Run's results to a subdirectory named after the Run, for example
``<output_base_dir>/<timestamp>/eval/episode_results_rebuild0.jsonl`` instead of
``<output_base_dir>/<timestamp>/episode_results_rank0.jsonl``. Video file names gain the rebuild index,
such as ``viewport-rebuild0_0000.mp4``. The Experiment directory also holds
``arena_experiment_result.json`` with the results of every Run.

.. _distributed-evaluation-deprecation:

Multi-GPU evaluation with ``--distributed``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``policy_runner.py --distributed`` with ``torchrun`` prints a ``FutureWarning`` and will be removed
with ``policy_runner.py`` in v0.6 (#1459). The Experiment Runner does not support it. Run more
environments in one process with ``environment_builder.num_envs``, or submit the Experiment to OSMO,
which runs each Run on its own GPU.
