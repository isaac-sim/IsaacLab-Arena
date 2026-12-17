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


Experiment configuration
------------------------

Breaking changes
^^^^^^^^^^^^^^^^

Camera options of the environment builder
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The camera options of ``ArenaEnvBuilderCfg`` moved into a nested ``cameras`` section
(``EmbodimentCamerasCfg``):

.. list-table::
   :header-rows: 1

   * - v0.4
     - v0.5
   * - ``camera_resolution_mode``
     - ``cameras.resolution_mode``
   * - ``camera_renderer``
     - ``cameras.renderer``

In an Experiment Run:

.. code-block:: yaml

   environment_builder:
     cameras:
       resolution_mode: POLICY_DEFAULT
       renderer: NEWTON_WARP

The ``--camera_renderer`` flag of the argparse scripts is unchanged.

New options
^^^^^^^^^^^

``environment_builder.cameras`` accepts ``resolution_scale`` (default ``1.0``). With
``resolution_mode: POLICY_DEFAULT`` it multiplies the policy's image size, so the cameras render more
pixels than the policy reads and the policy downsamples them. A scale other than ``1.0`` is rejected with
``EMBODIMENT_DEFAULT``.


Isaac Lab launcher
------------------

Isaac Lab 3.1 replaces ``isaaclab.sh`` with the ``isaaclab`` command, and the Arena image no longer provides
``isaaclab.sh``. In the container, scripts and ``docker exec`` commands call ``isaaclab -p``:

.. code-block:: bash

   # v0.4
   docker exec <container> isaaclab.sh -p isaaclab_arena/evaluation/policy_runner.py ...

   # v0.5
   docker exec <container> isaaclab -p isaaclab_arena/evaluation/policy_runner.py ...


Reinforcement learning training
-------------------------------

Arena removed its ``train.py`` wrapper with the Isaac Lab 3.1 pin. Run ``isaaclab train`` with the same
arguments. See :doc:`../example_workflows/reinforcement_learning/step_2_policy_training`.

.. code-block:: bash

   # v0.4
   python isaaclab_arena/scripts/train.py \
     --rl_library rsl_rl \
     --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \
     --task lift_object --rl_training_mode --num_envs 4096

   # v0.5
   isaaclab train \
     --rl_library rsl_rl \
     --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \
     --task lift_object --rl_training_mode --num_envs 4096

Isaac Lab 3.1 removed ``RslRlPpoActorCriticCfg``. ``RLPolicyCfg`` configures the actor and the critic as
separate ``RslRlMLPModelCfg`` models, so a custom ``rl_policy_cfg`` that sets ``policy`` sets ``actor`` and
``critic`` instead:

.. code-block:: python

   # v0.4
   policy = RslRlPpoActorCriticCfg(
       init_noise_std=1.0,
       actor_hidden_dims=[256, 128, 64],
       critic_hidden_dims=[256, 128, 64],
       activation="elu",
   )

   # v0.5
   actor = RslRlMLPModelCfg(
       hidden_dims=[256, 128, 64],
       activation="elu",
       distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
   )
   critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu")

Hydra overrides of ``agent.policy.*`` become ``agent.actor.*`` and ``agent.critic.*``, for example
``agent.actor.activation=relu agent.critic.activation=relu``.


OSMO
----

An OSMO workflow in which every Run failed now ends ``FAILED``. The ``collect-experiment-outputs`` task
still uploads the Experiment output with its report, then exits with status 1. Before, every task
ended ``COMPLETED``, and failed Runs showed only in the report and the collector log. A workflow in
which only some Runs failed still ends ``COMPLETED``.


Object physics
--------------

Rigid objects spawned from a USD file now limit how fast PhysX pushes them out of an overlap with another
body to 0.3 m/s (``RIGID_OBJECT_MAX_DEPENETRATION_VELOCITY`` in ``isaaclab_arena.assets.object``). Most
asset USDs leave this limit unset, and the PhysX default of 3 m/s can fling an object that the gripper
releases while pressing it into a container. The limit replaces a value set in the USD and also applies to
the object's contacts with the robot. An object that sets ``rigid_props`` in its ``spawn_cfg_addon`` keeps
its own settings and gets no limit from Arena.

Results of tasks with rigid objects can differ from v0.4.
