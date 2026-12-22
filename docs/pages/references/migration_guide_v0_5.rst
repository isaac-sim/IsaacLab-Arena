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

New options
^^^^^^^^^^^

``environment_builder.cameras`` accepts ``resolution_scale`` (default ``1.0``). With
``resolution_mode: POLICY_DEFAULT`` it multiplies the policy's image size, so the cameras render more
pixels than the policy reads and the policy downsamples them. A scale other than ``1.0`` is rejected with
``EMBODIMENT_DEFAULT``.


Physics, rendering, and teleoperation
-------------------------------------

Arena now runs OVPhysX and OVRTX outside Kit. Use ``--presets ovphysx`` and ``--camera_renderer ovrtx``,
or their aliases ``physx`` and ``rtx``. In Experiment YAML, use ``renderer: OVRTX`` under
``environment_builder.cameras``. The Environment Runner also supports ``--presets newton``.

* **Viewport and video.** Use ``--viz newton`` for OpenGL or ``--viz newton_rtx`` for an OVRTX
  viewport with either physics backend. Without ``--viz``, ``--record_viewport_video`` starts a
  headless Newton viewer. Use ``--viz none`` for camera-only recording.
* **Callback cameras.** When an environment callback adds a plain Lab ``CameraCfg`` for OVRTX, set
  ``renderer_cfg=OVRTXRendererCfg()``. For cameras mounted on moving bodies, also set
  ``update_latest_camera_pose=True`` so the camera follows its parent.
* **Camera batching and tiling.** Arena refreshes observed OVRTX cameras in a batch before computing
  full observations. Untiled cameras use one render product per environment to preserve individual
  lens calibration. Tiled and untiled cameras currently use separate renderer instances. Camera
  count, tiling, and batching affect throughput, so remeasure rendering performance after migration.
* **Texture color space.** OVRTX images can differ from Kit's RTX images. For example, Kit treated
  16-bit, multichannel PNG textures with automatic color space as linear, while OVRTX applied an
  sRGB-to-linear conversion. This changes texture brightness. Set an explicit texture color space
  matching the source encoding when authoring assets, and revalidate image-based policies and visual
  baselines after switching renderers.
* **Headset teleoperation.** The standard install includes :ref:`OVXR support <arena-ovxr-runtime>`. Add
  ``--ovxr`` to ``isaaclab teleop run`` or ``isaaclab teleop record`` for OVPhysX and OVRTX.
* **Fixture friction.** OVPhysX ignores the legacy USD ``physxJoint:jointFriction`` coefficient.
  On both backends, Arena sets ``ImplicitActuatorCfg.viscous_friction`` for the library microwave
  and selected Lightwheel kitchen fixtures. Articulation references inherit the background's defaults.
  The one-wall coastal microwave also sets equal static and dynamic friction efforts on its door hinge.
  To override individual joints, set ``joint_viscous_friction`` by joint name in N·m·s/rad for
  revolute joints or N·s/m for prismatic joints. To calibrate a fixed-base fixture from its original
  USD, run the following in an Arena runtime with Kit PhysX and OVPhysX installed:

  .. code-block:: bash

     isaaclab -p isaaclab_arena/assets/preprocessing/calibrate_joint_friction.py \
       --asset lightwheel_kitchen_one_wall_coastal --joint microjoint \
       --efforts 0 .0002 .0006 .002 .006 .02 .06 \
       --dry 0 2e-7 1e-6 --viscous 0 .00002 .0001 \
       --output outputs/microwave_friction

  The script accepts an Arena asset name or local USD and a joint whose closed limit is zero.
  Choose pulse efforts in the robot's operating range and set ``--coast-seconds`` long enough to
  capture the opening peak. Open ``report.html`` in the output directory for the best tested
  coefficients, trajectory and peak-opening plots, and errors on held-out pulses.

  .. note::

     The calibration was tested on the branch for
     `Arena PR #1905 <https://github.com/isaac-sim/IsaacLab-Arena/pull/1905>`_
     with its pinned Isaac Lab 3.1.0.
     Lab deprecated Isaac Sim (Kit) PhysX in 3.1 and schedules its removal for 3.2.
     Use the pinned 3.1.0 environment for calibration: the script needs Kit PhysX to record
     the reference motion before it can fit the OVPhysX coefficients.

* **DROID gripper.** OVPhysX and Newton now default to a ``joint_effort_limit`` of 1.0 N·m on
  ``finger_joint``, including in the deformable pick-and-place example.

See :doc:`../concepts/environment/physics_backend_selection` for backend and viewer combinations.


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


Task success
------------

``PickAndPlaceTask`` now requires the robot to let go of the object. When the embodiment has a gripper
model (DROID and Franka) and the object is rigid, no finger may touch the object while it rests on its
destination. Before, an object pressed onto its destination while still in the gripper counted as placed
and ended the episode. Pick-and-place success rates can therefore be lower than with v0.4. Embodiments
without a gripper model and deformable objects are not affected. ``force_threshold`` must now be positive,
because it is also the finger contact force that counts as touching.


OSMO
----

An OSMO workflow in which every Run failed now ends ``FAILED``. The ``collect-experiment-outputs`` task
still uploads the Experiment output with its report, then exits with status 1. Before, every task
ended ``COMPLETED``, and failed Runs showed only in the report and the collector log. A workflow in
which only some Runs failed still ends ``COMPLETED``.
