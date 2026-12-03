Deformable Pick and Place
=========================

Pick up a deformable cube with the DROID robot and place it on a plate. The same task can run
with either the Newton or PhysX deformable-body backend. This walkthrough covers previewing and
teleoperating the environment, recording and replaying demonstrations, and evaluating an OpenPI policy.

Task Overview
-------------

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Property
     - Value
   * - **Task ID**
     - ``droid_deformable_pick_and_place``
   * - **Embodiment**
     - DROID; absolute joint-position control for OpenPI and differential inverse kinematics
       for teleoperation
   * - **Scene**
     - Maple table with a deformable cube and a plate
   * - **Task**
     - Pick up the cube, place it on the plate, and let it settle
   * - **Physics**
     - Newton by default; select the backend-specific deformable asset for PhysX. See Newton's
       `VBD solver tuning guide <https://newton-physics.github.io/newton/latest/concepts/simulation_tuning_vbd.html>`_
       for deformable simulation parameters.

Prerequisites
-------------

Complete the :doc:`Arena installation <../../quickstart/installation>` and start your Arena
runtime. Run these commands from the repository root in the activated native environment or
inside the Base Docker container (``/workspaces/isaaclab_arena``).

Preview the Environment
-----------------------

Use a zero-action policy to inspect either backend. Each command runs one Run named ``preview``:

.. tab-set::

   .. tab-item:: Newton
      :selected:

      .. code-block:: bash

         python isaaclab_arena/evaluation/experiment_runner.py \
           --viz kit \
           runs.preview.environment.type=droid_deformable_pick_and_place \
           runs.preview.environment.pick_object=deformable_cube_newton \
           runs.preview.policy.type=zero_action \
           runs.preview.rollout_limit.num_steps=1000

   .. tab-item:: PhysX

      .. code-block:: bash

         python isaaclab_arena/evaluation/experiment_runner.py \
           --viz kit \
           runs.preview.environment.type=droid_deformable_pick_and_place \
           runs.preview.environment.pick_object=deformable_cube_physx \
           runs.preview.policy.type=zero_action \
           runs.preview.rollout_limit.num_steps=1000

The preview exits after 1,000 steps. Increase ``runs.preview.rollout_limit.num_steps`` for a
longer preview, or press ``Ctrl+C`` in the terminal to stop it.

.. note::
   The default embodiment, ``droid_abs_joint_pos``, takes absolute joint positions. A zero action
   is therefore a target of 0 rad for every arm joint, so during the preview the arm moves from its
   start pose toward the joint-zero pose.

You should see the DROID robot with a deformable cube and a round plate on the maple table.
The placement relations are the same for both physics backends, with the initial poses sampled
as shown below.

.. image:: ../../../images/deformable_pick_and_place_sampled_placements.png
   :align: center
   :alt: Four sampled deformable pick-and-place initial placements

Teleoperate the Task
--------------------

The Isaac Lab teleoperation script can control the task through Arena's interop callback.
Choose the tab for your input device, then run the command for the simulation backend.

See :ref:`spacemouse_setup` for the required host permissions and Docker setup.

.. tab-set::

   .. tab-item:: Keyboard
      :selected:

      **Newton**

      .. code-block:: bash

         python submodules/IsaacLab/scripts/environments/teleoperation/teleop_se3_agent.py \
           --task droid_deformable_pick_and_place \
           --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \
           --teleop_device keyboard \
           --viz kit \
           --pick_object deformable_cube_newton \
           --embodiment droid_differential_ik

      **PhysX**

      .. code-block:: bash

         python submodules/IsaacLab/scripts/environments/teleoperation/teleop_se3_agent.py \
           --task droid_deformable_pick_and_place \
           --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \
           --teleop_device keyboard \
           --viz kit \
           --pick_object deformable_cube_physx \
           --embodiment droid_differential_ik

      .. include:: ../../_includes/keyboard_controls.rst.inc

   .. tab-item:: SpaceMouse

      **Newton**

      .. code-block:: bash

         python submodules/IsaacLab/scripts/environments/teleoperation/teleop_se3_agent.py \
           --task droid_deformable_pick_and_place \
           --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \
           --teleop_device spacemouse \
           --viz kit \
           --pick_object deformable_cube_newton \
           --embodiment droid_differential_ik

      **PhysX**

      .. code-block:: bash

         python submodules/IsaacLab/scripts/environments/teleoperation/teleop_se3_agent.py \
           --task droid_deformable_pick_and_place \
           --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \
           --teleop_device spacemouse \
           --viz kit \
           --pick_object deformable_cube_physx \
           --embodiment droid_differential_ik

      .. include:: ../../_includes/spacemouse_controls.rst.inc

Record and Replay Demonstrations
--------------------------------

For recording and replay, select a cube with a tetrahedral simulation mesh already stored in its USD.
The procedural cubes used above are tetrahedralized by fTetWild at spawn time, so their node count and
connectivity can change between launches. An HDF5 demonstration stores the initial nodal state and replay
requires the same topology.

.. tab-set::

   .. tab-item:: Newton
      :selected:

      .. code-block:: bash

         python submodules/IsaacLab/scripts/tools/record_demos.py \
           --task droid_deformable_pick_and_place \
           --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \
           --pick_object deformable_cube_tetmesh_newton \
           --embodiment droid_differential_ik \
           --teleop_device keyboard --cloudxr_env none --viz kit \
           --num_demos 1 --num_success_steps 1 --no-reset_sim_buffer_each_episode \
           --dataset_file datasets/deformable_pick_and_place_newton.hdf5

         python submodules/IsaacLab/scripts/tools/replay_demos.py \
           --task droid_deformable_pick_and_place \
           --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \
           --pick_object deformable_cube_tetmesh_newton \
           --embodiment droid_differential_ik \
           --viz kit --num_envs 1 \
           --dataset_file datasets/deformable_pick_and_place_newton.hdf5

   .. tab-item:: PhysX

      .. code-block:: bash

         python submodules/IsaacLab/scripts/tools/record_demos.py \
           --task droid_deformable_pick_and_place \
           --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \
           --pick_object deformable_cube_tetmesh_physx \
           --embodiment droid_differential_ik \
           --teleop_device keyboard --cloudxr_env none --viz kit \
           --num_demos 1 --num_success_steps 1 --no-reset_sim_buffer_each_episode \
           --dataset_file datasets/deformable_pick_and_place_physx.hdf5

         python submodules/IsaacLab/scripts/tools/replay_demos.py \
           --task droid_deformable_pick_and_place \
           --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \
           --pick_object deformable_cube_tetmesh_physx \
           --embodiment droid_differential_ik \
           --viz kit --num_envs 1 \
           --dataset_file datasets/deformable_pick_and_place_physx.hdf5

Place the cube on the plate and let it settle. The recorder saves the successful attempt and exits.

Replay restores the recorded initial state, applies the recorded actions, and reports how many
episodes it replayed. The baked USD fixes the mesh topology. The simulated trajectory can still
vary across runs.

.. note::

   Known bug: on the **PhysX** deformable backend, the first Isaac RTX camera frame after
   ``reset()`` still shows the previous visual mesh even though the physics state has already
   been updated, resulting in an incorrect first frame in recording for every episode.
   See `Isaac Lab issue #9339 <https://github.com/isaac-sim/IsaacLab/issues/9339>`_.
   This does not affect Newton.

Evaluate with OpenPI
--------------------

Start the local OpenPI server in a separate terminal:

.. code-block:: bash

   ./isaaclab_arena_policies/isaaclab_arena_openpi/docker/run_openpi_server.sh

Then evaluate four parallel environments for 16 completed episodes:

.. tab-set::

   .. tab-item:: Newton
      :selected:

      .. code-block:: bash

         python isaaclab_arena/evaluation/experiment_runner.py \
           --viz kit \
           runs.openpi.environment.type=droid_deformable_pick_and_place \
           runs.openpi.environment.pick_object=deformable_cube_newton \
           runs.openpi.environment.enable_cameras=true \
           runs.openpi.environment_builder.num_envs=4 \
           runs.openpi.policy.type=isaaclab_arena_openpi.policy.pi0_remote_policy.Pi0RemotePolicy \
           runs.openpi.rollout_limit.num_episodes=16

      A local 16-episode OpenPI ``pi05`` validation run succeeded in 9 episodes (56.25%).
      This small stochastic run validates the workflow.

   .. tab-item:: PhysX

      .. code-block:: bash

         python isaaclab_arena/evaluation/experiment_runner.py \
           --viz kit \
           runs.openpi.environment.type=droid_deformable_pick_and_place \
           runs.openpi.environment.pick_object=deformable_cube_physx \
           runs.openpi.environment.enable_cameras=true \
           runs.openpi.environment_builder.num_envs=4 \
           runs.openpi.policy.type=isaaclab_arena_openpi.policy.pi0_remote_policy.Pi0RemotePolicy \
           runs.openpi.rollout_limit.num_episodes=16

      A local 16-episode OpenPI ``pi05`` validation run succeeded in 15 episodes (93.75%).
      This small stochastic run validates the workflow.

The following rollout shows one successful Newton episode from an external camera and the
robot wrist camera:

.. image:: ../../../images/deformable_pick_and_place_openpi.gif
   :align: center
   :alt: Successful Newton deformable pick-and-place rollout from external and wrist cameras
