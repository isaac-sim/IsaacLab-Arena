.. _experiment-mdp2:

Policy evaluation with MDP2 (experimental)
==========================================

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
policy configuration. Start the :doc:`OpenPI server <../../quickstart/running_a_real_policy/openpi>`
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
scene states. Arena-built MDP2 environments can replay recorded variation samples from files
without placement data. Replaying recorded layouts is not supported yet.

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
