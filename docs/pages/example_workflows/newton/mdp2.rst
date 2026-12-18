.. _experiment-mdp2:

Policy evaluation with MDP2 (experimental)
==========================================

Arena uses manager-based environments by default. To run a policy on Isaac Lab's experimental
``MDP2RLEnv``, choose how the Run gets its scene, robot and task.

**Use an Arena environment**

Keep the Arena environment name and set ``environment_builder.env_type`` to ``mdp2``.
The task and embodiment must both provide MDP2 terms. Arena currently builds these environments
with Newton. For camera observations, select the Newton Warp renderer.

For a short recording check, save the following Experiment as ``gear.yaml``. It uses the
existing DROID gear insertion environment with a zero-action policy and a one-second
timeout. No policy server is required.

.. code-block:: yaml

   runs:
     gear:
       environment:
         type: gear_insertion
         embodiment: droid_abs_joint_pos
         enable_cameras: true
         hdr: null
         camera_width: 320
         camera_height: 180
       environment_builder:
         env_type: mdp2
         presets: newton
         cameras: {renderer: newton_warp}
         record_trajectories: true
         env_cfg_override:
           task:
             terminations:
               time_out: {episode_length_s: 1.0}
       policy: {type: zero_action}
       rollout_limit: {num_episodes: 2}

Run it from the repository root.

.. code-block:: bash

   isaaclab -p isaaclab_arena/evaluation/experiment_runner.py \
     --experiment_config gear.yaml --viz none --record_camera_video

Open ``outputs/<timestamp>/index.html`` to inspect episode outcomes, task progress and
camera videos. The ``gear/`` directory contains the episode records, videos and HDF5 dataset.
The zero-action policy should time out. Omit ``--record_camera_video`` to skip encoding clips
and set ``environment_builder.record_trajectories`` to ``false`` to skip trajectory recording.
The policy still receives its camera observations. Recording a trajectory saves the actions and
scene states. Arena-built MDP2 environments can replay recorded variation samples from files
without placement data. Replaying recorded layouts is not supported yet.

**Run the DROID pick-and-place example**

DROID uses the OpenPI policy to move a Rubik's cube from the Maple Table into a bowl.
Start the :doc:`OpenPI server <../../quickstart/running_a_real_policy/openpi>` with the
default ``pi05`` checkpoint on port ``8000``. In a second terminal, run the following
command from the repository root.

.. code-block:: bash

   isaaclab -p isaaclab_arena/evaluation/experiment_runner.py \
     --experiment_config isaaclab_arena_examples/mdp2/cube_into_bowl.yaml \
     --viz kit --record_camera_video

Use ``--viz none`` to run headless. After the three episodes finish, open
``outputs/<timestamp>/index.html`` to compare the lift and placement times with the videos
from all three cameras. The ``cube_into_bowl/`` directory contains the episode records,
videos and HDF5 trajectories.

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
