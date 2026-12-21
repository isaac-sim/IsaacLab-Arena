.. _experiment-mdp2:

Policy evaluation with MDP2 (experimental)
==========================================

Arena uses manager-based environments by default. To evaluate a policy with Isaac Lab's
``MDP2RLEnv``, you can use an Arena environment or load one registered with Gymnasium.

**Use an Arena environment**

Keep the environment name and set ``environment_builder.env_type`` to ``mdp2``.
The task and embodiment must support MDP2. The environment keeps its physics and camera
settings. The examples below use Newton with Newton Warp and OVPhysX with OVRTX.

Save this gear insertion example as ``gear.yaml``. It runs DROID with a zero-action
policy so you can check the recordings without starting a policy server.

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

Open ``outputs/<timestamp>/index.html`` to see task progress and camera videos. Each episode
should time out after one second. The ``gear/`` directory contains the episode records,
videos and an HDF5 dataset of actions and scene states.

Omit ``--record_camera_video`` to skip saving videos while keeping camera observations
available to the policy. Set ``environment_builder.record_trajectories`` to ``false``
to turn off trajectory recording.

Arena-built MDP2 environments can replay recorded variation samples from files
without placement data. Replaying recorded layouts is not supported yet.

**Run the DROID pick-and-place example**

The existing DROID OpenPI experiment uses OVPhysX and OVRTX to pick up a Rubik's cube
and place it in a bowl. Start the :doc:`OpenPI server <../../quickstart/running_a_real_policy/openpi>`
with the default ``pi05`` checkpoint on port 8000. In a second terminal, select MDP2 with
a single override.

.. code-block:: bash

   isaaclab -p isaaclab_arena/evaluation/experiment_runner.py \
     --experiment_config isaaclab_arena_environments/experiment_configs/droid_pnp_openpi_experiment.yaml \
     --viz none \
     --record_camera_video \
     shared.environment_builder.env_type=mdp2

After three episodes, open ``outputs/<timestamp>/index.html`` to compare lift and placement
times with all three camera views. Omit the final override to run the same experiment
with the manager-based environment.

**Episode results and tracked events**

With ``num_episodes``, Lab assigns episode IDs and records outcomes, quantities and milestone
times. With ``num_steps``, Arena captures those values before each automatic reset. Only completed
episodes appear in the report.

By default, Arena collects timestamps for repeated events and writes them to the episode record.
If you enable ``record_episode_events`` with an episode budget and a time limit, Arena reads
Lab's event history. Lab reserves 12 bytes per possible step per episode for each repeating task.

**Use a registered Isaac Lab environment**

Set ``environment.type`` to ``lab_mdp2`` and provide the Gymnasium ID. In this example,
Arena imports ``isaaclab_tasks_experimental`` to register Cartpole before loading it.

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

The registered environment defines the scene and cameras. Use
``environment_builder.env_cfg_override`` to change its settings. Arena's placement solver
requires an Arena-built scene.

The example uses Cartpole's default Newton physics. Set ``environment_builder.presets`` to
``physx`` to run it with OVPhysX. The registered task must support the selected backend.

If the task has no termination named ``success``, Arena reports the outcome as unknown
and includes any quantities the task records.
