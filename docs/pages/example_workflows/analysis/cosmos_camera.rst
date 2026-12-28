Compare Native and Cosmos Camera Observations
=============================================

Set ``environment_builder.cameras.cosmos`` in a manager-based Run to generate one camera's RGB
from rendered depth. The observation key and image size stay the same. Omit ``cosmos`` for
native rendering. The other cameras keep their rendered RGB in both Runs.

This example uses DROID and pi0.5. The policy reads the external and wrist views. The first Run
records object placements and external-camera offsets. The second replays them and uses a fixed
appearance prompt for the external view. Both disable arm reset noise because the recording
omits joint offsets. Two short episodes per Run check the connection and resets.
Use a task-appropriate timeout and more episodes to measure policy performance.

Set up the services
-------------------

Start the :doc:`OpenPI server <../../quickstart/running_a_real_policy/openpi>` for pi0.5.
In a separate environment, follow `Serve Cosmos
<https://github.com/isaac-sim/isaaclab_demos/blob/4209cb75368cfa664c22771e7a95204ea1a5fb9c/packages/cosmos_transfer/README.md#serve-cosmos>`_
to start the Sim-Transfer server. Use the same revision of Isaac Lab Demos for the client
and server. Only Runs using Cosmos need the two client packages.

From the Arena repository root, make the client packages available in the Arena runtime.

.. code-block:: bash

   git clone https://github.com/isaac-sim/isaaclab_demos.git ../isaaclab_demos
   git -C ../isaaclab_demos checkout 4209cb75368cfa664c22771e7a95204ea1a5fb9c
   packages="$PWD/../isaaclab_demos/packages"
   export PYTHONPATH="$packages/cosmos_transfer/src:$packages/neural_bridge/src${PYTHONPATH:+:$PYTHONPATH}"
   echo "A robot arm above a maple table with a colorful puzzle cube and a bowl, in a studio with diffuse daylight." > studio.txt

The default Linux endpoint uses a Unix socket. Both processes must see the same socket and
run as the same user. For another address, set ``cosmos.endpoint`` to the server's endpoint.
TCP requires the neural bridge's mutual TLS setup.

Run the comparison
------------------

Save this as ``camera.yaml`` in the Arena repository root.

.. code-block:: yaml

   shared:
     environment:
       type: pick_and_place_maple_table
       embodiment: droid_abs_joint_pos
       enable_cameras: true
       episode_length_s: 2.0
     environment_builder:
       language_instruction: Pick up the Rubik's cube and place it in the bowl.
       env_cfg_override:
         events:
           randomize_franka_joint_state:
             params: {std: 0.0}
     policy:
       type: isaaclab_arena_openpi.policy.pi0_remote_policy.Pi0RemotePolicy
       remote_host: 127.0.0.1
       policy_variant: pi05
       openpi_embodiment_adapter: droid
     variations:
       droid_abs_joint_pos.camera_extrinsics_external_camera.enabled: true
     rollout_limit: {num_episodes: 2}

   runs:
     native: {}
     studio:
       environment_builder:
         recorded_variation_samples_path: outputs/camera/native/episode_results_rebuild0.jsonl
         cameras:
           cosmos:
             camera: external_camera
             prompt_file: studio.txt

Run both conditions in order. Start with an empty output directory. If you change it, update
``recorded_variation_samples_path`` to point to the native Run's episode file there.

.. code-block:: bash

   isaaclab -p isaaclab_arena/evaluation/experiment_runner.py --viz none \
     --experiment_config camera.yaml --experiment_output_directory outputs/camera \
     --record_camera_video

Compare the external-camera recordings and check the replayed offsets in each Run's
``episode_results_rebuild0.jsonl``. See :doc:`recorded_variations` for details.

Measure sensitivity to camera position
--------------------------------------

For a policy evaluation, increase the shared episode duration to allow the task to finish
and collect enough episodes for at least five successes in each Run. Use a fresh output
directory and update the replay path to match. For example, if the output is
``outputs/evaluation``, compare the two Runs with

.. code-block:: bash

   isaaclab -p -m isaaclab_arena.analysis.sensitivity.generate_report \
     --experiment_output_directory outputs/evaluation --runs native studio

Compare the success counts at the same camera offsets. Each curve is relative to its own
Run's success rate. See :ref:`sensitivity-comparing-runs`. With only fixed prompts and no
continuous variation, compare the success rates in the runner's table.

For prompt labels and sweeps, see
`Compare Cosmos Prompts under Recorded Conditions <https://github.com/isaac-sim/IsaacLab-Arena/pull/1964>`_.
With that variation installed, the fixed file above records ``studio`` in each generated
episode. To sweep several files, omit ``prompt_file`` and supply them through
``droid_abs_joint_pos.cosmos_prompt`` under ``variations``.

Camera requirements
-------------------

* Choose a synchronous RGB-only camera with an uncalibrated pinhole lens and no tensor processors.
  Set ``near`` and ``far`` under ``cosmos`` to map scene depth to white and black
  (defaults 0.1 and 2.0 metres, respectively).
* ``prompt_file`` names one text or JSON file relative to the working directory or by
  absolute path. The builder checks the file before scene creation. Omit it for depth alone.
* Arena uses the final episode duration and camera update period to size the frame budget.
  Reset within that duration. Cosmos generates the initial frame, then holds the last image
  between updates every four captures. Independent resets across parallel environments
  require a compiled Cosmos server.
