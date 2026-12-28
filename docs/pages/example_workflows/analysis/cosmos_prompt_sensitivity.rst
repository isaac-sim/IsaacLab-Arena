Compare Cosmos Prompts under Recorded Conditions
================================================

How does a change in appearance affect a policy at different camera positions? This
Experiment runs pi0.5 on DROID's Maple table task. The ``native`` Run records object
placements and external-camera offsets. The ``daylight`` and ``warm`` Runs replay those
conditions with different prompts. Cosmos generates the external view from rendered
depth. The wrist camera keeps its rendered RGB throughout.

Set up the camera and prompts
-----------------------------

This example requires the built-in Cosmos camera from
`PR #1972 <https://github.com/isaac-sim/IsaacLab-Arena/pull/1972>`_.
Follow the `camera setup guide
<https://github.com/isaac-sim/IsaacLab-Arena/blob/cf1011d9268a1b1b97a1eae9439d56c55a86b791/docs/pages/example_workflows/analysis/cosmos_camera.rst#set-up-the-services>`_
to start OpenPI and Cosmos and make the client packages available in the Arena runtime.

Setting ``environment_builder.cameras.cosmos`` makes ``cosmos_prompt`` available on the
embodiment. Enable the variation and supply ``prompt_files`` under ``variations``.
Leave the camera's fixed ``prompt_file`` unset for a sweep. For one fixed file, the
camera automatically records its label as a single choice.

For a custom camera, attach ``CosmosPromptVariation(client_cfg)`` to the embodiment
and use that same client configuration to build the camera in ``env_cfg_callback``.

From the Arena repository root, create one text file per prompt. Structured JSON
captions also work. Each file needs a unique name without its extension.

.. code-block:: bash

   echo "A robot arm, a puzzle cube and a bowl on a maple table in daylight." > daylight.txt
   echo "A robot arm, a puzzle cube and a bowl on a maple table in warm lamplight." > warm.txt

Run the paired comparison
-------------------------

Save the following Experiment as ``prompt_comparison.yaml``. One environment and the
same seed keep the Cosmos episode sequence aligned across the two prompt Runs.
The recording omits arm-joint reset noise, so all three Runs disable it.
Policy server sampling can still vary.

.. code-block:: yaml

   shared:
     environment:
       type: pick_and_place_maple_table
       embodiment: droid_abs_joint_pos
       enable_cameras: true
       episode_length_s: 20.0
     environment_builder:
       num_envs: 1
       seed: 42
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
     rollout_limit: {num_episodes: 32}

   runs:
     native: {}
     daylight:
       environment_builder:
         recorded_variation_samples_path: outputs/prompt_comparison/native/episode_results_rebuild0.jsonl
         cameras:
           cosmos: {camera: external_camera}
       variations:
         droid_abs_joint_pos.cosmos_prompt.enabled: true
         droid_abs_joint_pos.cosmos_prompt.prompt_files: [daylight.txt]
     warm:
       environment_builder:
         recorded_variation_samples_path: outputs/prompt_comparison/native/episode_results_rebuild0.jsonl
         cameras:
           cosmos: {camera: external_camera}
       variations:
         droid_abs_joint_pos.cosmos_prompt.enabled: true
         droid_abs_joint_pos.cosmos_prompt.prompt_files: [warm.txt]

Run the Experiment in order with a fresh output directory. If you change its path,
update both ``recorded_variation_samples_path`` entries too.

.. code-block:: bash

   isaaclab -p isaaclab_arena/evaluation/experiment_runner.py --viz none \
     --experiment_config prompt_comparison.yaml \
     --experiment_output_directory outputs/prompt_comparison

Each prompt Run records the file stem as ``droid_abs_joint_pos.cosmos_prompt`` in
each episode's ``variations``. Match ``replay_source_record_index`` to the corresponding
row in the native file. The native recording has no prompt, so each Run selects its
own. Replaying a prompt Run's recording restores its label and requires a matching
prompt file. Keep the Experiment Definition and copies of the original files with
the results because the label alone cannot restore edited text.

For a sweep within one Run, list several files and set ``num_rebuilds`` on the Run.
Each build uses one prompt across all environments. The labels cycle in file order
unless you supply ``sampler_cfg.choices``. Each rebuild also increments the seed,
which is why the paired comparison uses separate Runs.

Compare the results
-------------------

Use the runner's Run table for native and generated success rates and its per-value
table for prompt labels. For prompts alone, these tables give the comparison.
The sensitivity report also needs a continuous factor such as camera offset and at
least five successful episodes in every Run for the default success analysis.

.. code-block:: bash

   isaaclab -p -m isaaclab_arena.analysis.sensitivity.generate_report \
     --experiment_output_directory outputs/prompt_comparison \
     --runs native daylight warm

The report drops each Run's constant prompt and compares the Runs on the replayed
camera offsets. Compare the successes out of the episodes in each third of the
offset range. Each curve is relative to its own Run's success rate. See
:ref:`sensitivity-comparing-runs` for how to interpret the counts and curves.
