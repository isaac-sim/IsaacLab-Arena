Compare Cosmos Prompts under Recorded Conditions
================================================

Cosmos Transfer generates a camera's image from the rendered depth and a text prompt, so the
prompt sets what the policy sees through that camera. ``CosmosPromptVariation`` makes the prompt an
Arena variation:

* each build of a Run takes the next prompt file, and every environment of the build uses it;
* every episode row records the prompt's label, the file name without its extension;
* the experiment runner's per-value table reports each label's episodes, successes and success rate.

Rebuilds of one Run take the prompts in turn, but each rebuild also runs with another seed, so
seeded draws, such as DROID's arm-joint reset offset, change with the prompt. To compare prompts
under the same conditions, record
the other conditions once, then evaluate each prompt in its own Run that replays the recording.
A Run without Cosmos that replays the same recording gives the rendered baseline:

.. list-table::
   :header-rows: 1
   :widths: 20 25 15 40

   * - Run
     - Prompt file
     - Seed
     - Placement and other variations
   * - ``native``
     - None, Cosmos off
     - 42
     - Recording A
   * - ``prompt_default``
     - ``default.json``
     - 42
     - Recording A
   * - ``prompt_green_apple``
     - ``green_apple.json``
     - 42
     - Recording A
   * - ``prompt_red_plate``
     - ``red_plate.json``
     - 42
     - Recording A

The workflow needs a Python environment whose camera runs Cosmos Transfer, and a running Cosmos
service. Arena does not import Cosmos and has no such environment built in. The next section shows
the parts to add to your own.


Connect the Prompt to the Cosmos Camera
---------------------------------------

The variation sets the prompt file on the camera's Cosmos client configuration, any object with
``prompt`` and ``prompt_files`` attributes. Create that configuration once in the environment
factory and attach the variation to the embodiment. Build the Cosmos camera in the environment's
``env_cfg_callback``, which Arena calls after build-time variations, so the camera receives this
build's prompt file. Add a ``cosmos`` field to the environment's configuration, so the native Run
can keep the rendered camera. The snippet uses the names of Isaac Lab's proposed Cosmos Transfer
camera integration:

.. code-block:: python

   # The recording does not hold DROID's arm-joint reset offset, so start every episode at the configured pose.
   embodiment.arm_joint_reset_noise_std = 0.0
   cosmos_client_cfg = CosmosTransferClientCfg()
   embodiment.add_variation(CosmosPromptVariation(cosmos_client_cfg))

   def add_cosmos_camera(env_cfg):
       camera = env_cfg.scene.external_camera
       # Cosmos sizes each episode's frame budget from the episode length and capture rate.
       cosmos_client_cfg.max_episode_frames = episode_frame_budget(env_cfg, camera.update_period)[2]
       env_cfg.scene.external_camera = cosmos_camera(camera, cosmos_client_cfg)
       return env_cfg

   env_cfg_callback = add_cosmos_camera if cfg.cosmos else None
   return IsaacLabArenaEnvironment(..., embodiment=embodiment, env_cfg_callback=env_cfg_callback)

The Cosmos client reads ``prompt_files`` in place of ``prompt``, so the variation sets
``prompt_files`` to the selected file and clears ``prompt``. The variation checks that every
listed prompt file exists when the Run first builds its environment.

Arena applies ``env_cfg_override`` after the callback, so set the episode length and control rate
in the environment, not with ``env_cfg_override``. The frame budget would not follow the override,
and the Cosmos service rejects frames beyond the budget.


Record the Other Conditions
---------------------------

Run the environment once with the conditions to hold fixed enabled, for example the placement and an
offset of the Cosmos camera. Keep the prompt variation disabled: a recorded prompt would be replayed in every
prompt Run. For a Run named ``record_conditions`` and
``--experiment_output_directory outputs/prompt_comparison/record``, the episode rows, with their
placement and variation values, are written to
``outputs/prompt_comparison/record/record_conditions/episode_results_rebuild0.jsonl``. See
:doc:`Run an Evaluation with Recorded Variations <recorded_variations>` for the recording workflow.


Evaluate Each Prompt under the Recording
----------------------------------------

Each prompt Run replays the recording, enables the same variations, and adds the prompt variation
with one prompt file. The recording holds no prompt, so each Run applies its own. The native Run
replays the same recording with Cosmos and the prompt variation off. The ``shared`` values apply to
every Run:

.. code-block:: yaml

   shared:
     environment:
       type: cosmos_pick_and_place  # Your environment, with the parts of the snippet above.
       enable_cameras: true
       cosmos: true
     environment_builder:
       num_envs: 1
       recorded_variation_samples_path: outputs/prompt_comparison/record/record_conditions/episode_results_rebuild0.jsonl
       language_instruction: Pick up the apple and place it on the plate.
     policy:
       # pi0.5 reads the external camera, so its actions depend on the prompt.
       type: isaaclab_arena_openpi.policy.pi0_remote_policy.Pi0RemotePolicy
       policy_variant: pi05
       policy_device: cuda:0
       remote_host: 127.0.0.1
       remote_port: 8000
       openpi_embodiment_adapter: droid
     variations:
       droid_abs_joint_pos.camera_extrinsics_external_camera.enabled: true
       droid_abs_joint_pos.cosmos_prompt.enabled: true

   runs:
     native:
       environment:
         cosmos: false
       variations:
         droid_abs_joint_pos.cosmos_prompt.enabled: false
     prompt_default:
       variations:
         droid_abs_joint_pos.cosmos_prompt.prompt_files: [prompts/default.json]
     prompt_green_apple:
       variations:
         droid_abs_joint_pos.cosmos_prompt.prompt_files: [prompts/green_apple.json]
     prompt_red_plate:
       variations:
         droid_abs_joint_pos.cosmos_prompt.prompt_files: [prompts/red_plate.json]

The pi0.5 policy needs a running OpenPI server; to start one, see
:doc:`OpenPI <../../quickstart/running_a_real_policy/openpi>`.

Without an episode limit, each Run replays every recorded row once. Keep the rest of the Runs the
same:

* Use one environment. The Cosmos camera seeds each episode from its environment and episode count,
  so with one environment the same episode gets the same Cosmos seed in every Run. With several,
  which environment plays a recorded row follows episode outcomes, which differ between prompts.
* Keep the default seed in every Run.
* Keep the arm-joint reset noise at zero, as in the snippet.

Randomness outside Arena, such as a policy server's sampling, is not held fixed.

Episode rows record the label, not the prompt text, and Arena keeps no copy of the prompt files.
After the Runs, copy the Experiment Definition and every prompt file next to the results, and make
the copies read-only. A prompt file edited later keeps its label, and the git commit recorded with
the results does not pin it: prompt files can sit outside the checkout or be uncommitted. Relative
prompt file paths are read from the directory the experiment runner starts in. The prompts stay in
files because text in the ``variations`` block passes through Hydra
overrides, which change line breaks, non-ASCII characters and ``${...}`` in it.


Read the Result
---------------

After the Runs, the experiment runner prints one row per Run and label:

.. code-block:: text

   | Run | Variation | Value | Episodes | Successes | Unknown | Success Rate |

The native Run has no prompt, so it has no row in this table. Its success rate is in the table of
Runs that the runner prints just before.

Each replayed episode row carries ``replay_source_record_index``, so the episode results of two
Runs can be matched row by row.

To see whether a prompt changes how much the camera offset matters, pass the Runs to the
sensitivity report. For ``--experiment_output_directory outputs/prompt_comparison/evaluate``:

.. code-block:: bash

   python -m isaaclab_arena.analysis.sensitivity.generate_report \
     --experiment_output_directory outputs/prompt_comparison/evaluate \
     --runs native prompt_default prompt_green_apple prompt_red_plate

Each Run holds one prompt, so the report drops the prompt as a constant factor and compares the
Runs on the replayed camera offset. Compare the success counts it prints for each Run in each third
of the offset range, not the steepness of the curves: each curve is relative to its own Run's
success rate. See :ref:`sensitivity-comparing-runs` for why.

The report stops unless every Run has at least five successful episodes. It also needs at least one
continuous factor, so read a comparison of prompts alone from the runner's tables.

With depth control, the image of the Cosmos camera does not depend on the scene's lighting. Other
cameras of the embodiment are still rendered, so lighting variations still change what they show.
