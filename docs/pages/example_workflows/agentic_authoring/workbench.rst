Author a Workbench Environment with a Coding Agent
==================================================

This workflow uses a coding agent to author and validate a workbench cleanup task.

Prerequisites
-------------

Complete the :doc:`Arena installation <../../quickstart/installation>`, then
set up either the native uv environment or the Arena Docker container:

:runtime_setup_tabs:

Install and authenticate your favourite coding agent on the host, then start it from the repository root.
In our example, we use Codex with GPT-6 Astra and high reasoning effort.

.. include:: ../../_includes/codex_setup.rst.inc

Step 1: Viewing an Existing Agent-Authored Environment
------------------------------------------------------

Run this step in the Arena runtime (uv environment or inside the Docker container).

Arena includes an agent-generated workbench scene and task:

* ``isaaclab_arena_environments/workbench_cleanup/scene_tool_bin_scope.yaml``
* ``isaaclab_arena_environments/workbench_cleanup/task_full_cleanup.yaml``

The scene contains two tools in the open top drawer, an open socket set, an
oscilloscope, and a white bin. Preview it in Kit:

.. code-block:: bash
   :caption: Arena runtime (activated uv environment or Arena Docker shell)

   python isaaclab_arena/evaluation/policy_runner.py \
     --env_spec isaaclab_arena_environments/workbench_cleanup/task_full_cleanup.yaml \
     --robot_control droid_differential_ik \
     --policy_type zero_action \
     --num_steps 1000 \
     --viz kit

You should see the workbench scene with objects and the DROID robot holding its pose. The preview
exits after 1,000 steps. This preview does not attempt the task.

Next, run the recipe with the :doc:`Object Control Runner <../../agentic_tools/object_control>`
to see a force-based demonstration of all four subtasks:

.. code-block:: bash
   :caption: Arena runtime (activated uv environment or Arena Docker shell)

   python isaaclab_arena/agentic_tools/object_control_runner.py \
     --env_spec isaaclab_arena_environments/workbench_cleanup/task_full_cleanup.yaml \
     --commands isaaclab_arena_environments/workbench_cleanup/object_control/full_cleanup.jsonl \
     --output $HOME/eval/workbench/full_cleanup_demo \
     --seed 42 \
     --placement_seed 42 \
     --visualizer kit

On success, the runner prints the following summary:

.. code-block:: text

   TASK_SUCCESS {"success": [true], "report": "/home/<user>/eval/workbench/full_cleanup_demo/validation.json"}

The recipe applies bounded forces and joint efforts to close the drawer and toolcase, place the bin on the overhead
shelf, and press the oscilloscope power button. The agentic authoring pipeline leverages this tool to validate the
object physics and checks for task success without invoking a robot policy.

.. video:: ../../../images/workbench_cleanup_assets/full_cleanup.mp4
   :width: 100%
   :alt: Force-based object control completing the workbench cleanup task
   :autoplay:
   :loop:
   :muted:
   :playsinline:
   :caption: Complete all four workbench cleanup subtasks.

Step 2: Authoring a New Workbench Environment
---------------------------------------------

Start Codex from the repository root on the host:

.. code-block:: bash
   :caption: Host terminal (repository root)

   codex --model gpt-6-astra -c 'model_reasoning_effort="high"' --yolo

.. note::

   The command above will start Codex in ``yolo`` mode, which means that the agent
   runs commands without asking for approval and outside Codex's sandbox.
   Do this at your own risk.

Enter a prompt like the one below:

.. code-block:: text
   :caption: Prompt in the host Codex session

   Set up an environment for evaluation of a workbench cleanup task at
   isaaclab_arena_environments/agent_generated/workbench_cleanup_five_tools.yaml.
   Use the simready_central workbench assets registered in
   isaaclab_arena/assets/background_library.py and
   isaaclab_arena/assets/object_library.py.

   On the tabletop of the workbench, there is a clutter of five tools, such as
   wrenches and screwdrivers, at the center. The top drawer of the workbench is
   fully open.

   Task: put the tools into the drawer one by one, then close the drawer.

   Validate task success correctly with a force-based demo script. Save the demo video.

The agent uses Arena's ``author-environment`` skill to author and validate the requested environment.
After Codex finishes (expect 10~20 minutes), it should return a successful force-based demonstration video like the one below:

.. video:: ../../../images/workbench_cleanup_assets/tools_in_drawer.mp4
   :width: 100%
   :alt: Force-based demonstration placing five tools into the top workbench drawer and closing it
   :autoplay:
   :loop:
   :muted:
   :playsinline:
   :caption: Successful five-tool drawer cleanup using bounded forces and joint efforts.

Evaluate a Policy
~~~~~~~~~~~~~~~~~

The new environment can be used to evaluate a policy straight away. Ask the
agent to evaluate the pi05 DROID checkpoint on it through a local OpenPI
server:

.. code-block:: text
   :caption: Prompt in the host Codex session

   Evaluate the pi05 DROID policy on isaaclab_arena_environments/agent_generated/workbench_cleanup_five_tools.yaml
   for 8 total episodes using 4 parallel environments.
   Record camera videos, report full-task and subtask success rates, and open
   the evaluation report in my browser when it finishes.

The ``run-experiment`` and ``serve-openpi-policy`` skills guide the agent through
writing the Experiment, starting or reusing the policy server, and checking the
results. Expect **0/8 full successes (0%)** on this original six-subtask task:
in our run, all eight episodes reached the 255-second simulation timeout.

Next, simplify the scene to a single screwdriver and evaluate a VLM policy:

.. code-block:: text
   :caption: Follow-up prompt in the host Codex session

   Simplify the scene to contain only one screwdriver. Require placing it fully
   inside the open blue drawer, then closing the drawer, as a sequential composite.
   Evaluate VLMGoalPolicy with GPT-6 Astra for 8 episodes using 8 parallel environments.
   Add to the policy prompt: grasp the thick brown handle, NOT the thin metal shaft.
   Provide object poses for the screwdriver, moving drawer body, and tabletop.
   Record camera videos and report placement, drawer closure, and full-task success.

Save the following generated environment as
``isaaclab_arena_environments/workbench_cleanup/tools_in_drawer/task.yaml``.
The drawer starts fully open. Each placement must remain fully contained, touching
the drawer and settled for 15 consecutive steps; success also requires closing
the drawer while the placement condition still holds.

.. dropdown:: Single-screwdriver environment
   :animate: fade-in

   .. code-block:: yaml

      env_name: workbench_screwdriver_in_drawer_then_close
      embodiment:
        id: droid
        registry_name: droid_abs_joint_pos
        params:
          concatenate_observation_terms: false
          initial_pose:
            position_xyz:
            - 0.78
            - 0.0
            - 0.668312669
            rotation_xyzw:
            - 0.0
            - 0.0
            - 1.0
            - 0.0
          stand_height_m: 0.668312669
          stand_footprint_xy_m:
          - 0.8
          - 0.8
          placement_bbox_stand_only: true
      background:
        id: workbench
        registry_name: simready_central_workbench
        params:
          collision_mode: mesh
      objects:
      - id: light
        registry_name: light
        params:
          hdr: aerodynamics_workshop_robolab
      - id: screwdriver_1
        registry_name: simready_central_slotted_screwdriver
        params:
          scale:
          - 0.75
          - 0.75
          - 0.75
      object_references:
      - id: tabletop
        parent_id: workbench
        prim_path: Workbench/Geometry/table_01_obj_00/table_01_mesh_00/Tabletop
        object_type: base
        params: {}
      - id: top_drawer
        parent_id: workbench
        prim_path: Workbench
        object_type: articulation
        params:
          initial_joint_positions:
            joint_drawersA_01_joint_00: 0.251816005
          openable_joint_name: joint_drawersA_01_joint_00
      - id: top_drawer_body
        parent_id: top_drawer
        prim_path: Geometry/drawersA_01_obj_01
        object_type: base
        params: {}
      relations:
      - kind: is_anchor
        subject: tabletop
      - kind: is_anchor
        subject: droid
      - kind: is_anchor
        subject: top_drawer_body
      - kind: 'on'
        subject: screwdriver_1
        reference: tabletop
        params:
          clearance_m: 0.003
          edge_margin_m: 0.04
      - kind: position_limits_box
        subject: screwdriver_1
        params:
          x_limits:
          - -0.1
          - 0.2
          y_limits:
          - -0.17
          - 0.17
      placer_params:
        random_yaw_init: true
        resolve_on_reset: true
        allow_best_loss_fallbacks: false
      env_cfg_override:
        sim:
          render_interval: 8
        viewer:
          eye:
          - 2.05
          - 1.6
          - 2.0
          lookat:
          - 0.05
          - -0.2
          - 0.8
        task_progress:
          desired_subtask_success_state:
          - true
          - true
      task:
        composition: sequential
        description: Pick up the screwdriver, place it fully inside the open blue drawer,
          then close the drawer.
        subtasks:
        - kind: ObjectInTask
          params:
            object: screwdriver_1
            target: top_drawer_body
            linear_velocity_threshold: 0.01
            angular_velocity_threshold: 0.1
            consecutive_success_steps: 15
            minimum_contained_fraction: 1.0
            episode_length_s: 45.0
        - kind: CloseDoorTask
          params:
            openable_object: top_drawer
            closedness_threshold: 0.05
            reset_openness: 1.0
            episode_length_s: 45.0
      cli_override_specs:
      - arg: robot_control
        target_node_id: droid

Save this Experiment as
``isaaclab_arena_environments/workbench_cleanup/tools_in_drawer/vlm_experiment.yaml``.
This example uses the NVIDIA internal endpoint and requires ``NV_API_KEY``.
See :doc:`VLM Agent <../../quickstart/running_a_real_policy/vlm_agent>` for endpoint
access and model selection. Images are rendered at the embodiment's camera resolution
and resized to a maximum dimension of 384 pixels before VLM inference.

.. dropdown:: VLM Experiment
   :animate: fade-in

   .. code-block:: yaml

      runs:
        tools_in_drawer:
          environment:
            type: isaaclab_arena_environments/workbench_cleanup/tools_in_drawer/task.yaml
            enable_cameras: true
            robot_control: droid_abs_ik
          environment_builder:
            num_envs: 8
            seed: 42
            placement_seed: 42
            camera_resolution_mode: EMBODIMENT_DEFAULT
            language_instruction: Pick up the screwdriver, place it fully inside the open
              blue drawer, then close the drawer. Grasp the thick brown handle, NOT the
              thin metal shaft.
          policy:
            type: isaaclab_arena_vlm_agent.vlm_agent_policy.VLMGoalPolicy
            endpoint: internal
            model: openai/openai/gpt-6-astra
            vlm_embodiment_adapter: droid
            observation_modality: image_state
            image_max_width_or_height: 384
            max_steps_per_goal: 90
            position_tolerance_m: 0.003
            rotation_tolerance_rad: 0.05
            object_poses:
            - screwdriver_1
            - top_drawer_body
            - tabletop
            system_prompt_files:
            - isaaclab_arena_environments/workbench_cleanup/prompts/screwdriver_in_drawer_then_close.txt
            max_concurrent_requests: 8
          rollout_limit:
            num_episodes: 8

The policy loads the checked-in instructions from
``isaaclab_arena_environments/workbench_cleanup/prompts/screwdriver_in_drawer_then_close.txt``.
The observation provides object-reference poses in the robot frame; the VLM generates
absolute gripper ``base_link`` goals, including the fingertip offset. The drawer's
reference pose is not a ready-made grasp or closure goal.

.. dropdown:: Handle grasp and drawer closure prompt
   :animate: fade-in

   .. literalinclude:: ../../../../isaaclab_arena_environments/workbench_cleanup/prompts/screwdriver_in_drawer_then_close.txt
      :language: text

Run from the repository root in the native Arena environment:

.. code-block:: bash

   env OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y .venv/bin/python \
     isaaclab_arena/evaluation/experiment_runner.py \
     --experiment_config isaaclab_arena_environments/workbench_cleanup/tools_in_drawer/vlm_experiment.yaml \
     --viz none --device cuda:0 --record_camera_video \
     --output_base_dir outputs/workbench_screwdriver_vlm

Our eight-environment diagnostic run was **stopped after the first two successful
episodes**, with six episodes still unfinished. Both completed episodes placed the
screwdriver and closed the drawer. Their completion times were:

.. list-table:: First two successful episodes
   :header-rows: 1

   * - Environment
     - Simulated episode duration
     - Wall time since rollout start
   * - 6
     - 12.33 seconds
     - 9.6 minutes
   * - 0
     - 20.2 seconds
     - 21.8 minutes

Both episodes started together; the wall times include VLM inference and concurrent
simulation of all eight environments, but exclude about one minute of startup.
These are partial-run results, not a completed eight-episode success-rate estimate.
Inference used GPT-6 Astra with camera images and exact object poses; these results
are not a comparison against OpenPI under identical observations.

.. figure:: ../../../images/workbench_cleanup_assets/screwdriver_close_drawer_vlm_success.gif
   :width: 100%
   :alt: External, second external, and wrist views of the VLM placing the screwdriver and closing the drawer

   Successful VLM rollout from an earlier four-environment run with the same prompt,
   at normal speed: external, second external, and wrist cameras from left to right.
   Both placement and drawer closure succeed.
