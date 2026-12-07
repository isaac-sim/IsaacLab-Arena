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

Next, simplify the task and evaluate again:

.. code-block:: text
   :caption: Follow-up prompt in the host Codex session

   Simplify isaaclab_arena_environments/agent_generated/workbench_cleanup_five_tools.yaml
   task to only require placing either screwdriver inside the open blue drawer. Keep the scene unchanged.

   Evaluate the simplified task with the same OpenPI pi05 DROID policy for
   8 total episodes using 4 parallel environments.
   Record camera videos, report full-task and subtask success rates, and open
   the evaluation report in my browser when it finishes.

An example of the generated simplified environment and its OpenPI Experiment
is shown below. The Experiment points to the generated environment file used in
the prompts above.

.. dropdown:: Simplified environment from our run
   :animate: fade-in

   .. code-block:: yaml

      env_name: workbench_cleanup_five_tools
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
      - id: wrench_1
        registry_name: simready_central_small_wrench
        params:
          scale:
          - 0.75
          - 0.75
          - 0.75
      - id: screwdriver_1
        registry_name: simready_central_slotted_screwdriver
        params:
          scale:
          - 0.75
          - 0.75
          - 0.75
      - id: wrench_2
        registry_name: simready_central_small_wrench
        params:
          scale:
          - 0.75
          - 0.75
          - 0.75
      - id: screwdriver_2
        registry_name: simready_central_slotted_screwdriver
        params:
          scale:
          - 0.75
          - 0.75
          - 0.75
      - id: wrench_3
        registry_name: simready_central_small_wrench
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
        subject: wrench_1
        reference: tabletop
        params:
          clearance_m: 0.003
          edge_margin_m: 0.04
      - kind: position_limits_box
        subject: wrench_1
        params:
          x_limits:
          - -0.1
          - 0.2
          y_limits:
          - -0.17
          - 0.17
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
      - kind: 'on'
        subject: wrench_2
        reference: tabletop
        params:
          clearance_m: 0.003
          edge_margin_m: 0.04
      - kind: position_limits_box
        subject: wrench_2
        params:
          x_limits:
          - -0.1
          - 0.2
          y_limits:
          - -0.17
          - 0.17
      - kind: 'on'
        subject: screwdriver_2
        reference: tabletop
        params:
          clearance_m: 0.003
          edge_margin_m: 0.04
      - kind: position_limits_box
        subject: screwdriver_2
        params:
          x_limits:
          - -0.1
          - 0.2
          y_limits:
          - -0.17
          - 0.17
      - kind: 'on'
        subject: wrench_3
        reference: tabletop
        params:
          clearance_m: 0.003
          edge_margin_m: 0.04
      - kind: position_limits_box
        subject: wrench_3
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
        composition: parallel
        description: Pick up either screwdriver and place it fully inside the open blue drawer.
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
        - kind: ObjectInTask
          params:
            object: screwdriver_2
            target: top_drawer_body
            linear_velocity_threshold: 0.01
            angular_velocity_threshold: 0.1
            consecutive_success_steps: 15
            minimum_contained_fraction: 1.0
            episode_length_s: 45.0
        params:
          minimum_successful_subtasks: 1
      cli_override_specs:
      - arg: robot_control
        target_node_id: droid

.. dropdown:: Experiment for the simplified environment
   :animate: fade-in

   .. code-block:: yaml

      runs:
        tools_in_drawer:
          environment:
            type: isaaclab_arena_environments/agent_generated/workbench_cleanup_five_tools.yaml
            enable_cameras: true
            robot_control: droid_abs_joint_pos
          environment_builder:
            num_envs: 4
            seed: 42
            placement_seed: 42
            camera_resolution_mode: POLICY_DEFAULT
          policy:
            type: isaaclab_arena_openpi.policy.pi0_remote_policy.Pi0RemotePolicy
            policy_variant: pi05
            policy_device: cuda:0
            remote_host: 127.0.0.1
            remote_port: 8000
            openpi_embodiment_adapter: droid
          rollout_limit:
            num_episodes: 8

For the simplified task, our example achieved **3/8 successes (37.5%)**.

.. figure:: ../../../images/workbench_cleanup_assets/either_screwdriver_openpi_success.gif
   :width: 100%
   :alt: External, second external, and wrist camera views of OpenPI placing a screwdriver in the open blue drawer

   Successful OpenPI rollout at normal speed, shown from the external camera,
   second external camera, and wrist camera (left to right). Screwdriver 1
   completes its contact-and-settling check after 20.3 simulated seconds.

See :doc:`OpenPI <../../quickstart/running_a_real_policy/openpi>` for running
the policy server and Experiment Runner yourself.
