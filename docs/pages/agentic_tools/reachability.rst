Pick-and-place endpoint reachability
===================================

``isaaclab_arena/scripts/validate_reachability.py`` searches an explicit list of grasps and
destination poses for a shared grasp that is reachable at pickup and placement. It builds an Arena
environment, lets the source object settle, and uses cuRobo with a mesh collision world. Independent
triangle checks include the simulator's robot, gripper, fixed mount, and held object. The tool also
checks fingertip proximity, penetration, joint limits, and tool-frame agreement.

These checks produce endpoint evidence, not a motion plan or a physical grasp-stability proof. A
destination pose is a candidate supplied by the caller; support and task-success predicates must
be validated separately. ``not_found`` describes this finite search, not impossibility.

Runtime and invocation
----------------------

Use a ready Arena runtime with cuRobo and a CUDA GPU. Install the optional ``reachability`` extra
for ``python-fcl`` and Trimesh; for a native uv installation, use ``uv sync --extra reachability``.
In an existing Docker runtime, install ``python-fcl>=0.7.0.11,<0.8`` into its Python environment.
No policy server is required. Replace ``<arena-python>`` with the runtime launcher, for example
``docker exec --user alex --workdir /workspaces/isaaclab_arena <container> isaaclab.sh -p``.

.. code-block:: bash

   <arena-python> isaaclab_arena/scripts/validate_reachability.py \
     --env_spec isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_cup_shelf_in_cupboard_u_shaped_with_island_farmhouse2.yaml \
     --request isaaclab_arena_examples/reachability/cupboard.json \
     --output /tmp/cupboard-endpoints --num_envs 1 --device cpu --seed 42 --render_endpoints

The simulator can use CPU physics, but ``--ik_device`` defaults to ``cuda:0``. Only one environment
is supported per invocation. Placement checks are retained. Use a new or empty output directory
to prevent old images being mistaken for current evidence. Omit ``--render_endpoints`` for a
numeric report without a diagnostic camera. The tool does not modify the source environment YAML.
If the environment itself contains camera-specific overrides (as the cupboard example does), keep
``--enable_cameras`` when omitting ``--render_endpoints``.

Request format
--------------

The request is JSON. All poses contain translation in metres followed by a normalized quaternion
in **xyzw** order. ``pose_O_tool`` maps the named simulator tool body into the object's frame;
``goal_poses_W`` contains object poses in the simulation world. Gripper joint values use each
joint's units. Include mimic joints at their corresponding values; do not assume simulation and
URDF joint order agree. The implementation matches joints by name.

.. code-block:: json

   {
     "object_name": "cup",
     "tool_body": "base_link",
     "finger_pad_patterns": [
       "/left_inner_finger/.*fingertips",
       "/right_inner_finger/.*fingertips"
     ],
     "grasps": [
       {
         "name": "candidate",
         "pose_O_tool": [0.1, 0, 0.08, 0, 0, 0, 1],
         "joint_positions": {
           "finger_joint": 0.2,
           "right_outer_knuckle_joint": 0.2,
           "left_inner_finger_joint": -0.2,
           "right_inner_finger_joint": 0.2,
           "left_inner_finger_knuckle_joint": -0.2,
           "right_inner_finger_knuckle_joint": -0.2
         }
       }
     ],
     "goal_poses_W": [[5.58, -0.25, 1.45, 0, 0, 0, 1]]
   }

This schema example is illustrative, not a validated grasp. The accompanying ``cupboard.json``
contains a measured candidate. Add other object-relative poses to explore top-down, oblique, or
handle grasps; add explicit destination poses to explore a bounded destination region. There is
no automatic grasp sampler or automatic destination inference.

Optional fields and defaults are defined in ``EndpointValidationCfg``. These include settling
time and speed limits, IK tolerances and seed counts, pad contact tolerances, and per-endpoint
``camera_views`` entries with ``eye_W`` and ``target_W`` coordinates. Every pad regex must match
and pass the proximity check. Defaults permit 0.1 mm pad gaps, 1 mm pad penetration, and 0.1 mm
world penetration; values are recorded with the result.

Evidence and limitations
------------------------

``result.json`` records the request, environment hash, seed and overrides, source speeds, live
geometry inventory, rejected checks, and accepted joint configurations. ``index.html`` is a local
review of the same evidence. With rendering enabled, ``start.png`` and ``end.png`` show the actual
checked configurations without advancing physics between poses. The recorded placement layout is
written to ``placement_replay.jsonl`` when Arena supplies one.

The collision world is built from enabled collision prims under ``env_0``. Live articulation and
rigid-object poses correct stale USD transforms when Fabric is enabled. Meshes and cubes are
represented directly; other analytic shapes use conservative local boxes, recorded per collider.
Geometry beneath a collision-enabled grouping Xform is included conservatively, with a child's
explicit collision setting taking precedence.
The tool refuses dynamic colliders without an accessible live body pose. It does not silently
ignore the stand or nearby fixtures.

Independent FCL checks operate on authored collision surfaces, not PhysX's cooked collision
representation. Surface checks do not establish that an object fully enclosed inside a solid is
outside that solid. Robot self-collision uses cuRobo's robot model. Visual review and physics-based
validation remain necessary. Contact at an endpoint is not evidence of force closure or a stable
grasp, and a floating collision-free destination does not establish task completion.

An unstable source, no accepted pair, or a runtime error exits nonzero. Inspect the diagnostic
status before retrying. Technical errors must not be reported as kinematic infeasibility.
