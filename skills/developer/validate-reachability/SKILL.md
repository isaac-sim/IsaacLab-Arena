---
name: validate-reachability
description: Find and render cuRobo pickup and placement configurations for an Arena pick-and-place environment using supplied grasp and destination candidates, live collision meshes, and fingertip checks. Use for endpoint feasibility questions, not trajectory planning or policy evaluation.
---

# Validate pick-and-place reachability

Use the repository's [endpoint validator](../../../isaaclab_arena/scripts/validate_reachability.py).
Read [the request schema and example](../../../docs/pages/agentic_tools/reachability.rst) when preparing inputs.
Select a ready runtime with [arena-runtime](../../user/arena-runtime/SKILL.md); cuRobo requires a CUDA GPU even if
simulation uses CPU physics. The runtime also needs the `reachability` extra (`python-fcl` for triangle checks).

## Prepare a bounded search

Inspect the environment, object scale and orientation, robot family, and openable fixture state. Use an existing
environment definition; do not silently move the robot, change the task, or disable placement checks to get a pass.
The solver reuses the registered cuRobo robot description. Its tool frame is calibrated against the simulator body
named in the request, and all supplied locked gripper joints must exist in both models.

Create a JSON request with:

- The scene's rigid object key and the robot tool body name.
- A finite list of object-relative tool poses (`pose_O_tool`, xyz/xyzw) and the corresponding locked gripper joint
  positions. Use the same grasp at pickup and placement. Consider front/handle, oblique, and top-down grasps as
  geometry permits; a top-down failure does not establish that the task is impossible.
- Regexes for the collision meshes of each required fingertip pad. These must match real pad meshes, not the entire
  finger or palm. Every pad must be close to the object, and deeper pad penetration or other robot/object contact
  rejects the candidate.
- Destination **object** poses in simulation world coordinates (`goal_poses_W`). Verify they belong to the intended
  destination. A collision-free floating object is not proof of support or task completion.

The tool searches these candidates; it does not discover arbitrary grasps automatically. The cupboard example is
an input candidate from the geometric-task investigation, not an unconditional success fixture. Its absolute goal
coordinates apply only to that kitchen. Adapt candidates for the current object and layout and rerun all checks.

## Run and inspect

Use the runtime's interpreter in place of `<arena-python>`:

```bash
<arena-python> isaaclab_arena/scripts/validate_reachability.py \
  --env_spec isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_cup_shelf_in_cupboard_u_shaped_with_island_farmhouse2.yaml \
  --request isaaclab_arena_examples/reachability/cupboard.json \
  --output /tmp/cupboard-endpoints --device cpu --num_envs 1 --seed 42 --render_endpoints
```

Choose a new output directory. No policy server or interactive Python server is needed. Rendering is optional;
when requested, inspect `start.png` and `end.png` as well as `index.html` and `result.json`. Use `camera_views` in the
request to expose an occluded grasp, then rerun in a new directory. Keep the images paired with the checked joint
positions and environment hash; do not substitute a prettier unvalidated configuration.

The process exits nonzero for an unstable source or no accepted pair. Read `attempts` to distinguish IK failure,
joint limits, mesh collisions, missing fingertip contact, and tool-frame error. Do not weaken thresholds to hide a
failure. A bounded unsuccessful search means **not found**, not **kinematically impossible**. Preserve the rejected
evidence when trying another explicit candidate set. `placement_replay.jsonl` records the sampled layout for use
with Arena's recorded-placement configuration; it does not bypass physical settling in this tool.

## Report the evidence precisely

State the environment and request, sampled layout, grasp, joint configurations, and paths to the report/images.
An accepted pair checks cuRobo joint/self-collision constraints, full robot and fixed-mount collision surfaces,
held-object collision surfaces, fingertip proximity/penetration, and simulator tool-pose agreement at two poses.
Analytic non-box colliders are conservatively boxed and listed in the report. These are authored collision surfaces,
not PhysX's cooked convex decomposition; surface tests alone do not detect every solid-containment case.

Do not claim a continuous collision-free motion, a physically stable grasp, supported placement, or policy success.
Use [author-environment](../author-environment/SKILL.md) for placement-pool and Object Control Runner checks, and
[run-experiment](../../user/run-experiment/SKILL.md) for policy evaluation when requested.
