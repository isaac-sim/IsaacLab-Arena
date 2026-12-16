# Placing objects and the robot

Read this when laying out an environment's objects and robot with spatial relations. For reading
rejected layouts, see
[placement diagnostics](../../../docs/pages/concepts/object_placement/placement_diagnostics.rst).

Look up each relation in [relations.py](../../../isaaclab_arena/relations/relations.py). A relation
class's `name` is its YAML `kind`, and its `__init__` arguments go under `params`, except `parent`,
which is the YAML `reference`. Its `Validation:` section names the check that rejects bad
placements, and its `Restrictions:` section, where present, lists the combinations it rejects.

## A simple layout

Most table-top scenes need two relations: anchor the support, then place each object `on` it. From
the RoboLab [banana and bowl scene](../../../isaaclab_arena_environments/robolab/scenes/banana_bowl.yaml):

```yaml
relations:
- kind: is_anchor
  subject: table_oak_robolab
- kind: 'on'
  subject: bowl
  reference: table_oak_robolab
- kind: 'on'
  subject: banana
  reference: table_oak_robolab
```

Add `next_to` or `align_with` only when objects must be arranged relative to each other.

## A layout in a larger background

A scene in a larger background, such as a kitchen, also needs references to its support surfaces, a
placed robot, and objects arranged relative to each other. The KitchenBench
[banana and orange in bowl](../../../isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_g_shape_banana_and_orange_in_bowl.yaml)
environment lays them out as follows:

- **Supports:** the kitchen uses mesh collision, so it has no relations. Object references to its
  floor and back counter are the anchors instead; see [background collision](#background-collision).
- **Task objects:** the bowl sits `on` the counter, anywhere within a `position_limits_box` band
  that keeps it clear of the kitchen's built-in clutter. The banana and the orange are each aligned
  to the bowl on both axes with wide tolerances, so each lands on either side of the bowl,
  independently of the other, and all three move together along the counter.
- **Robot:** the robot stands `on` the floor, turned 90 degrees by `rotate_around_solution`, and is
  aligned with the bowl on both axes: in front of it on `y`, and level with it on `x`. It follows
  the task objects, and its tolerances vary its distance to them; see
  [robot placement](#robot-placement).

## Background collision

Give a complex background with many built-in objects, such as a kitchen with trays and utensils on
its counters, `collision_mode: mesh` so placement avoids those objects. A simple background, such as
a RoboLab table, can keep the default bounding-box mode.

A mesh-mode background cannot have relations, not even `is_anchor`; placement fails with an error
if it does. Anchor an object reference to each support prim instead, such as the countertop and
floor, found with the scene inspector, and place objects `on` those references. See
[anchors](../../../docs/pages/concepts/object_placement/relations.rst) in the relations page.

## Objects on a part of an articulated object

To put an object on a tray, shelf, pan or turntable of an articulated object, reference that link
(or a prim within the object) and place the object `on` the reference. Give the reference no
relations: it then moves with its object, whether that object is anchored or placed by relations.
From the [microwave turntable](../../../isaaclab_arena_environments/microwave_turntable/cube_on_microwave_turntable.yaml)
example:

```yaml
object_references:
- id: turntable
  parent_id: microwave
  prim_path: Microwave039_Disc001
  object_type: base
relations:
- kind: 'on'
  subject: microwave
  reference: table_oak_robolab
- kind: 'on'
  subject: cube
  reference: turntable
```

The cube is placed on the link's bounds at the object's initial joint positions, and it is not
checked for overlap with the object that encloses it. Do not anchor the reference, and do not
anchor the child at a hard-coded pose. The object must keep a fixed quarter-turn heading: no
`face_to` and no `random_yaw_init`. `on` places the child on top of the reference's bounds; target
a prim whose top is the resting surface, such as a pan's floor rather than the whole pan link.

## Robot placement

To stand a robot at a work surface, follow
[robot embodiment placement](../../../docs/pages/concepts/object_placement/solver.rst#robot-embodiment-placement).

## Reachability

Keep task objects within the robot's reach. Tasks such as `PickAndPlaceTask` mark their objects
`requires_reachability`. For a robot with a cuRobo configuration, currently DROID, the
`ik_reachable` check then rejects layouts where the arm cannot reach them. Confirm that
`ik_reachable` appears in the placement diagnostics' pass counts; if it is missing, reach was not
checked.

## Diverse layouts

Prefer relative relations (`next_to`, `align_with`, `on`) with loose tolerances over absolute
positions, and make the bounds as loose as the arrangement allows, so layouts vary as much as
possible between resets. An object varies along a relation's axis by about that relation's
`tolerance_m`. For large variation:

- Place objects that belong together relative to each other, such as the robot relative to the
  task objects, so the group moves as one, rather than pinning each to the support separately.
- Give the group's anchor a wide band along the support. Do not fit the bounds to a clear strip
  found with the scene inspector; let `no_overlap` reject layouts that hit the scene's own objects, and
  `ik_reachable` reject layouts the robot cannot reach.
- When the side does not matter, use `align_with` on both axes rather than `next_to` with a fixed
  side.

Wide bounds lower the share of candidates that pass, so the pool fills more slowly; the placement
diagnostics' per-check pass counts show which relation or check rejects them. Keep the pool settings
(`min_unique_layouts_per_env`, `max_placement_attempts`) at their defaults: every extra layout adds
solving time to each build. One exception: with `allow_best_loss_fallbacks: false`, a pool refill
that finds too few valid layouts raises `PlacementPoolFillError`. The pool refills after
`min_unique_layouts_per_env` resets, so if only a few percent of candidates pass, raise
`max_placement_attempts`, for example to 30.
