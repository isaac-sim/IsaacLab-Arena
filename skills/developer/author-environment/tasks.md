# Tasks in environment graph YAML

Read this when choosing or composing the `task` block of an environment graph YAML. For the full
design, see [composite tasks](../../../docs/pages/concepts/task/concept_composite_tasks_design.rst)
and [progress tracking](../../../docs/pages/concepts/task/concept_progress_tracking_design.rst).

## Choose a task

`kind` is a registered task class name, and `params` are its constructor arguments, with assets
given by their node ids. Check the constructor in `isaaclab_arena/tasks/` for the parameters.

- `PickAndPlaceTask`: move `pick_up_object` into or onto `destination_location`. Most RoboLab tasks
  use it, such as [banana in bowl](../../../isaaclab_arena_environments/robolab/tasks/banana_in_bowl.yaml).
  Its objects are marked `requires_reachability`, so for a robot with a cuRobo configuration, such
  as DROID, placement only keeps layouts where the robot can reach them.
- `OpenDoorTask`, `CloseDoorTask`: open or close an articulated door, such as a fridge or cabinet.
- `PressButtonTask`, `TurnKnobTask`: operate an articulated control.
- `NoTask`: a scene without success criteria.

Search `isaaclab_arena/tasks/` for others, such as sorting, lifting or placing upright, before
writing a new task.

## Compose several subtasks

`composition` combines the subtasks:

- `atomic`: exactly one subtask.
- `parallel`: the subtasks may finish in any order, as in
  [apple and yogurt in bowl](../../../isaaclab_arena_environments/robolab/tasks/apple_and_yogurt_in_bowl.yaml).
- `sequential`: the subtasks must finish in the listed order, as in
  [banana then Rubik's cube](../../../isaaclab_arena_environments/robolab/tasks/banana_then_rubiks_cube.yaml).

For parallel or sequential composition, put additional `CompositeTaskBase` constructor arguments in
`task.params`. The converter forwards this mapping to the constructor, which validates the options;
new constructor arguments need no graph schema changes. For example:

```yaml
task:
  composition: parallel
  description: Place either object in the bin.
  params:
    minimum_successful_subtasks: 1
    desired_subtask_success_state: [true, true]
    episode_length_s: 120
  subtasks:
    # Atomic task definitions, each with its own kind and params.
```

Keep `composition`, `description`, and `subtasks` outside `params`. For atomic composition, put all
constructor arguments in the single subtask's `params` instead of the root `task.params`.

By default a subtask stays complete once it succeeds, even if its object later leaves the
destination. For example, with "put the banana and the orange in their bowls", knocking the banana
out while placing the orange would still count as success. To require every subtask's condition
to hold when the task ends, set the final state in the environment configuration override, one
entry per subtask in `subtasks` order:

```yaml
env_cfg_override:
  task_progress:
    desired_subtask_success_state: [true, true]
```

`true` requires the subtask to have completed and its condition to hold now, `false` requires it
to have completed and its condition to be false now, and `null` leaves it out of the success
check.
