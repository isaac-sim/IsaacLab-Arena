Object and Robot Placement
==========================

Motivation
----------

Placement determines the initial poses of objects and, when configured, the
robot embodiment in an Arena environment. For a fixed environment, you can set
every pose manually. This becomes brittle when the selected assets or their
dimensions change.

Suppose you want a microwave on a table with a cracker box next to it. Manual
placement requires looking up the table height, measuring both objects, and
chaining those dimensions into world coordinates:

.. code-block:: python

   # Table surface: z = 0.42 m.
   # Microwave: 0.50 m wide and 0.30 m tall.
   # Cracker box: 0.064 m wide and 0.212 m tall.
   clearance_m = 0.01

   microwave_z = 0.42 + 0.30 / 2 + clearance_m
   microwave.set_initial_pose(Pose(position_xyz=(0.0, 0.0, microwave_z)))

   cracker_box_x = 0.50 / 2 + clearance_m + 0.064 / 2
   cracker_box_z = 0.42 + 0.212 / 2 + clearance_m
   cracker_box.set_initial_pose(
       Pose(position_xyz=(cracker_box_x, 0.0, cracker_box_z))
   )

If the table height or either object's dimensions change, every dependent
coordinate must be recalculated. Relation-based placement instead describes
the intended arrangement:

.. code-block:: python

   from isaaclab_arena.relations.relations import IsAnchor, NextTo, On, Side

   table.add_relation(IsAnchor())
   microwave.add_relation(On(table))
   cracker_box.add_relation(On(table))
   cracker_box.add_relation(
       NextTo(microwave, side=Side.POSITIVE_X, distance_m=0.01)
   )

``ArenaEnvBuilder`` collects these relations and prepares candidate layouts
during environment compilation. It applies selected layouts when environments
are created and reset.

.. figure:: ../../images/relations_highlevel.png
   :width: 100%
   :alt: High-level visualization of spatial relations between objects on a table
   :align: center

   Spatial relations describe the intended layout. Arena optimizes poses
   against the relations and collision constraints together.

When to Use Placement Relations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use fixed poses when an Arena environment has one known layout. Use placement
relations for assets whose poses should be computed automatically, especially
when you need:

- layouts that adapt to different assets or asset dimensions;
- diverse but reproducible layouts across environments and resets;
- collision-aware placement among placed assets and fixed geometry;
- a shared layout description across parallel environments; or
- geometric relation checks and optional physics stability testing.

See
`pick_and_place_maple_table_environment.py <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/pick_and_place_maple_table_environment.py>`_
for a complete Python environment definition.

System Overview
---------------

Arena turns one environment definition into layouts for environment creation
and resets. The builder collects assets, spatial relations, and placement
settings; the solver generates candidate layouts; validators evaluate them;
and the placer stores ranked layouts for each environment. Objects and
supported robot embodiments use the same pipeline.

Anchors and passive obstacles remain fixed: anchors serve as relation
references, while passive obstacles contribute collision geometry. The solver
computes poses for placed objects, objects selected from object sets, and
supported robot embodiments. Across parallel environments, object identity can
be homogeneous or heterogeneous.

.. figure:: ../../images/placement_pipeline.png
   :width: 100%
   :alt: Placement pipeline from an Arena environment definition through
      solving, validation, per-environment pools, environment creation, and
      reset.
   :align: center

Use this table as a reading map:

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Topic
     - What it explains
     - Read
   * - Environment compilation
     - How ``ArenaEnvBuilder`` turns an Arena environment definition into an
       Isaac Lab environment configuration
     - :doc:`environment/env_builder`
   * - Spatial relations and anchors
     - How to mark fixed references and describe intended positions and
       orientations
     - :doc:`object_placement/relations`
   * - Collision handling and passive obstacles
     - How overlap is checked among placed assets and fixed geometry using
       bounding boxes or meshes
     - :doc:`object_placement/collision_handling`
   * - Placement solver and robot embodiments
     - How candidate poses are generated, including random yaw initialization
       and robot embodiment placement
     - :doc:`object_placement/solver`
   * - Placement validation
     - How build-time geometric and reachability checks evaluate candidates,
       and how in-simulation physics checks evaluate stored layouts
     - :doc:`object_placement/validation`
   * - Offline pose recording and replay
     - How to filter solved layouts with physics, save their final poses, and
       reuse them in interactive or policy runs
     - :doc:`offline_placement/recording`
   * - Clutter layouts
     - How to use the shared recorder for layouts on a table or inside a container
     - :doc:`offline_placement/clutter`
   * - Pooled placement and reset
     - How ranked layouts are stored, assigned to environments, reproduced, and
       refreshed on reset
     - :doc:`object_placement/pooled_placement`
   * - Placement diagnostics
     - Why candidate layouts were rejected, where to read it, and what to change
     - :doc:`object_placement/placement_diagnostics`
   * - Homogeneous and heterogeneous objects
     - How the same or different registered objects are represented and placed
       across parallel environments
     - :doc:`object_placement/homogeneous_and_heterogeneous_placement`
   * - Placement success benchmark
     - How to measure placement success across the RoboLab and KitchenBench
       environments
     - :doc:`object_placement/placement_success_benchmark`

Try It Out
----------

.. _placement-viewer-display:

Run a quick placement example from the repository root. The
``pick_and_place_maple_table`` environment already contains a Rubik's cube and
a bowl. The Experiment below adds three registered objects, each with an
``On(table_reference)`` relation. The solver computes a collision-aware pose
for each one.

.. literalinclude:: ../../../isaaclab_arena_environments/experiment_configs/concepts/maple_table_additional_objects_experiment.yaml
   :language: yaml
   :start-after: SPDX-License-Identifier: Apache-2.0

.. note::

   Commands using ``--viz newton`` require an available graphical display. In a
   remote or container session, configure display forwarding and set
   ``DISPLAY`` to the active X display, for example ``export DISPLAY=:1``.

Run the Experiment with:

.. code-block:: bash

   python isaaclab_arena/evaluation/experiment_runner.py \
     --viz newton \
     --experiment_config isaaclab_arena_environments/experiment_configs/concepts/maple_table_additional_objects_experiment.yaml

.. figure:: ../../images/adaptive_object_placement.gif
   :width: 100%
   :alt: Relation-based placement adapting as objects are added
   :align: center

   Each run adds registered objects with different dimensions. The solver
   recomputes a collision-aware layout without manual pose changes.

Replace the names in ``additional_table_objects`` with other registered
objects to see placement adapt to different dimensions and footprints. You can
do this from the command line without editing the YAML:

.. code-block:: bash

   python isaaclab_arena/evaluation/experiment_runner.py \
     --viz newton \
     --experiment_config isaaclab_arena_environments/experiment_configs/concepts/maple_table_additional_objects_experiment.yaml \
     "runs.additional_objects.environment.additional_table_objects=[sugar_box,mustard_bottle,power_drill]"

.. toctree::
   :hidden:
   :maxdepth: 1

   object_placement/relations
   offline_placement/recording
   object_placement/collision_handling
   object_placement/solver
   object_placement/validation
   object_placement/pooled_placement
   object_placement/placement_diagnostics
   object_placement/homogeneous_and_heterogeneous_placement
   object_placement/placement_success_benchmark
