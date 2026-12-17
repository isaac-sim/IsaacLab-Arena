Pooled Placement
================

``ArenaEnvBuilder`` maintains one logical pool of solved layouts, partitioned
by environment. Users describe the intended arrangement, and the builder
generates, stores, and applies the layouts.

How the Pool Is Built
---------------------

``PooledObjectPlacer`` builds the pool in four stages:

1. **Generation:** :doc:`the placement solver <./solver>` produces candidate
   layouts.
2. **Build-time filtering:** inexpensive validators check every candidate;
   those that pass all required inexpensive checks then undergo expensive
   candidate validation.
3. **Ranking:** candidates are ordered by required-check failures,
   optional-check failures, and then solver loss.
4. **Storage:** each selected layout enters the pool partition for its
   environment.

Arena processes candidates for multiple environments together. Users do not
need to place each environment separately.

.. figure:: ../../../images/pooled_placement_flow.png
   :width: 100%
   :alt: Placement relations are optimized in batches into a solution pool
      partitioned across parallel Isaac Lab environments.
   :align: center

   The diagram shows the logical solution pool. Arena keeps its layouts
   partitioned by environment, and each reset draws from the corresponding
   partition.

.. note::

   Arena prefers layouts that pass every required check. If the final refill
   batch leaves an environment without enough valid layouts, the default
   ``allow_best_loss_fallbacks=True`` allows Arena to fill its remaining slots
   with the batch's highest-ranked candidates that failed at least one required
   check. Arena reports when it uses this fallback. Set the option to ``False``
   to fail placement instead.

Layouts and Object Identity
---------------------------

- A **layout** specifies the positions and orientations of placed entities.
  Layouts can differ across environments and resets.
- **Object identity** is the registered object selected for a placeable asset.
  A ``RigidObjectSet`` allows this selection to differ between environments.

Persistence and Geometry-Aware Solving
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Arena selects object identities once for each environment. It solves and checks
every candidate layout using the selected objects' dimensions and configured
collision representation.

Examples
~~~~~~~~

- When every environment contains the same objects, their identities stay
  fixed while their positions and orientations can differ.
- When a ``RigidObjectSet`` is used, each environment can receive a different
  registered object. Arena solves and checks its layouts using the geometry of
  that selected object.

Layout Behavior Across Resets
-----------------------------

The builder prepares ranked layouts for each environment. By default, each
reset uses the next queued layout from that environment's pool. This allows
layouts to change without solving on every reset, although uniqueness is not
guaranteed. If the pool is empty, Arena generates more layouts during the
reset.

Set ``ObjectPlacerParams.resolve_on_reset=False`` to reuse the layout assigned
during environment creation. In an Experiment Run, the equivalent is
``environment_builder.resolve_on_reset: false``. The Environment Runner accepts
``--no-resolve_on_reset``. Keep the default to change layouts across episodes.

Diagnosing Placement
--------------------

Each fill of the pool, at creation or during a reset that finds a partition
empty, records how its candidates did and why the checks rejected them. Arena
prints a summary after each batch. See :doc:`./placement_diagnostics` for what
is recorded, where to read it, and how to act on it.

Reproducibility
---------------

Set ``placement_seed`` when placement must be reproducible. Given the same
Arena environment definition, placement seed, and environment count, Arena
reproduces layout generation and random object-set assignment.

For example, this Experiment locks both seeds:

.. literalinclude:: ../../../../isaaclab_arena_environments/experiment_configs/concepts/maple_table_seeds_experiment.yaml
   :language: yaml
   :start-after: SPDX-License-Identifier: Apache-2.0

Run it from the repository root:

.. code-block:: bash

   python isaaclab_arena/evaluation/experiment_runner.py \
     --experiment_config isaaclab_arena_environments/experiment_configs/concepts/maple_table_seeds_experiment.yaml

``environment_builder.seed`` controls general simulation randomness, while
``environment_builder.placement_seed`` controls placement-specific randomness.

Recommended Workflow and Configuration
--------------------------------------

Standard Configuration
~~~~~~~~~~~~~~~~~~~~~~

Start with the defaults. Most users only need to:

1. Use ``RigidObjectSet`` when a role should contain different objects across
   environments.
2. Set ``placement_seed`` if results must be reproducible.
3. Decide whether to reuse or change layouts on reset.
4. Choose a collision representation only when bounding boxes are too
   conservative. See :doc:`./collision_handling`.

Advanced Tuning
~~~~~~~~~~~~~~~

Solver iteration counts, optimizer settings, pool sizes, and debugging options
are advanced tuning controls. Change them only after identifying a specific
placement failure or performance problem.

See
`ObjectPlacerParams <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/packages/isaaclab_arena_relations/isaaclab_arena_relations/object_placer_params.py>`_
and
`RelationSolverParams <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/packages/isaaclab_arena_relations/isaaclab_arena_relations/relation_solver_params.py>`_
for placer and solver configuration fields. Relation-specific parameters are
defined in `relations.py <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/packages/isaaclab_arena_relations/isaaclab_arena_relations/relations.py>`_.

Next Steps
----------

Continue to :doc:`./homogeneous_and_heterogeneous_placement` for implementation
details, visual examples, and runnable commands showing the same or different
objects across parallel environments.
