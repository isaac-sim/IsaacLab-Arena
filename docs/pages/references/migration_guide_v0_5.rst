Migrating from v0.4 to v0.5
===========================

This guide lists the changes to Arena's public interfaces after ``v0.4.0``.
For new features, see the :doc:`release notes <release_notes>`.


Python environment API
----------------------

Breaking changes
^^^^^^^^^^^^^^^^

Lightwheel USD sources
~~~~~~~~~~~~~~~~~~~~~~

``LightwheelUsdSource`` was split by asset kind. Use ``LightwheelObjectUsdSource(...)`` for objects and
``LightwheelFloorplanUsdSource(...)`` for floorplans.

``LightwheelObjectUsdSource`` requires a ``file_name`` that pins one specific asset, so the same file is
returned every time. ``registry_name`` is an optional category filter.

A Lightwheel asset found in the SDK cache (``~/.cache/lightwheel_sdk``) is used without calling the
Lightwheel servers.


Command line
------------

Breaking changes
^^^^^^^^^^^^^^^^

External environments
~~~~~~~~~~~~~~~~~~~~~

``--external_environment_class_path`` was removed. Install the package that defines the environment
as an :ref:`Arena plugin <arena-plugins>` instead, and select the environment by its name, like a
built-in one. The factory must register itself with ``@register_environment``:

.. code-block:: toml

   [project.entry-points."isaaclab_arena.plugins"]
   my_package_franka_table = "my_package.isaaclab_arena_environments.franka_table_environment"

.. code-block:: bash

   # Before
   python isaaclab_arena/evaluation/policy_runner.py --policy_type zero_action \
     --external_environment_class_path my_package.isaaclab_arena_environments.franka_table_environment.ExternalFrankaTableEnvironment \
     franka_table --object tomato_soup_can

   # After
   python isaaclab_arena/evaluation/policy_runner.py --policy_type zero_action \
     franka_table --object tomato_soup_can

Isaac Lab scripts that pass ``--task`` to Arena's registration callback drop the flag the same way.
Arena reads plugins from installed package metadata, so a module that is only on ``PYTHONPATH``
must now be installed as a package.
