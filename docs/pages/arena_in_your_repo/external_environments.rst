Defining Environments in Your Repository
========================================

You can define an environment in your own package and run it with Arena's runners, without
changing Arena. Like a built-in environment, it has two classes:

* A config dataclass that subclasses ``ArenaEnvironmentCfg``. Its fields are the values a user can
  set. Each environment needs its own config class.
* A factory class that subclasses ``ArenaEnvironmentFactory[YourCfg]``, sets a unique ``name``,
  and builds the environment in ``build(cfg)``.

The example ``isaaclab_arena_examples/external_environments/franka_table_environment.py`` places one object on a
table. Copy it into your package, for example as ``my_package/my_package/franka_table_environment.py`` in the
layout from :doc:`external_installation`. Here are its config and factory:

.. literalinclude:: ../../../isaaclab_arena_examples/external_environments/franka_table_environment.py
   :language: python
   :start-at: @dataclass

When the module is imported, ``@register_environment`` registers the factory under its ``name``,
``franka_table``.

The factory also uses a custom task, embodiment and episode recorder terms from the same file;
:doc:`external_tasks_and_embodiments` explains them. Replace the task in your copy:
``SuccessAfterNStepsTask`` counts every episode that runs 50 steps as a success.

.. _arena-plugins:

Registering Your Package as an Arena Plugin
-------------------------------------------

A registration decorator runs only when its module is imported, and Arena's runners and tools,
such as ``experiment_runner.py``, do not import your package. Without a plugin, an Experiment
cannot select ``franka_table``, and an environment YAML that names ``franka_ik_soft`` fails with
``Unknown asset registry_name``.

To make your components available to every Arena runner and tool, declare the modules that
register them as entry points in the ``isaaclab_arena.plugins`` group of your package's
``pyproject.toml``:

.. code-block:: toml

   [project.entry-points."isaaclab_arena.plugins"]
   my_package = "my_package.franka_table_environment"

Then install the package with ``install_package.sh``, as :doc:`external_installation` shows, so
that its entry points are recorded. Install it again whenever you change them. Putting a source
folder on ``PYTHONPATH`` makes its modules importable, but it records no entry points, so Arena
does not load them.

Arena loads every installed plugin the first time it looks up a registered component, after
its own components. An entry point names either a module, which Arena imports, or a
``module:function``, which Arena imports and calls with no arguments.

* Plugins can load before Isaac Sim starts, so a plugin module must import without a running
  simulation app, as Arena's own asset modules do.
* If a plugin registers a name that is already taken, the first registration is kept and a
  warning is printed.
* Every Arena process loads every installed plugin. A plugin that fails to load stops Arena with
  an error that names the plugin. Fix or uninstall its package.

Running the Environment
-----------------------

Once your package is installed, select the environment by its name in a Run and set its config
fields next to it. This command runs one Run, named ``franka_table``, with a zero-action policy:

.. code-block:: bash

   python isaaclab_arena/evaluation/experiment_runner.py \
     runs.franka_table.environment.type=franka_table \
     runs.franka_table.environment.object=tomato_soup_can \
     runs.franka_table.policy.type=zero_action \
     runs.franka_table.rollout_limit.num_steps=50

You can write the same Run in an Experiment YAML file; see :doc:`../concepts/concept_arena_experiments`.

Trying the Example in the Arena Source Tree
-------------------------------------------

Arena does not declare the example as a plugin. To run it without copying it, install a package
that declares only the entry point. Create a folder, for example ``/tmp/franka_table_example``, with
this ``pyproject.toml``:

.. code-block:: toml

   [build-system]
   requires = ["setuptools"]
   build-backend = "setuptools.build_meta"

   [project]
   name = "franka-table-example"
   version = "0.1.0"

   [project.entry-points."isaaclab_arena.plugins"]
   franka_table_example = "isaaclab_arena_examples.external_environments.franka_table_environment"

   [tool.setuptools]
   # The package has no code of its own. The entry point names the example in Arena.
   packages = []

From the root of the Arena repository, install the package, then run the example. ``--viz kit``
opens a viewer:

.. code-block:: bash

   docker/external_project/install_package.sh --editable /tmp/franka_table_example
   python isaaclab_arena/evaluation/experiment_runner.py \
     --viz kit \
     runs.franka_table.environment.type=franka_table \
     runs.franka_table.environment.object=tomato_soup_can \
     runs.franka_table.policy.type=zero_action \
     runs.franka_table.rollout_limit.num_steps=50

The environment looks like this:

.. image:: ../../images/externally_defined_environment.png
   :width: 50%
   :alt: External environment example
   :align: center

Uninstall the package when you are done. Otherwise every Arena process keeps loading the example,
and a copy of it in your own package would register the same names.

.. code-block:: bash

   uv pip uninstall franka-table-example
