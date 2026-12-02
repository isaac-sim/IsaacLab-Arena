Your Own Tasks and Embodiments
==============================

The :doc:`previous page <external_environments>` showed how to define an
environment in your repository, external to the Isaac Lab - Arena source tree.
Typical users will also want to define their own tasks and embodiments.
This page describes how that is done, in an external repo. The code comes from
``isaaclab_arena_examples/external_environments/advanced.py``. Copy the file into your package, for
example as ``my_package/isaaclab_arena_environments/my_environment_with_task.py``.

Defining a Custom Task
----------------------

A custom task is defined by subclassing ``TaskBase`` and implementing the required methods.
The excerpt below shows a task that succeeds after a fixed number of steps.
``get_termination_cfg()`` declares its success criteria, failure conditions, and time limit.
This task can be passed to the ``ArenaEnvBuilder`` to create an environment
(see :ref:`putting_it_all_together` below for an example).

.. literalinclude:: ../../../isaaclab_arena_examples/external_environments/advanced.py
   :language: python
   :pyobject: SuccessAfterNStepsTask

Defining a Custom Embodiment
----------------------------

Custom embodiments are defined by subclassing ``EmbodimentBase`` and implementing
the required methods.
In this example, we keep things simple by subclassing an existing embodiment
(``FrankaIKEmbodiment``) and overriding some joint PD gains to produce a more compliant
arm:

.. literalinclude:: ../../../isaaclab_arena_examples/external_environments/advanced.py
   :language: python
   :pyobject: SoftFrankaIKEmbodiment

The ``@register_asset`` decorator registers the class with the
``AssetRegistry`` under its ``registry_name``, ``"franka_ik_soft"``, so it can be fetched
the same way as any built-in embodiment (see :ref:`putting_it_all_together` below for an example).

.. _recording-per-episode-values:

Recording a Custom Value per Episode
------------------------------------

The example also records two values for each episode through ``episode_recorder_terms``, shown below. It
defines ``record_object_final_height``, a function for a value read when the episode ends, and uses Arena's
``ObjectPeakSpeed``, a class derived from ``EpisodeRecorderTerm`` for a value that builds up during the
episode. Each episode's line in the episode results holds the values under the terms' names, for example
``"object_final_height": 0.12, "object_peak_speed": 0.83``.

.. _putting_it_all_together:

Putting It All Together
-----------------------

Here we create an example environment, like in :doc:`external_environments`. This time it passes
the custom task, the custom embodiment, and the two episode recorder terms to ``IsaacLabArenaEnvironment``.

.. literalinclude:: ../../../isaaclab_arena_examples/external_environments/advanced.py
   :language: python
   :start-at: @dataclass

To run it, pass the factory class to ``--external_environment_class_path``, followed by the
environment name and its flags. For example, with a zero-action policy:

.. code-block:: bash

   python isaaclab_arena/evaluation/policy_runner.py \
     --policy_type zero_action \
     --num_episodes 1 \
     --external_environment_class_path my_package.isaaclab_arena_environments.my_environment_with_task.ExternalFrankaTableWithTaskEnvironment \
     franka_table_with_task \
     --object tomato_soup_can

Importing the module also registers the custom embodiment, because ``@register_asset`` runs on
import.

.. note::

    The example is not a built-in environment, so it also runs through
    ``--external_environment_class_path`` from the Arena source tree:

    .. code-block:: bash

        python isaaclab_arena/evaluation/policy_runner.py \
          --viz kit \
          --policy_type zero_action \
          --num_episodes 1 \
          --external_environment_class_path isaaclab_arena_examples.external_environments.advanced.ExternalFrankaTableWithTaskEnvironment \
          franka_table_with_task \
          --object tomato_soup_can

.. _arena-plugins:

Registering Your Package as an Arena Plugin
-------------------------------------------

To make your custom components available to every Arena runner and tool, declare the modules that
register them as entry points in the ``isaaclab_arena.plugins`` group of your package's
``pyproject.toml``:

.. code-block:: toml

   [project.entry-points."isaaclab_arena.plugins"]
   my_package_task = "my_package.isaaclab_arena_environments.my_environment_with_task"

After editing ``pyproject.toml``, reinstall your package (for example, with
``uv pip install --editable my_package``) so that its entry points are recorded. A directory that
is only on ``PYTHONPATH`` has no package metadata, so it cannot declare plugins.

Registration decorators such as ``@register_asset`` run only when their module is imported. Arena's
runners and tools (``experiment_runner.py``, ``policy_runner.py``, ``environment_runner.py``, and
the review GUI) never import your package on their own. Without a plugin, an environment YAML naming
``franka_ik_soft`` fails with ``Unknown asset registry_name``, and an Experiment cannot select an
environment that your package registers.

Arena loads every installed plugin once per process, the first time it looks up a registered
component, such as an asset, task, relation, policy, or environment. It loads plugins in entry-point
name order after its own built-in components. Each entry point must name either a module, which
Arena imports, or a ``module:function``, which Arena imports and calls with no arguments. Anything
else is rejected.

Keep these rules in mind when writing a plugin:

* Plugins can load before Isaac Sim starts, so a plugin module must import without a running
  simulation app, just like Arena's own asset modules.
* If a plugin registers a name that is already taken, Arena keeps the first registration and prints
  a warning.
* If a plugin fails to load, Arena stops with an error whose note names the plugin. To fix this,
  repair or uninstall the broken package.
