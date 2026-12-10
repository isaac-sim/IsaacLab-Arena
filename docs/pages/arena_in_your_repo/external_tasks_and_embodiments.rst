Your Own Tasks and Embodiments
==============================

The environment on the :doc:`previous page <external_environments>` uses its own task, embodiment and
episode recorder terms. This page explains them. All three are defined in the same file,
``isaaclab_arena_examples/external_environments/franka_table_environment.py``.

Defining a Custom Task
----------------------

To define a task, subclass ``TaskBase`` and implement its required methods. The example task counts
every episode that runs a fixed number of steps as a success, so it only shows how a task is defined.
``get_termination_cfg()`` sets its success check and its time limit. The factory passes the task to
``IsaacLabArenaEnvironment``, as :ref:`putting_it_all_together` shows.

.. literalinclude:: ../../../isaaclab_arena_examples/external_environments/franka_table_environment.py
   :language: python
   :pyobject: SuccessAfterNStepsTask

When the module is imported, ``@register_task`` adds the class to the ``TaskRegistry`` under its class
name. An environment YAML can then name it as a subtask ``kind``, as :ref:`external-environment-yaml`
shows. The YAML passes its task ``description`` to the constructor as ``task_description``, so a task
used from YAML must accept that argument.

Defining a Custom Embodiment
----------------------------

To define an embodiment, subclass ``EmbodimentBase`` and implement its required methods. The example
keeps it simple: it subclasses ``FrankaIKEmbodiment`` and halves the joint PD gains, which makes the
arm more compliant:

.. literalinclude:: ../../../isaaclab_arena_examples/external_environments/franka_table_environment.py
   :language: python
   :pyobject: SoftFrankaIKEmbodiment

When the module is imported, ``@register_asset`` adds the class to the ``AssetRegistry`` under its
``registry_name``, ``"franka_ik_soft"``. The factory then gets it by that name, like any built-in
embodiment.

.. _recording-per-episode-values:

Recording a Custom Value per Episode
------------------------------------

The example records two values for each episode with two episode recorder terms. The factory passes them
to ``IsaacLabArenaEnvironment`` as ``episode_recorder_terms``, as :ref:`putting_it_all_together` shows:

* ``object_final_height`` uses the function ``record_object_final_height``, which reads the object's
  height when the episode ends.
* ``object_peak_speed`` uses Arena's ``ObjectPeakSpeed``, an ``EpisodeRecorderTerm`` class for a value
  that builds up during the episode.

.. literalinclude:: ../../../isaaclab_arena_examples/external_environments/franka_table_environment.py
   :language: python
   :pyobject: record_object_final_height

Each episode's line in the episode results holds both values under these names, for example
``"object_final_height": 0.12, "object_peak_speed": 0.83``.

.. _arena-plugins:

Registering Your Package as an Arena Plugin
-------------------------------------------

To make your custom components available to every Arena runner and tool, declare the modules that
register them as entry points in the ``isaaclab_arena.plugins`` group of your package's
``pyproject.toml``. This is the entry-point table from the
:ref:`complete pyproject.toml <external-package-pyproject>`:

.. code-block:: toml

   [project.entry-points."isaaclab_arena.plugins"]
   my_package_franka_table = "my_package.franka_table_environment"

Declare the entry points before you install the package with ``install_package.sh``, as shown in
:doc:`external_installation`. Arena reads plugins from the metadata that the install writes, so
putting your source folder on ``PYTHONPATH`` is not enough. If you change the entry points later,
rebuild the image.

Registration decorators such as ``@register_asset`` run only when their module is imported. Arena's
runners and tools (``experiment_runner.py``, ``policy_runner.py``, ``environment_runner.py``, and
the review GUI) never import your package on their own. Without a plugin, an environment YAML naming
``franka_ik_soft`` fails with ``Unknown asset registry_name``, and an Experiment cannot select an
environment that your package registers.

Arena loads every installed plugin once per process, the first time it looks up a registered
component, such as an asset, task, relation, policy, or environment. It imports the plugin modules
in entry-point name order, after its own built-in components. Each entry point must name a module;
an entry point that names a function or another module attribute is rejected.

Keep these rules in mind when writing a plugin:

* Plugins can load before Isaac Sim starts, so a plugin module must import without a running
  simulation app, just like Arena's own asset modules.
* If a plugin registers a name that is already taken, Arena keeps the first registration and prints
  a warning.
* If a plugin fails to load, Arena stops with an error whose note names the plugin. To fix this,
  repair or uninstall the broken package.

.. _putting_it_all_together:

Putting It All Together
-----------------------

The factory's ``build(cfg)`` gets the embodiment by its name, ``"franka_ik_soft"``, and ends by passing
the task and the two episode recorder terms to ``IsaacLabArenaEnvironment``:

.. literalinclude:: ../../../isaaclab_arena_examples/external_environments/franka_table_environment.py
   :language: python
   :start-at: task = SuccessAfterNStepsTask(
   :dedent: 8

``@register_environment`` registers the factory under its ``name``, ``franka_table``. With your
package installed as a plugin, an Experiment selects the environment by that name, and the config
fields set its values. For example, to run it with a zero-action policy, without an Experiment file:

.. code-block:: bash

   uv run isaaclab arena evaluate \
     runs.franka_table.environment.type=franka_table \
     runs.franka_table.environment.object=tomato_soup_can \
     runs.franka_table.policy.type=zero_action \
     runs.franka_table.rollout_limit.num_steps=50

Selecting the Environment from Isaac Lab
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To expose the same environment as an Isaac Lab task, add a separate entry point to your package's
``pyproject.toml``.

.. code-block:: toml

   [project.entry-points."isaaclab.tasks"]
   my_package_franka_table = "my_package.isaaclab_task_registration"

Register the environment's task name in ``my_package/isaaclab_task_registration.py``.

.. code-block:: python

   from isaaclab_arena.environments.isaaclab_interop import register_lab_task_placeholder

   register_lab_task_placeholder("franka_table")

Use the same name as the factory's ``name`` attribute. Isaac Lab imports this module before starting
Kit, so keep it and the package initializers it runs free of simulation-dependent imports.
When you select the task, Arena's callback loads the factory through the existing
``isaaclab_arena.plugins`` entry point and builds the environment.

Reinstall the package to pick up the new entry point. Then run teleoperation with Isaac Lab's
default keyboard controls.

.. code-block:: bash

   uv run isaaclab teleop run \
     --task franka_table \
     --object tomato_soup_can \
     --device cpu \
     --viz kit

.. _external-environment-yaml:

The Same Environment in YAML
----------------------------

An environment YAML names the plugin's components like built-in ones. This YAML,
``isaaclab_arena_examples/external_environments/franka_table.yaml``, describes the same scene and
task. It has no episode recorder terms, because they have no YAML form:

.. literalinclude:: ../../../isaaclab_arena_examples/external_environments/franka_table.yaml
   :language: yaml
   :start-at: env_name:

``cli_override_specs`` declares an ``object`` value that replaces the object's ``registry_name``,
like the ``object`` field of the Python config. To run the YAML, copy it to
``src/my_package/franka_table.yaml``. Then :ref:`rebuild the image <external-rebuild-image>`. An
Experiment selects the YAML by its path. Give the full path in the image, because a relative path
starts from the working directory, ``/opt/arena``:

.. code-block:: bash

   uv run isaaclab arena evaluate \
     runs.franka_table_yaml.environment.type=/workspace/my_project/src/my_package/franka_table.yaml \
     runs.franka_table_yaml.environment.object=tomato_soup_can \
     runs.franka_table_yaml.policy.type=zero_action \
     runs.franka_table_yaml.rollout_limit.num_steps=50
