Your Own Tasks and Embodiments
==============================

The :doc:`previous page <external_environments>` showed how to define an
environment in your repository, external to the Isaac Lab - Arena source tree.
Typical users will also want to define their own tasks and embodiments.
This page describes how that is done, in an external repo.

Defining a Custom Task
----------------------

A custom task is defined by subclassing ``TaskBase`` and implementing the required methods.
The excerpt below shows a task that succeeds after a fixed number of steps.
``get_termination_cfg()`` declares its success criteria, failure conditions, and time limit.
This task can be passed to the ``ArenaEnvBuilder`` to create an environment
(see :ref:`putting_it_all_together` below for an example).

.. code-block:: python

   # my_package/isaaclab_arena_environments/my_environment_with_task.py

   class SuccessAfterNStepsTask(TaskBase):
       """Minimal task: the episode succeeds after a fixed number of steps."""

       def __init__(self, num_steps_for_success: int = 50, episode_length_s: float = 10.0):
           super().__init__(
               episode_length_s=episode_length_s,
               task_description=f"Succeed after {num_steps_for_success} steps",
           )
           self.num_steps_for_success = num_steps_for_success

       def get_termination_cfg(self) -> TaskTerminationCfg:
           return TaskTerminationCfg(
               success=[
                   CompletionCriteria(name="wait", predicate_sequence=[self.has_reached_step_count]),
               ],
               timeout_s=self.episode_length_s,
           )

       def has_reached_step_count(self, env):
           return env.episode_length_buf >= self.num_steps_for_success

       def get_metrics(self) -> list[MetricBase]:
           return [SuccessRateMetric()]

Imports and the required ``get_scene_cfg()``, ``get_events_cfg()``, and ``get_mimic_env_cfg()``
methods are omitted here. See the
`complete example <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_examples/external_environments/advanced.py>`_
for their definitions.

To name the task as a subtask ``kind`` in an environment YAML, decorate the class with
``@register_task``, which adds it to the ``TaskRegistry`` under its class name, and install your
package as an :ref:`Arena plugin <arena-plugins>`. The YAML passes its task ``description`` to the
constructor as ``task_description``, so the task must also accept that argument.

Defining a Custom Embodiment
----------------------------

Custom embodiments are defined by subclassing ``EmbodimentBase`` and implementing
the required methods.
In this example, we keep things simple by subclassing an existing embodiment
(``FrankaIKEmbodiment``) and overriding some joint PD gains to produce a more compliant
arm:

.. code-block:: python

   # my_package/isaaclab_arena_environments/my_environment_with_task.py


   @register_asset
   class SoftFrankaIKEmbodiment(FrankaIKEmbodiment):
       """Franka IK embodiment with halved joint PD gains."""

       registry_name = "franka_ik_soft"

       def __init__(self, **kwargs):
           super().__init__(**kwargs)
           for actuator_name in ("panda_shoulder", "panda_forearm"):
               actuator = self.scene_config.robot.actuators[actuator_name]
               actuator.stiffness = 200.0
               actuator.damping = 40.0

The ``@register_asset`` decorator registers the class with the
``AssetRegistry`` under its ``registry_name``, ``"franka_ik_soft"``, so it can be fetched
the same way as any built-in embodiment (see :ref:`putting_it_all_together` below for an example).

.. _arena-plugins:

Registering Your Package as an Arena Plugin
-------------------------------------------

To make your custom components available to every Arena runner and tool, declare the modules that
register them as entry points in the ``isaaclab_arena.plugins`` group of your package's
``pyproject.toml``:

.. code-block:: toml

   [project.entry-points."isaaclab_arena.plugins"]
   my_package_task = "my_package.isaaclab_arena_environments.my_environment_with_task"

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

Here we create an example environment, like in :doc:`external_environments`, but this time
that composes the custom task and custom embodiment.

.. code-block:: python

   # my_package/isaaclab_arena_environments/my_environment_with_task.py

   class ExternalFrankaTableWithTaskEnvironment(ExampleEnvironmentBase):

       name: str = "franka_table_with_task"

       def get_env(self, args_cli: argparse.Namespace):
           from isaaclab_arena.assets.object_reference import ObjectReference
           from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
           from isaaclab_arena.relations.relations import IsAnchor, On
           from isaaclab_arena.scene.scene import Scene

           background = self.asset_registry.get_asset_by_name("maple_table_robolab")()
           light = self.asset_registry.get_asset_by_name("light")()
           pick_up_object = self.asset_registry.get_asset_by_name(args_cli.object)()
           embodiment = self.asset_registry.get_asset_by_name("franka_ik_soft")()

           table_reference = ObjectReference(
               name="table",
               prim_path="{ENV_REGEX_NS}/maple_table_robolab/table",
               parent_asset=background,
           )
           table_reference.add_relation(IsAnchor())
           pick_up_object.add_relation(On(table_reference))

           scene = Scene(assets=[background, table_reference, pick_up_object, light])

           task = SuccessAfterNStepsTask(
               num_steps_for_success=50,
               episode_length_s=10.0,
           )

           return IsaacLabArenaEnvironment(
               name=self.name,
               embodiment=embodiment,
               scene=scene,
               task=task,
           )

       @staticmethod
       def add_cli_args(parser: argparse.ArgumentParser) -> None:
           parser.add_argument("--object", type=str, default="cracker_box")

External environments can be used in Isaac Lab - Arena workflows by using a particular
CLI syntax. For example, a zero-action policy can be run with an
externally-defined environment like this:

.. code-block:: bash

   python isaaclab_arena/evaluation/policy_runner.py \
     --policy_type zero_action \
     --num_episodes 1 \
     --external_environment_class_path my_package.isaaclab_arena_environments.my_environment:ExternalFrankaTableWithTaskEnvironment \
     franka_table_with_task \
     --object tomato_soup_can

So the flag ``external_environment_class_path`` is used to specify the (fully qualified) path to the
external environment module and class. The environment name is then specified as the
first non flag argument to the policy runner, and any additional arguments are passed to the
environment's ``add_cli_args()`` method.

.. note::

    The environment above is actually located in ``isaaclab_arena_examples/external_environments/advanced.py``.
    So this environment is located in the Isaac Lab - Arena source-tree, but isn't included
    in the built in environments, so must be called through the external environment syntax.
    This is done to demonstrate how this would be done in an external codebase.

    The environment can be run with:

    .. code-block:: bash

        python isaaclab_arena/evaluation/policy_runner.py \
          --viz kit \
          --policy_type zero_action \
          --num_episodes 1 \
          --external_environment_class_path isaaclab_arena_examples.external_environments.advanced:ExternalFrankaTableWithTaskEnvironment \
          franka_table_with_task \
          --object tomato_soup_can
