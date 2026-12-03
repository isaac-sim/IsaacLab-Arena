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

When the module is imported, ``@register_task`` adds the class to the ``TaskRegistry`` under its
class name, ``SuccessAfterNStepsTask``. An environment YAML names a task by that name.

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

Arena imports the module through your package's :ref:`Arena plugin <arena-plugins>` entry point,
which registers the environment, the task and the embodiment together.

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

.. _putting_it_all_together:

Putting It All Together
-----------------------

The factory's ``build(cfg)`` gets the embodiment by its name, ``"franka_ik_soft"``, and ends by passing
the task and the two episode recorder terms to ``IsaacLabArenaEnvironment``:

.. literalinclude:: ../../../isaaclab_arena_examples/external_environments/franka_table_environment.py
   :language: python
   :start-at: task = SuccessAfterNStepsTask(
   :dedent: 8

Run it as shown on the :doc:`previous page <external_environments>`.
