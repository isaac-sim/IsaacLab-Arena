Your Own Tasks and Embodiments
==============================

The environment on the :doc:`previous page <external_environments>` uses its own task, embodiment and
episode recorder terms. They are defined in the same file,
``isaaclab_arena_examples/external_environments/franka_table.py``, and this page explains them.

Defining a Custom Task
----------------------

A custom task is defined by subclassing ``TaskBase`` and implementing the required methods.
The excerpt below shows a task that succeeds after a fixed number of steps.
``get_termination_cfg()`` declares its success criteria, failure conditions, and time limit.
This task can be passed to the ``ArenaEnvBuilder`` to create an environment
(see :ref:`putting_it_all_together` below for an example).

.. literalinclude:: ../../../isaaclab_arena_examples/external_environments/franka_table.py
   :language: python
   :pyobject: SuccessAfterNStepsTask

Defining a Custom Embodiment
----------------------------

Custom embodiments are defined by subclassing ``EmbodimentBase`` and implementing
the required methods.
In this example, we keep things simple by subclassing an existing embodiment
(``FrankaIKEmbodiment``) and overriding some joint PD gains to produce a more compliant
arm:

.. literalinclude:: ../../../isaaclab_arena_examples/external_environments/franka_table.py
   :language: python
   :pyobject: SoftFrankaIKEmbodiment

The ``@register_asset`` decorator registers the class with the
``AssetRegistry`` under its ``registry_name``, ``"franka_ik_soft"``, so it can be fetched
the same way as any built-in embodiment. Importing the module registers it, because ``@register_asset``
runs on import.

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

The factory's ``build(cfg)`` fetches the embodiment under ``"franka_ik_soft"`` and ends by passing the
task and the two episode recorder terms to ``IsaacLabArenaEnvironment``:

.. literalinclude:: ../../../isaaclab_arena_examples/external_environments/franka_table.py
   :language: python
   :start-at: task = SuccessAfterNStepsTask(
   :dedent: 8

Run it as shown on the :doc:`previous page <external_environments>`.
