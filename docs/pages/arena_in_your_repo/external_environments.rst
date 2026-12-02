Defining Environments in Your Repository
========================================

You can define an environment in your own package and run it with Arena's runners, without
changing Arena. Like a built-in environment, it has two classes:

* A config dataclass that subclasses ``ArenaEnvironmentCfg``. Its fields are the values a user can
  set. Each environment needs its own config class.
* A factory class that subclasses ``ArenaEnvironmentFactory[YourCfg]``, sets a unique ``name``,
  and builds the environment in ``build(cfg)``.

The example ``isaaclab_arena_examples/external_environments/franka_table_environment.py`` places one object on a
table. Copy it into your package, for example as
``my_package/isaaclab_arena_environments/franka_table_environment.py``. Here are its config and factory:

.. literalinclude:: ../../../isaaclab_arena_examples/external_environments/franka_table_environment.py
   :language: python
   :start-at: @dataclass

The factory also uses a custom task, embodiment and episode recorder terms from the same file;
:doc:`external_tasks_and_embodiments` explains them. Replace the task in your copy:
``SuccessAfterNStepsTask`` counts every episode that runs 50 steps as a success.

``@register_environment`` registers the factory under its ``name``, ``franka_table``, when the module
is imported. To have Arena import it, install your package as an :ref:`Arena plugin <arena-plugins>`.
Every runner and Experiment then finds the environment by its name, and the config fields set its
values. For example, to run it with a zero-action policy, without an Experiment file:

.. code-block:: bash

   python isaaclab_arena/evaluation/experiment_runner.py \
     runs.franka_table.environment.type=franka_table \
     runs.franka_table.environment.object=tomato_soup_can \
     runs.franka_table.policy.type=zero_action \
     runs.franka_table.rollout_limit.num_steps=50

The environment looks like this:

.. image:: ../../images/externally_defined_environment.png
   :width: 50%
   :alt: External environment example
   :align: center
