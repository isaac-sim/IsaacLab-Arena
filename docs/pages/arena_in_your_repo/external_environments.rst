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
``src/my_package/franka_table_environment.py`` in the
:doc:`repository layout <external_installation>`. Here are its config and factory:

.. literalinclude:: ../../../isaaclab_arena_examples/external_environments/franka_table_environment.py
   :language: python
   :start-at: @dataclass

The factory also uses a custom task, embodiment and episode recorder terms from the same file;
:doc:`external_tasks_and_embodiments` explains them. Replace the task in your copy:
``SuccessAfterNStepsTask`` counts every episode that runs 50 steps as a success.

``@register_environment`` registers the factory under its ``name``, ``franka_table``, when the module is
imported. Arena's runners import your module only when your package is installed as an
:ref:`Arena plugin <arena-plugins>`. An Experiment then selects the environment by that name, as
:ref:`putting_it_all_together` shows. Arena does not declare the example in its source tree as a plugin.

The environment looks like this:

.. image:: ../../images/externally_defined_environment.png
   :width: 50%
   :alt: External environment example
   :align: center
