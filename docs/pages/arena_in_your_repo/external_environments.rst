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

The factory also uses a custom task, a custom embodiment (``franka_ik_soft``) and two episode recorder
terms. The same file defines them, and :doc:`external_tasks_and_embodiments` explains them.

Replace the task in your copy. ``SuccessAfterNStepsTask`` only shows how a task is defined: it counts
every episode that runs 50 steps as a success. Use your own task, or ``NoTask`` for no success check.

To run the environment, pass the factory's class path to ``--external_environment_class_path``. Then give
the environment name, ``franka_table``, and set config fields as flags, such as ``--object``. For example,
with a zero-action policy:

.. code-block:: bash

   python isaaclab_arena/evaluation/policy_runner.py \
     --policy_type zero_action \
     --num_steps 50 \
     --external_environment_class_path my_package.isaaclab_arena_environments.franka_table_environment.ExternalFrankaTableEnvironment \
     franka_table \
     --object tomato_soup_can

The class path is the module path and the class name, joined by a dot as in a Python import. For the
class ``ExternalFrankaTableEnvironment`` in ``my_package/isaaclab_arena_environments/franka_table_environment.py``, it
is ``my_package.isaaclab_arena_environments.franka_table_environment.ExternalFrankaTableEnvironment``. Python must be
able to import the module, for example because your package is installed or on ``PYTHONPATH``.

.. note::

    The example lives in the Arena source tree but is not a built-in environment, so it needs
    ``--external_environment_class_path`` as well. ``--viz kit`` opens a viewer:

    .. code-block:: bash

        python isaaclab_arena/evaluation/policy_runner.py \
          --viz kit \
          --policy_type zero_action \
          --num_steps 50 \
          --external_environment_class_path isaaclab_arena_examples.external_environments.franka_table_environment.ExternalFrankaTableEnvironment \
          franka_table \
          --object tomato_soup_can

    The environment looks like this:

    .. image:: ../../images/externally_defined_environment.png
       :width: 50%
       :alt: External environment example
       :align: center
