Defining Environments in Your Repository
========================================

You can define an environment in your own package and evaluate it in an Arena Experiment, without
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

To evaluate it, select it in an :doc:`Arena Experiment <../concepts/concept_arena_experiments>` by the
class path of its factory in ``environment.type``. The other values under ``environment`` set its config
fields. For example, a Run given on the command line with a zero-action policy:

.. code-block:: bash

   python isaaclab_arena/evaluation/experiment_runner.py \
     runs.franka_table.environment.type=my_package.isaaclab_arena_environments.franka_table_environment.ExternalFrankaTableEnvironment \
     runs.franka_table.environment.object=tomato_soup_can \
     runs.franka_table.policy.type=zero_action \
     runs.franka_table.rollout_limit.num_steps=50

The class path is the module path and the class name, joined by a dot as in a Python import. For the
class ``ExternalFrankaTableEnvironment`` in
``my_package/isaaclab_arena_environments/franka_table_environment.py``, it is
``my_package.isaaclab_arena_environments.franka_table_environment.ExternalFrankaTableEnvironment``. Python
must be able to import the module, for example because your package is installed or on ``PYTHONPATH``.

The Environment Runner (``isaaclab_arena/scripts/environment_runner.py``) and Isaac Lab scripts that
use Arena's ``environment_registration_callback`` import the factory with
``--external_environment_class_path`` and the same class path. Put the environment name after it
(Isaac Lab scripts use ``--task franka_table``), followed by config fields as flags, such as
``--object tomato_soup_can``.

.. note::

    The example lives in the Arena source tree but is not a built-in environment, so it is also
    selected by its class path. This Experiment file evaluates it:

    .. literalinclude:: ../../../isaaclab_arena_examples/external_environments/external_environments_experiment.yaml
       :language: yaml
       :lines: 6-

    Run it with ``--viz kit`` to open a viewer:

    .. code-block:: bash

        python isaaclab_arena/evaluation/experiment_runner.py \
          --viz kit \
          --experiment_config isaaclab_arena_examples/external_environments/external_environments_experiment.yaml

    The environment looks like this:

    .. image:: ../../images/externally_defined_environment.png
       :width: 50%
       :alt: External environment example
       :align: center
