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
:doc:`external_tasks_and_embodiments` explains them. ``SuccessAfterNStepsTask`` counts every episode
that runs 50 steps as a success, so it only shows how a task is defined. Keep it while you follow
these pages, because their commands and YAML use it. In your own environment, replace it with your
own task or ``NoTask``.

``@register_environment`` registers the factory under its ``name``, ``my_package_franka_table``, when
the module is imported. Arena's runners import your module only when your package is installed as an
:ref:`Arena plugin <arena-plugins>`, so run your copy, not the example in Arena's source tree.

.. tip::

   Give your environment a name that no other package uses, for example by starting it with your
   package name, as ``my_package_franka_table`` does. Arena and every installed plugin share one set
   of environment names. When a name is already taken, Arena keeps the first one and only prints a
   warning.

Running the Environment
-----------------------

With your package installed as :doc:`external_installation` shows, run the environment with a
zero-action policy. Run the command in the :ref:`interactive shell <external-interactive-shell>` of
your image:

.. code-block:: bash

   python isaaclab_arena/evaluation/experiment_runner.py \
     runs.franka_table.environment.type=my_package_franka_table \
     runs.franka_table.environment.object=tomato_soup_can \
     runs.franka_table.policy.type=zero_action \
     runs.franka_table.rollout_limit.num_steps=50

Without Docker, run the same command from the root of your repository, with
``submodules/IsaacLab-Arena/`` in front of the script path, as :ref:`external-native-install` shows.

To watch the Run, add ``--viz kit``. The viewer opens a window, so it needs a display. It works
without Docker on a desktop, but the ``docker run`` commands on the installation page do not give
the container a display. The environment looks like this:

.. image:: ../../images/externally_defined_environment.png
   :width: 50%
   :alt: External environment example
   :align: center
