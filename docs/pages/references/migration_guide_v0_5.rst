Migrating from v0.4 to v0.5
===========================

This guide lists the changes to Arena's public interfaces after ``v0.4.0``.
For new features, see the :doc:`release notes <release_notes>`.


Python environment API
----------------------

Breaking changes
^^^^^^^^^^^^^^^^

Lightwheel USD sources
~~~~~~~~~~~~~~~~~~~~~~

``LightwheelUsdSource`` was split by asset kind. Use ``LightwheelObjectUsdSource(...)`` for objects and
``LightwheelFloorplanUsdSource(...)`` for floorplans.

``LightwheelObjectUsdSource`` requires a ``file_name`` that pins one specific asset, so the same file is
returned every time. ``registry_name`` is an optional category filter.

A Lightwheel asset found in the SDK cache (``~/.cache/lightwheel_sdk``) is used without calling the
Lightwheel servers.


OSMO
----

An OSMO workflow in which every Run failed now ends ``FAILED``. The ``collect-experiment-outputs`` task
still uploads the Experiment output with its report, then exits with status 1. Before, every task
ended ``COMPLETED``, and failed Runs showed only in the report and the collector log. A workflow in
which only some Runs failed still ends ``COMPLETED``.


Script entry points
-------------------

Breaking changes
^^^^^^^^^^^^^^^^

External environments are Arena plugins
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``--external_environment_class_path`` was removed from every script. Declare the module that defines
your environment as an :ref:`Arena plugin <arena-plugins>` in your package's ``pyproject.toml``, and
install the package with ``docker/external_project/install_package.sh``, in a Docker image or
:ref:`without Docker <external-native-install>`, as :doc:`../arena_in_your_repo/external_installation`
shows. Arena plugins already work in ``v0.4.0``, so you can switch before you upgrade.

Decorate every environment factory with ``@register_environment``, as
:doc:`../arena_in_your_repo/external_environments` shows. The flag registered the class it named; a
plugin only registers the factories that its module decorates. A module that is only on
``PYTHONPATH`` cannot be a plugin, because no entry points are recorded for it.

Every script then finds the environment by its name, without a flag: ``experiment_runner.py``,
``policy_runner.py``, ``environment_runner.py``, ``train.py``, and Isaac Lab scripts started with
``--external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback``.

.. code-block:: bash

   # v0.4
   python isaaclab_arena/evaluation/policy_runner.py \
     --policy_type zero_action \
     --num_steps 50 \
     --external_environment_class_path my_package.franka_table_environment:ExternalFrankaTableEnvironment \
     franka_table \
     --object tomato_soup_can

   # v0.5
   python isaaclab_arena/evaluation/experiment_runner.py \
     runs.eval.environment.type=my_package_franka_table \
     runs.eval.environment.object=tomato_soup_can \
     runs.eval.policy.type=zero_action \
     runs.eval.rollout_limit.num_steps=50

Your environment keeps its name. The v0.5 command uses the name of the current example,
``my_package_franka_table``.
