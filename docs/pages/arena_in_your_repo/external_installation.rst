Installing IsaacLab-Arena in Your Repository
============================================

The recommended way to use IsaacLab-Arena in your own project is to add it as an **unmodified git
submodule** and extend it through its registration API, without editing Arena's source.

This is the currently recommended integration pattern until IsaacLab-Arena is available as a
published ``pip`` package, at which point the submodule will be replaced by a simple
``pip install isaaclab_arena``. The environment and asset extension patterns below will
remain unchanged.

The Dockerfile and Build and Run sections install Arena and your package in a Docker image. To
install them on your machine with ``uv`` instead, see :ref:`external-native-install`.


Repository Layout
-----------------

A typical external repository looks like this:

.. code-block:: text

   my_project/
   ├── pyproject.toml
   ├── src/
   │   └── my_package/
   │       ├── __init__.py
   │       └── franka_table_environment.py  ← custom environment class
   ├── submodules/
   │   └── IsaacLab-Arena/                  ← unmodified Arena submodule
   ├── docker/
   │   └── Dockerfile
   └── .gitmodules

Your package's code lives in ``src/my_package/``, so the environment module imports as
``my_package.franka_table_environment``.

.. _external-package-pyproject:

A minimal ``pyproject.toml`` for this layout:

.. code-block:: toml

   [build-system]
   requires = ["setuptools>=64"]
   build-backend = "setuptools.build_meta"

   [project]
   name = "my_package"
   version = "0.1.0"

   [project.entry-points."isaaclab_arena.plugins"]
   my_package_franka_table = "my_package.franka_table_environment"

Only ``src/my_package/`` is part of your package. The Dockerfile below installs Arena separately,
from ``submodules/IsaacLab-Arena``. The last table declares the environment module as an
:ref:`Arena plugin <arena-plugins>`, so that Arena's runners find its environment.

Add Arena as a submodule, at the Arena version that matches these docs:

:isaaclab_arena_git_submodule_add_code_block:

Anyone who clones your repository gets an empty ``submodules/IsaacLab-Arena`` folder. To check it
out, they run:

.. code-block:: bash

   git submodule update --init submodules/IsaacLab-Arena

With Docker, leave out ``--recursive``. Arena's own submodules, ``submodules/IsaacLab`` and
``submodules/Isaac-GR00T``, can stay empty, because the Docker image below already has Isaac Lab.
Without Docker, also check out ``submodules/IsaacLab``, as :ref:`external-native-install` shows.

Only the GR00T policy client installs from ``submodules/Isaac-GR00T``. To use it, check out that
submodule. Arena's ``.gitmodules`` gives it an SSH URL, so this needs a GitHub SSH key:

.. code-block:: bash

   git -C submodules/IsaacLab-Arena submodule update --init submodules/Isaac-GR00T

Then add ``--group gr00t-client`` to ``install_arena.sh`` in the Dockerfile below, or to the
``uv sync`` command in :ref:`external-native-install`.

Arena keeps its docs images and test data in Git LFS, several hundred megabytes that Arena does not
need to run. To skip downloading them, put ``GIT_LFS_SKIP_SMUDGE=1`` in front of the command that
adds or checks out ``submodules/IsaacLab-Arena``. Git then checks out small placeholder files instead.


Dockerfile
----------

Start from an image that has Isaac Sim and Isaac Lab, at the Isaac Lab version that Arena pins in
``submodules/IsaacLab``, as listed under :ref:`Supported Systems <supported-systems>`. Then install
Arena and your package with the scripts that Arena ships:

.. code-block:: dockerfile

   FROM nvcr.io/nvidia/isaac-lab:3.0.0

   # Install Arena
   COPY --chown=isaaclab:isaaclab submodules/IsaacLab-Arena /opt/arena
   RUN /opt/arena/docker/external_project/install_arena.sh

   # Install your package
   COPY --chown=isaaclab:isaaclab pyproject.toml /workspace/my_project/pyproject.toml
   COPY --chown=isaaclab:isaaclab src /workspace/my_project/src
   RUN /opt/arena/docker/external_project/install_package.sh --editable /workspace/my_project

``--chown`` gives the files to the image's user, ``isaaclab``, so the installs can write to them. For
another base image, use the user that ``docker inspect --format '{{.Config.User}}' <image>`` prints.

To add optional dependencies, pass them to ``install_arena.sh``. For example, ``--group openpi`` adds
the OpenPI policy client, and ``--extra dev`` adds Arena's development tools.

Install your package with ``install_package.sh`` rather than ``uv pip install``. A plain install
ignores the versions Arena pins and can break Arena's scripts.


Build and Run
-------------

Before you build, copy the example environment to ``src/my_package/franka_table_environment.py``,
as :doc:`external_environments` shows. The :ref:`pyproject.toml <external-package-pyproject>`
above declares that module as a plugin, and the run command below finds ``my_package_franka_table``
only through that plugin.

Build the image from the root of your repository:

.. code-block:: bash

   docker build -f docker/Dockerfile -t my_project .

The image has no ``python`` on its ``PATH``, so run Arena's scripts with Isaac Lab's launcher,
``isaaclab.sh -p``. For example, to run the environment from :doc:`external_environments` with a
zero-action policy, with your package installed as an :ref:`Arena plugin <arena-plugins>`:

.. code-block:: bash

   mkdir -p outputs
   docker run --rm --gpus all -e ACCEPT_EULA=Y \
     --workdir /opt/arena \
     -v "$PWD/outputs:/opt/arena/outputs" \
     --entrypoint /workspace/isaaclab/isaaclab.sh \
     my_project \
     -p isaaclab_arena/evaluation/experiment_runner.py \
     runs.franka_table.environment.type=my_package_franka_table \
     runs.franka_table.environment.object=tomato_soup_can \
     runs.franka_table.policy.type=zero_action \
     runs.franka_table.rollout_limit.num_steps=50

``franka_table`` is the name of the Run, which you choose. It also names the Run's results folder.
``environment.type`` selects the environment by its registered name, ``my_package_franka_table``.

.. _external-run-results:

The Experiment Runner writes its results to a new folder, ``outputs/<date>_<time>/``, in the
working directory: ``arena_experiment_result.json``, the HTML report ``index.html``, and
``franka_table/episode_results_rebuild0.jsonl`` with one line per episode. ``--rm`` deletes the
container when it exits, and ``-v`` keeps the results in ``outputs/`` of your repository. Add
``outputs/`` to your ``.gitignore``.

The image's user, ``isaaclab`` with user ID 1000, must be able to write to ``outputs/``. Create the
folder before the run, because a folder that Docker creates belongs to root. If your own user ID
(``id -u``) is not 1000, also run ``chmod a+w outputs``.

.. _external-interactive-shell:

For an interactive shell, where ``python`` runs the launcher:

.. code-block:: bash

   mkdir -p outputs
   docker run --rm -it --gpus all -e ACCEPT_EULA=Y \
     --workdir /opt/arena \
     -v "$PWD/outputs:/opt/arena/outputs" \
     --entrypoint bash \
     my_project

.. TODO(cvolk, 2026-12-08): Mount src/ in the docker run commands, or declare the mounts once in a
   compose.yaml, so that changes to code and YAML files need no rebuild. Only changes to
   pyproject.toml, such as new entry points, would then need one.

.. _external-rebuild-image:

The ``COPY`` lines in the Dockerfile put a copy of ``src/`` and ``pyproject.toml`` into the image.
After you change your code, your YAML files or your entry points, rebuild the image with the
``docker build`` command above. Docker reuses the earlier steps, so the rebuild takes only seconds.


.. _external-native-install:

Installing Without Docker
-------------------------

You can also install Arena and your package on your machine with ``uv``. Run the commands below
from the root of your repository.

First install the prerequisites that :ref:`native-uv-setup` lists. Unlike the Docker image, the
native install takes Isaac Lab from Arena's own ``submodules/IsaacLab``. Adding Arena as a submodule
leaves that folder empty, so check it out first. Arena's ``.gitmodules`` gives it an SSH URL, so this
needs a GitHub SSH key. Then install Arena in its folder:

.. code-block:: bash

   git -C submodules/IsaacLab-Arena submodule update --init submodules/IsaacLab
   (cd submodules/IsaacLab-Arena && uv sync --extra dev)

Copy the example environment to ``src/my_package/franka_table_environment.py``, as
:doc:`external_environments` shows. ``install_package.sh`` installs into the active virtual
environment, so activate Arena's ``.venv`` before you install your package:

.. code-block:: bash

   source submodules/IsaacLab-Arena/.venv/bin/activate
   submodules/IsaacLab-Arena/docker/external_project/install_package.sh --editable .

The activation lasts only for the current shell. In a new shell, run the ``source`` command again
before you run an Experiment or ``install_package.sh``.

To run the environment with a zero-action policy, accept the Isaac Sim EULA and run the same Run as
the ``docker run`` command above:

.. code-block:: bash

   export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
   python submodules/IsaacLab-Arena/isaaclab_arena/evaluation/experiment_runner.py --viz none \
     runs.franka_table.environment.type=my_package_franka_table \
     runs.franka_table.environment.object=tomato_soup_can \
     runs.franka_table.policy.type=zero_action \
     runs.franka_table.rollout_limit.num_steps=50

The results go to ``outputs/<date>_<time>/`` in your repository, with the
:ref:`files listed above <external-run-results>`. Add ``outputs/`` to your ``.gitignore``, and also
``src/my_package.egg-info/``, which the install creates.

The install is editable, so changes to your code and YAML files apply on the next Run without a
reinstall. After you change ``pyproject.toml``, for example to add an entry point, run
``install_package.sh --editable .`` again. Run it again also after each ``uv sync`` in Arena,
because ``uv sync`` removes your package.


Next Steps
----------

Once Arena is installed, see :doc:`external_environments` for how to define
your own environments in your repository.
