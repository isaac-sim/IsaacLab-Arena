Installation
============

This page describes how to install Isaac Lab Arena, either natively with ``uv``
or from source inside a Docker container.

Supported Systems
-----------------

Isaac Lab Arena runs on Isaac Sim ``6.2.0`` and Isaac Lab ``3.0.0``.
The dependencies are installed automatically by either workflow below.
Hardware requirements for Isaac Lab Arena are shared with Isaac Sim, and are detailed in
`Isaac Sim Requirements <https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html>`_.

Isaac Lab Arena requires NVIDIA driver 580 or newer, because it uses PyTorch built for CUDA 13.0.

Both installation methods use Git LFS for the HDF5 demonstrations used by replay and data-generation tests.
On Ubuntu, enable Git LFS on the host before cloning Arena:

.. code-block:: bash

    sudo apt-get install git-lfs
    git lfs install

If you already cloned Arena, run ``git lfs pull`` from the checkout on the host.

If something goes wrong, see :doc:`../references/troubleshooting`.

.. _gpu-memory-sizing:

GPU memory, RAM, and disk
~~~~~~~~~~~~~~~~~~~~~~~~~

GPU memory depends mostly on the cameras. These numbers were measured with Arena v0.4 for the DROID
pick-and-place task on a 48 GB NVIDIA RTX 5880 Ada GPU:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Workload
     - GPU memory
   * - No cameras, 1 to 64 environments
     - about 3 GB
   * - Three 1280x720 cameras, 1 environment
     - about 6 GB
   * - Each additional environment with cameras
     - about 1 GB more
   * - pi0.5 policy server
     - half of the GPU memory by default

Plan for at least 32 GB of RAM. Isaac Sim's caches, downloaded assets, and policy checkpoints are
stored in ``~/.cache`` and can grow past 20 GB.


.. _native-uv-setup:

Native uv developer setup
-------------------------

Isaac Lab Arena can be installed natively with `uv <https://docs.astral.sh/uv/>`_;
the committed lockfile pins the complete environment. Isaac Lab is installed
editable from the ``submodules/IsaacLab`` checkout.

Install the prerequisites:

- `uv 0.12.9 <https://github.com/astral-sh/uv/releases/tag/0.12.9>`__ and Git.
  To install the version used by Docker and CI, run ``curl -LsSf https://astral.sh/uv/0.12.9/install.sh | sh``.
  Confirm the active version with ``uv --version``.
- CMake and a C++ toolchain. ``uv sync`` builds some dependencies from source, such as
  ``egl-probe``, and fails with ``CMake must be installed`` without them. On Ubuntu:

  .. code-block:: bash

      sudo apt-get install -y build-essential cmake

Clone the repository:

:isaaclab_arena_git_clone_code_block:

Sync the environment and activate it:

.. code-block:: bash

    uv sync --locked --extra dev
    source .venv/bin/activate

``uv sync --locked`` stops if the lockfile would need to change. It creates a Python virtual environment in ``.venv/`` (pinned by
``.python-version``), installs Isaac Lab Arena and Isaac Lab editable from
``submodules/IsaacLab``, and pulls the matching Isaac Sim, OVPhysX, OVRTX, PyTorch, and Newton
wheels at the versions pinned by the committed lockfile. The ``dev`` extra
installs optional development tools, such as Jupyter, debugpy, and the Rerun SDK.

Activation puts ``isaaclab`` on your shell's ``PATH``. In each new host shell, run
``source .venv/bin/activate`` from the Arena repository root before using the CLI. See the
:doc:`gear insertion walkthrough <../example_workflows/newton/gear_insertion>` for keyboard teleoperation,
recording, and replay, and :doc:`policy training <../example_workflows/reinforcement_learning/step_2_policy_training>`
for RSL-RL training.

Arena's default physics and camera backends are OVPhysX and OVRTX. The standard install includes
Isaac Sim for Kit tools such as review GUI thumbnails. See the
:doc:`backend and viewer guide <../concepts/environment/physics_backend_selection>` for GUI options.

Accept the Isaac Sim EULA for non-interactive launches and set the Lightwheel
asset endpoint to match Arena's Docker image and native uv CI. Run these exports
in each shell before launching Arena or running its tests.

.. code-block:: bash

    export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
    export LW_API_ENDPOINT=https://api-dev.lightwheel.net

Launch a short zero-action rollout as a visual validation that things are
running. This command runs one Run, ``smoke_test``, that steps the ``cube_goal_pose``
environment 20 times with the zero-action policy:

.. code-block:: bash

    python isaaclab_arena/evaluation/experiment_runner.py \
      runs.smoke_test.environment.type=cube_goal_pose \
      runs.smoke_test.policy.type=zero_action \
      runs.smoke_test.rollout_limit.num_steps=20

Optionally, watch the rollout in the GUI visualizer by adding ``--viz newton`` (and a few more
steps so there is time to see it):

.. code-block:: bash

    python isaaclab_arena/evaluation/experiment_runner.py \
      --viz newton \
      runs.smoke_test.environment.type=cube_goal_pose \
      runs.smoke_test.policy.type=zero_action \
      runs.smoke_test.rollout_limit.num_steps=200

Optionally verify the installation by running the test phases:

.. code-block:: bash

    pytest -sv -m "not with_cameras and not with_subprocess" isaaclab_arena/tests/
    pytest -sv -m "with_cameras and not with_subprocess" isaaclab_arena/tests/
    pytest -sv -m with_subprocess isaaclab_arena/tests/

With ``isaaclab_arena`` installed you're ready to build your first environment;
see :doc:`arena_env`.

.. _arena-ovxr-runtime:

Optional OVXR headset support
-----------------------------

For headset teleoperation with OVPhysX and OVRTX, install the OVXR packages in the activated
Arena environment. These versions match the pinned Isaac Lab 3.1 lockfile for Linux x86-64.

.. code-block:: bash

    uv pip install --index https://pypi.nvidia.com \
      "isaaccapture[ovxr]==1.7.135" "ovxr==0.2.0.1794933073"

Use ``isaaclab teleop run --ovxr`` or ``isaaclab teleop record --ovxr`` for a one-environment
headset session. The headset client controls playback and reset. See the
:doc:`headset walkthrough <../example_workflows/locomanipulation/step_2_teleoperation>`
for connection and recording steps.


Installation via Docker
-----------------------


Isaac Lab Arena supports installation from source inside a Docker container.
Future versions of Isaac Lab Arena will support a larger range of
installation options.

.. note::
   The Arena image is about 60 GB. Before the first build, make sure the drive that holds
   Docker's data (``/var/lib/docker`` by default) has room for the image and the build cache.


1. **Clone the repository and initialize submodules:**

:isaaclab_arena_git_clone_code_block:

2. **Launch the docker container:**

:docker_run_default:

The container will build (if needed) and drop you into an interactive shell.

.. note::
   The run docker script mounts the following directories from the host machine into the
   container user's home directory, creating them on the host if they do not exist:

   - **Datasets**: ``$HOME/datasets``
   - **Models**: ``$HOME/models``
   - **Evaluation**: ``$HOME/eval``

   Mounting them lets a user avoid re-downloading datasets and models between container restarts.
   Note that the path of the mounted directories are configurable — see ``docker/run_docker.sh``
   for the full list of arguments.

3. **Optionally verify installation by running tests:**

.. code-block:: bash

    pytest -sv -m "with_cameras and not with_subprocess" isaaclab_arena/tests/
    pytest -sv -m "not with_cameras and not with_subprocess" isaaclab_arena/tests/
    pytest -sv -m with_subprocess isaaclab_arena/tests/

With ``isaaclab_arena`` installed and the docker running, you're ready to build your
first IsaacLab-Arena Environment. See :doc:`arena_env` to get started.
