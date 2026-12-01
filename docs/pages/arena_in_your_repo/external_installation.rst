Installing IsaacLab-Arena in Your Repository
============================================

The recommended way to consume IsaacLab-Arena from an external project is to include it as an
**unmodified git submodule** and extend it purely through its registration API — without editing
any file inside the Arena source tree.

This is the currently recommended integration pattern until IsaacLab-Arena is available as a
published ``pip`` package, at which point the submodule will be replaced by a simple
``pip install isaaclab_arena``. The environment and asset extension patterns below will
remain unchanged.


Repository Layout
-----------------

A typical external repository looks like this:

.. code-block:: text

   my_project/
   ├── submodules/
   │   └── IsaacLab-Arena/          ← unmodified Arena submodule
   ├── my_package/
   │   ├── pyproject.toml
   │   ├── isaaclab_arena_environments/
   │   │   ├── __init__.py
   │   │   └── my_environment.py    ← custom environment class
   ├── docker/
   │   └── Dockerfile
   └── .gitmodules

Add the submodule with:

.. code-block:: bash

   git submodule add git@github.com:isaac-sim/IsaacLab-Arena.git submodules/IsaacLab-Arena


Dockerfile
----------

Your base image must already have **Isaac Sim** and **Isaac Lab** installed, such as
``nvcr.io/nvidia/isaac-lab:3.0.0``. Use the Isaac Lab version that Arena pins in its
``submodules/IsaacLab`` submodule, because Arena's lockfile is resolved against it.

Copy the submodule into the image, install Arena from its lockfile, and then install your own
package:

.. code-block:: dockerfile

   FROM nvcr.io/nvidia/isaac-lab:3.0.0

   # Copy the submodule into the image and install Arena from its lockfile
   COPY --chown=isaaclab:isaaclab submodules/IsaacLab-Arena /opt/arena
   RUN uv sync --project /opt/arena --frozen --inexact --no-default-groups --no-install-project && \
       uv pip install --no-deps --editable /opt/arena

   # Install your package after Arena is in place
   COPY --chown=isaaclab:isaaclab my_package /workspace/my_package
   RUN uv pip install --editable /workspace/my_package

The base image runs as the non-root user ``isaaclab``, but ``COPY`` writes files as root.
``--chown`` gives the files to the image's user, so the editable installs can write their package
metadata. For another base image, look up its user with
``docker inspect --format '{{.Config.User}}' <image>``.

`uv sync <https://docs.astral.sh/uv/reference/cli/#uv-sync>`_ installs Arena's dependencies into
the image's Isaac Lab virtual environment, at the versions in Arena's ``uv.lock``:

* ``--frozen`` installs from the lockfile without updating it.
* ``--inexact`` keeps installed packages that the lockfile does not list, such as the image's
  Isaac Lab.
* ``--no-default-groups`` skips the default groups of Arena's native install. They would add Isaac
  Sim's pip packages and replace the image's Isaac Lab with the copy in Arena's submodule.
* ``--no-install-project`` installs only the dependencies. The next command installs Arena itself,
  and ``--no-deps`` keeps the locked versions in place.

Don't install Arena with a plain ``uv pip install --editable /opt/arena``. It ignores the lockfile
and installs the ``argparse`` backport that Arena excludes. Arena's scripts then fail with
``AttributeError: module 'argparse' has no attribute 'BooleanOptionalAction'``.

To install one of Arena's optional dependency groups, add it to ``uv sync``. For example,
``--group openpi`` installs the OpenPI policy client.

See Arena's own `Dockerfile
<https://github.com/isaac-sim/IsaacLab-Arena/blob/main/docker/Dockerfile.isaaclab_arena>`_
for a complete reference, including Isaac Lab installation and optional GR00T dependencies.

.. note::

   Note that above we have assumed that Arena is being installed inside a Docker container.
   Of course, if you have an non-Docker environment that satisfies the prerequisites, you can
   install Arena directly into that environment, without the need for Docker.


Build and Run
-------------

Build the image from the root of your repository:

.. code-block:: bash

   docker build -f docker/Dockerfile -t my_project .

The image has no ``python`` on its ``PATH``. Run Arena's scripts with Isaac Lab's launcher,
``/workspace/isaaclab/isaaclab.sh -p``, which sets up Isaac Sim before it starts Python. This
command runs the environment from :doc:`external_environments` with a zero-action policy:

.. code-block:: bash

   docker run --rm --gpus all -e ACCEPT_EULA=Y \
     --workdir /opt/arena \
     --entrypoint /workspace/isaaclab/isaaclab.sh \
     my_project \
     -p isaaclab_arena/evaluation/policy_runner.py \
     --viz none \
     --policy_type zero_action \
     --num_steps 50 \
     --external_environment_class_path my_package.isaaclab_arena_environments.my_environment.ExternalFrankaTableEnvironment \
     franka_table \
     --object tomato_soup_can

``ACCEPT_EULA=Y`` accepts the Isaac Sim license. ``--entrypoint`` replaces the image's default
command, which starts an Isaac Sim streaming app, and the arguments after the image name go to the
launcher.

In an interactive shell, ``python`` is an alias for the launcher, so the ``python`` commands in
these guides work unchanged:

.. code-block:: bash

   docker run --rm -it --gpus all -e ACCEPT_EULA=Y --workdir /opt/arena --entrypoint bash my_project

Next Steps
----------

Once Arena is installed, see :doc:`external_environments` for how to define
your own environments in your repository.
