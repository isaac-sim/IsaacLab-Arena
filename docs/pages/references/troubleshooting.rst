.. _troubleshooting:

Troubleshooting and Known Limitations
=====================================

This page lists known problems and limitations, and what to do about each one. If your problem is
not listed, search or open a `GitHub issue <https://github.com/isaac-sim/IsaacLab-Arena/issues>`_.
For problems in Isaac Lab itself, see the `Isaac Lab troubleshooting page
<https://isaac-sim.github.io/IsaacLab/v3.0.0/source/refs/troubleshooting.html>`_.


Setup
-----

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Problem
     - What to do
   * - How much GPU memory do I need?
     - See :ref:`gpu-memory-sizing`.
   * - The Docker build runs out of disk space.
     - The image is about 60 GB. Free up space on the drive that holds Docker's data,
       ``/var/lib/docker`` by default.
   * - ``uv sync`` fails with ``CMake must be installed``.
     - On Ubuntu, run ``sudo apt-get install -y build-essential cmake``.
   * - In a native ``uv`` install, Lightwheel asset downloads fail, for example with HTTP 504.
     - Set ``LW_API_ENDPOINT`` in each shell, as shown on the :doc:`installation page
       <../quickstart/installation>`. The Docker image sets it for you.


Running evaluations
-------------------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Problem
     - What to do
   * - A Run with many environments prints nothing for minutes before the first step.
     - Arena is placing the objects. This can take more than 20 minutes with 1,024 environments.
       See :ref:`performance-setup-time`.
   * - I want to use several GPUs on one machine.
     - Start one Experiment Runner per GPU. See :ref:`experiment-several-gpus`.
   * - The IK reachability check crashes with a CUDA error when ``--device`` is ``cuda:1`` or
       higher.
     - Select the GPU with ``CUDA_VISIBLE_DEVICES`` and keep ``--device cuda:0``.
       See :ref:`ik-reachable-check`.
   * - Isaac Lab's ``replay_demos.py`` crashes on the first step with ``--validate_states``.
     - Rerun the command without that flag. Use ``--validate_success_rate`` to check the replay.


OSMO and hosted models
----------------------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Problem
     - What to do
   * - OSMO submissions use NVIDIA's internal pool, platform, images, and storage by default.
     - Set your own values. See :ref:`osmo-before-you-submit`.
   * - The VLM agent examples use an NVIDIA-internal model endpoint.
     - Set ``policy.endpoint`` and ``policy.model``. See :ref:`vlm-agent-endpoint-and-model`.
