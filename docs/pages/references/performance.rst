.. _performance-and-scaling:

Performance and scaling
=======================

This page reports reference measurements for two parts of evaluation execution:

* **Parallel environments within one Run:** advancing many environments together on one GPU to
  increase rollout throughput.
* **Independent Runs across GPUs:** using OSMO to execute Runs concurrently and reduce the time
  needed to finish an Experiment.

It also reports how long :ref:`VLM agent policies <performance-vlm-agent>` wait for their model.

An environment-step is one simulation step completed by one environment. A vectorized step
advances every parallel environment in a Run once. For example, one vectorized step with 256
parallel environments completes 256 environment-steps.

The two evaluation-execution benchmarks used the same camera-free workload: the DROID
Rubik's-cube-into-bowl task at the Maple table, the ``zero_action`` policy that sends zero-valued
actions, and 300 vectorized steps per Run.

.. note::

   These are reference measurements. They show how the specified workloads performed on the named
   hardware and Arena revisions; they are not performance guarantees for other tasks or systems.


.. _performance-parallel-environments:

Parallel environments within one Run
------------------------------------

NVIDIA's PerfLab team ran the single-GPU benchmark for Arena v0.4. Each environment count ran
in a fresh Arena process on one NVIDIA RTX PRO 6000 Blackwell Server Edition GPU. Rollout
throughput is the number of parallel environments divided by the mean time for one vectorized
step. It excludes process startup, environment construction, report generation, and shutdown.

The host also used an Intel Core Ultra 9 285K CPU, 64 GB of DDR5 memory at 6,800 MT/s,
Ubuntu 24.04.5, and NVIDIA driver 610.67.

.. list-table:: Single-GPU rollout results
   :header-rows: 1
   :widths: 25 35 40

   * - Parallel environments
     - Mean vectorized step
     - Rollout throughput
   * - 1
     - 122.1 ms
     - 8.19 environment-steps/s
   * - 64
     - 135.5 ms
     - 472.41 environment-steps/s
   * - 256
     - 159.6 ms
     - 1,604.39 environment-steps/s

Going from 1 to 256 parallel environments increased rollout throughput 196 times, while each
vectorized step took only 31% longer.


.. _performance-distributed-runs:

Independent Runs across GPUs with OSMO
--------------------------------------

The distributed benchmark was measured on an earlier Arena revision than the single-GPU
benchmark; see :ref:`performance-tested-revisions`. It used one Experiment containing eight
identical Runs. Each Run created 256 parallel environments, advanced them for 300 steps, and used
one NVIDIA L40 GPU. OSMO was configured to execute at most 1, 2, 4, or 8 Runs at once.

With fewer than eight GPUs, OSMO executed the Runs in consecutive groups. The active Arena
execution time below is the sum of the active time for those groups, from the first Arena process
starting until the last process in each group exited. It includes Arena and Isaac Sim startup,
environment construction, rollout, and shutdown. It excludes OSMO queueing, container-image
downloads, inactive time between groups, and final output collection.

.. figure:: ../../images/performance/distributed_run_speedup.svg
   :alt: Arena execution speedup at 1, 2, 4, and 8 concurrent GPUs on a linear scale, on the ideal
         line where speedup equals the number of GPUs.
   :width: 100%
   :align: center

.. list-table:: OSMO distributed-Run results
   :header-rows: 1
   :widths: 20 27 23 15 15

   * - Concurrent Runs and GPUs
     - Scheduling of eight Runs
     - Active Arena execution time
     - Speedup
     - Mean Run duration
   * - 1
     - Eight consecutive Runs
     - 1,255.2 s
     - 1.00x
     - 156.9 s
   * - 2
     - Four groups of two
     - 621.0 s
     - 2.02x
     - 154.6 s
   * - 4
     - Two groups of four
     - 310.2 s
     - 4.05x
     - 154.3 s
   * - 8
     - All eight together
     - 157.8 s
     - 7.95x
     - 154.0 s

Executing all eight Runs at once reduced active Arena execution time from 20 minutes 55 seconds to
2 minutes 38 seconds, a 7.95x speedup. The mean duration of an individual Run changed by less than
2% across the four measurements. All 32 Runs completed successfully; the eight-GPU configuration
used six worker nodes.


Using both scaling axes
-----------------------

The two approaches address different parts of an evaluation and can be combined. Parallel
environments increase the amount of simulation work completed by each Run on its GPU. Distributing
independent Runs lets OSMO execute more of the Experiment at the same time across available GPUs
and worker nodes.


Rollout benchmark scope
-----------------------

* The workload did not render cameras or run policy inference. Cameras, policies, scene contents,
  and physics settings can change both throughput and capacity.
* The single-GPU and OSMO benchmarks used different GPU models and software builds. Their absolute
  step times should not be compared directly.
* Arena's component timers use CPU wall-clock time without explicit CUDA synchronization. They are
  rollout diagnostics, not GPU kernel measurements. The single-GPU step times are the mean of the
  ``step/env_step`` timer, which covers one ``env.step`` call; with the ``zero_action`` policy,
  the rest of the vectorized step is negligible.
* Full OSMO submission time is not used for the distributed speedup because container-image cache
  state differed between submissions.

.. _performance-tested-revisions:

Tested revisions
----------------

* **Single-GPU benchmark at 1, 64, and 256 environments, November 2026:** Arena ``main``
  (commit pending from PerfLab), Isaac Lab `e3f7d9ff1
  <https://github.com/isaac-sim/IsaacLab/commit/e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4>`_,
  Isaac Sim 6.2.0, and the `camera-free benchmark configuration
  <https://github.com/isaac-sim/IsaacLab-Arena/blob/668bb80b97e8721e47e90fa8e305b4cd97369d79/isaaclab_arena_environments/performance/experiment_configs/camera_free_benchmark_experiment.yaml>`_.
* **OSMO benchmark, September 6, 2026, on an earlier Arena revision:** Arena `4ee056866
  <https://github.com/isaac-sim/IsaacLab-Arena/commit/4ee056866b0f222fa166561ed46e2b5bace39445>`_,
  Isaac Lab `bb0c8e1b9
  <https://github.com/isaac-sim/IsaacLab/commit/bb0c8e1b9af381bf13064ec3303e17db79e4b6ef>`_, and
  the `OSMO benchmark configuration
  <https://github.com/isaac-sim/IsaacLab-Arena/blob/4ee056866b0f222fa166561ed46e2b5bace39445/isaaclab_arena_environments/experiment_configs/perflab/osmo/camera_free_scaling_validation_experiment.yaml>`_.

The links above point to the exact configurations that were measured. The maintained PerfLab
configurations on ``main`` live in ``isaaclab_arena_environments/performance/experiment_configs/``.

.. _performance-vlm-agent:

VLM agent policies
------------------

A :doc:`VLM agent <../quickstart/running_a_real_policy/vlm_agent>` policy asks a hosted
vision-language model what the robot should do next, and the simulation waits while a request is
in flight. PerfLab measured this waiting for the goal policy and for the chunk policy with
``chunk_size: 3``, each with one environment for 10 episodes and with four parallel environments
for 12 episodes. All four Experiments ran the DROID Rubik's-cube-into-bowl task at the Maple table
with cameras on and queried ``openai/openai/gpt-6-astra`` on NVIDIA's internal inference endpoint.

.. list-table:: VLM agent model requests and waiting time
   :header-rows: 1
   :widths: 34 18 22 26

   * - Policy and environments
     - Model requests per episode
     - Mean time per request
     - Time waiting on the model per episode
   * - Goal, 1 environment
     - 14.5
     - 9.9 s
     - 2.4 min
   * - Goal, 4 environments
     - 14.7
     - 10.4 s
     - 2.3 min
   * - Chunk, 1 environment
     - 38.7
     - 13.0 s
     - 8.4 min
   * - Chunk, 4 environments
     - 44.5
     - 13.3 s
     - 6.7 min

Time waiting on the model is the wall-clock time the Run spent waiting for responses, divided by its
number of episodes. With four environments some requests run at the same time, so this is less than
the requests per episode times the time per request. In every Experiment, at least 99.6% of the
policy's time was spent waiting on the model. The numbers therefore describe the hosted model's
response time, not Arena or the GPU, and they can change with the endpoint's load.

With four parallel environments, the waiting time per episode was only about 5% lower with the goal
policy and 20% lower with the chunk policy. A vectorized step waits until all of its requests have
returned, and every environment pauses during that wait. Requests from different environments run
at the same time only when those environments need a new goal or chunk on the same step, and they
often need them on different steps.

The model requests count every episode, including failed ones, and the times do not include
simulation. For success rates and for the requests and tokens of successful episodes, see
:ref:`vlm-agent-strategies`; those numbers come from separate trials on other cube and bowl
layouts. The benchmark ran on Arena ``main`` between November 17 and December 3, 2026, on one
NVIDIA RTX PRO 6000 Blackwell Server Edition GPU, with the four
``vlm_*_benchmark_experiment.yaml`` `VLM benchmark configurations
<https://github.com/isaac-sim/IsaacLab-Arena/tree/9b9e5b8350e81fecfbad25155f482632c5dfce46/isaaclab_arena_benchmarking/experiment_configs>`_.
