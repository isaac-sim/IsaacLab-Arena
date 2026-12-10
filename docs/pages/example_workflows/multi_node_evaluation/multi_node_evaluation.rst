Multi-Node Evaluation
=====================

A thorough evaluation requires many rollouts.
For example, a moderately sized evaluation may have
**20 tasks, 2 policies, 100 episodes per task, for a total of 4000 rollouts.**
Running this on a single machine is possible, but could longer than a day.
We'd like answers more quickly.
Arena uses `OSMO <https://developer.nvidia.com/osmo>`_ to distribute execution across a cluster,
in order to reduce the time it takes to run the evaluations.

.. _osmo-setup:

Setting up OSMO
---------------

**Install the OSMO client:** Submitting an Experiment requires the OSMO command-line client, installed and authenticated
against your cluster. The `OSMO User Guide <https://nvidia.github.io/OSMO/main/user_guide/index.html>`_
covers this; follow its Getting Started pages in order:

- `System Requirements <https://nvidia.github.io/OSMO/main/user_guide/getting_started/system_requirements.html>`_ — check your environment is supported.
- `Install Client <https://nvidia.github.io/OSMO/main/user_guide/getting_started/install/index.html>`_ — install the ``osmo`` CLI and log in with ``osmo login``.
- `Setup Profile <https://nvidia.github.io/OSMO/main/user_guide/getting_started/profile.html>`_ — point the client at your cluster.
- `Setup Credentials <https://nvidia.github.io/OSMO/main/user_guide/getting_started/credentials.html>`_ — store registry and data credentials. :ref:`osmo-before-you-submit` lists the ones an Arena submission needs.

Once ``osmo`` is installed and you can log in, prepare the container images and credentials described in
:ref:`osmo-before-you-submit`.

**Set up a cluster:** The steps above assume you already have a cluster running OSMO. If you need to stand one up, see the
`OSMO Deployment Guide <https://nvidia.github.io/OSMO/main/deployment_guide/index.html>`_, which
covers deploying the OSMO service and connecting your own compute.


Specifying a multi-node Experiment
-----------------------------------

We use the same experiment files as for :doc:`single-node evaluations <../analysis/variations>` to specify multi-node evaluations.
Arena takes care of executing the evaluation described in an experiment file across a cluster.

.. figure:: ../../../images/multinode_evaluation_highlevel.jpg
   :width: 100%
   :alt: Multi-node execution of an experiment YAML through OSMO.
   :align: center

   An Experiment YAML is submitted for multi-node execution. Arena schedules each Run as
   a parallel OSMO process, then collates per-env results into a shared output.


How Arena maps an Experiment onto the Cluster
---------------------------------------------

Arena takes a simple approach to scheduling experiments across a cluster.

- **Parallel execution of Runs.** Each ``run`` (an entry under the ``runs:`` key in the
  experiment YAML) specifies a simulation environment and a policy, and is scheduled
  independently. Given enough resources, Runs execute in parallel; otherwise they are queued
  until resources are available.
- **Policy servers.** Each ``run`` using a server-backed remote policy starts its own policy
  server and an experiment runner that uses it. For these ``run`` entries, executing everything
  in parallel requires ``2 × number of Runs`` GPUs. A server that needs another pool than the
  simulation, such as :doc:`DreamZero's <../../development_team_internal/dreamzero>` H100 server,
  runs in a workflow of its own, submitted before the Experiment workflow.
- **One collected output.** A final task collects the per- ``run`` results and uploads them to
  an output bucket.


.. _osmo-before-you-submit:

Before you submit
-----------------

A submission needs container images your OSMO cluster can pull and a storage location for the results:

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - What
     - Used for
     - Set with
   * - Arena image
     - Every Run, and the task that collects the results
     - ``experiment_runner.image``
   * - Policy server images
     - Runs whose policy runs as a server, such as pi0 or Cosmos
     - ``policy_servers.<policy>.image``
   * - Registry credential
     - Pulling images from a registry that requires a login
     - ``osmo credential set --type REGISTRY``
   * - Existing bucket and data credential
     - Uploading the results to ``osmo.output_url``
     - ``osmo credential set --type DATA``
   * - OSMO login credential
     - Runs whose policy server runs in a workflow of its own, such as
       :doc:`DreamZero <../../development_team_internal/dreamzero>`
     - ``osmo credential set osmo-token --type GENERIC``

**Container images:** The default images are in a private NVIDIA registry. If your OSMO cluster can't pull from it,
build the images your Experiment needs and push them to a registry it can pull from. Build the Arena image from the
commit you submit from:

.. code-block:: bash

   # Arena image: experiment_runner.image
   ./docker/build_docker.sh -n <registry>/isaaclab_arena:<tag>
   docker push <registry>/isaaclab_arena:<tag>

   # OpenPI server, for pi0 Runs: policy_servers.pi0_remote.image
   ./isaaclab_arena_policies/isaaclab_arena_openpi/docker/build_server_image.sh
   docker tag isaaclab_arena:openpi_server <registry>/isaaclab_arena:openpi_server
   docker push <registry>/isaaclab_arena:openpi_server

   # Cosmos server, for Cosmos Runs: policy_servers.cosmos_remote.image
   HF_TOKEN=<token> ./isaaclab_arena_policies/isaaclab_arena_cosmos/docker/build_server_image.sh
   docker tag isaaclab_arena:cosmos_server <registry>/isaaclab_arena:cosmos_server
   docker push <registry>/isaaclab_arena:cosmos_server

The Cosmos build downloads its checkpoints with your Hugging Face token. Accept the license of
`nvidia/Cosmos-Guardrail1 <https://huggingface.co/nvidia/Cosmos-Guardrail1>`_ with that account first.
Pass each image at submission with the override in its comment, for example
``policy_servers.pi0_remote.image=<registry>/isaaclab_arena:openpi_server``. ``--list_overrides`` prints the
default images. This repository has no build script for the GR00T server image.

**Registry credential:** If your registry requires a login, store a credential so that OSMO can pull the images.
For NGC:

.. code-block:: bash

   osmo credential set my-ngc-cred --type REGISTRY \
     --payload registry=nvcr.io username='$oauthtoken' auth=<NGC API key>

**Results location:** The ``collect-experiment-outputs`` task uploads the results to ``osmo.output_url``.
Use a bucket that already exists, store a data credential for it, and check that you can write to it.
For S3:

.. code-block:: bash

   osmo credential set my-s3-cred --type DATA \
     --payload endpoint=s3://<bucket> region=<region> access_key_id=<access key ID> access_key=<secret access key>
   osmo data check s3://<bucket> --access-type WRITE

OSMO's `Setup Credentials <https://nvidia.github.io/OSMO/main/user_guide/getting_started/credentials.html>`_ page
lists the payload for other registries and storage types.

**Check the submission:** Render the workflow with ``--dry_run`` and check the ``image`` of every task and the
output ``url``. The getting-started Experiment needs only the Arena image, which makes it a good first submission
on a new cluster:

.. code-block:: bash

   python -m osmo.submit_arena_experiment \
     --experiment_cfg isaaclab_arena_environments/experiment_configs/getting_started_experiment.yaml \
     osmo.pool=<pool> \
     osmo.platform=<platform> \
     'osmo.output_url="s3://<bucket>/arena/{{workflow_id}}"' \
     experiment_runner.image=<registry>/isaaclab_arena:<tag> \
     --dry_run

Remove ``--dry_run`` to submit it. An Experiment with a server in its own workflow prints that server
workflow first.


Submit an Experiment
--------------------

Submit an Experiment with the ``osmo.submit_arena_experiment`` module. Run the commands on this
page from the root of the Arena repository. Point ``--experiment_cfg`` at an Experiment YAML file,
or leave it out and define the Runs with ``experiment_cfg.runs.<name>.*`` overrides, as shown in
:ref:`experiment-without-file`. The command below uses an experiment file included in the Arena
repository.

.. code-block:: bash

   python -m osmo.submit_arena_experiment \
     --experiment_cfg isaaclab_arena_environments/robolab/experiment_configs/robolab_2_tasks_pi0_and_cosmos.yaml \
     osmo.pool=isaac-dev-l40-03 \
     osmo.platform=ovx-l40 \
     'osmo.output_url="swift://pdx.s8k.io/AUTH_team-isaac/isaaclab_arena/workflows/{{workflow_id}}"' \
     osmo.workflow_name=robolab_2tasks_pi_and_cosmos_100ep

This submits the two robolab tasks, each evaluated with both the
`pi0.5 <https://github.com/Physical-Intelligence/openpi>`_ and
`cosmos-action-edge <https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID>`_ policies.
The policies are executed on
`L40 <https://www.nvidia.com/en-us/data-center/l40/>`_
nodes.

For these commands to work, you need a cluster running OSMO.
Replace ``osmo.pool=isaac-dev-l40-03`` with your cluster name,
``osmo.platform=ovx-l40`` with the model of available compute nodes,
and ``osmo.output_url`` with the storage URL where the results are published to (keep
``{{workflow_id}}`` for a unique path per submission).
If you built your own images, add the ``experiment_runner.image`` and ``policy_servers`` overrides
from :ref:`osmo-before-you-submit`.

To record one video per camera and episode, add ``experiment_runner.record_camera_video=true``.
Recording turns on the cameras of every Run, which costs GPU time and memory.

The submission builds the typed Runs on your machine, and OSMO runs them in the
``experiment_runner.image`` container. An environment from an :ref:`Arena plugin <arena-plugins>`
must therefore be installed both locally and in that image.

The submission script outputs:

.. code-block:: text

  Workflow submit successful.
  Workflow ID        - robolab_2tasks_pi_and_cosmos_100ep-1
  Workflow Overview  - https://us-west-2-aws.osmo.nvidia.com/workflows/robolab_2tasks_pi_and_cosmos_100ep-1
  Workflow Dashboard - https://ovx-l40-03.osmo.nvidia.com/dashboard/#/search?namespace=osmo-prod&q=92795d52950048e8

The workflow ID is the ``osmo.workflow_name`` value followed by ``-`` and a number. OSMO increases
the number with every workflow submitted under that name, by any user, so your ID will likely end
in a different number. You need this ID to download the results.

In the OSMO dashboard, you can view the workflow and its runs:

.. figure:: ../../../images/teaser_page/multinode_evaluation/multinode_evaluation.png
   :width: 100%
   :alt: OSMO workflow view of a multi-node Arena experiment with parallel arena-run groups
   :align: center

   An OSMO workflow for a multi-node Arena Experiment. Each ``arena-run`` group runs an experiment
   runner and a policy server in parallel; a final collect task gathers the results.


Viewing the Results
-------------------

If every Run fails, the workflow ends ``FAILED``. If only some Runs fail, it ends ``COMPLETED``. In
both cases the ``collect-experiment-outputs`` task uploads the Experiment output, and the report lists
each failed Run with its exit code. To see a Run's error, open the log of its ``experiment-runner-<N>``
task, where ``<N>`` is the Run's position under ``runs``, counting from 0. That task shows
``COMPLETED`` even when its Run failed, so that the collect task still runs.

To view the results, we first need to download the results.

- use the GUI to navigate to the ``collect-experiment-outputs`` task
- click on the task to view its details
- click on the ``Logs`` button
- scroll to the bottom of the logs and you will see the path to the upload bucket
  e.g. ``Uploaded swift://pdx.s8k.io/AUTH_team-isaac/isaaclab_arena/workflows/robolab_2tasks_pi_and_cosmos_100ep-1``
- download the experiment data from that path:

.. code-block:: bash

   osmo data download <UPLOADED_PATH> <PATH_TO_DOWNLOAD_FOLDER>

``<UPLOADED_PATH>`` is your ``osmo.output_url`` with ``{{workflow_id}}`` replaced by the workflow ID
printed at submission.

To view the experiment results, double click on the ``index.html`` file in the downloaded folder.
This will open the results in your browser.

The results of the evaluation can also be plotted as a grouped success-rate bar chart. Point the
plotting script at the downloaded folder and list the policy suffixes present in the Run names:

.. code-block:: bash

   python -m isaaclab_arena.visualization.plot_success_rates \
     <PATH_TO_DOWNLOAD_FOLDER> \
     --policies pi0 cosmos \
     --output <PATH_TO_DOWNLOAD_FOLDER>/success_rates.png

The script reads every ``episode_results`` file below the folder and groups the bars by task,
where each task name is a Run name with its ``_pi0`` or ``_cosmos`` suffix removed. This produces
a plot like:

.. figure:: ../../../images/robolab_20tasks_pi_vs_cosmos_100ep.png
   :width: 100%
   :alt: OSMO workflow view of a multi-node Arena experiment with parallel arena-run groups
   :align: center

   The results of an evaluation of ``pi0.5`` and ``cosmos-action-edge`` policies on 20 robolab tasks.
   The experiment was run on a cluster of L40 nodes using the Arena
   experiment configuration file ``robolab_20_tasks_pi0_and_cosmos.yaml``.

*Note that the results are subject to multiple sources of randomness, so your results will not be exactly the same.*



Large-scale Sensitivity Analysis
--------------------------------

In :doc:`Sensitivity Analysis <../sensitivity_analysis/sensitivity_analysis>` we covered how to run sensitivity analysis on a single-node evaluation.
However, sensitivity analysis typically requires many rollouts to produce an accurate estimate, so it is a good candidate for multi-node execution.
Here we show how to run sensitivity analysis using multiple compute nodes.

To run ``pi0.5`` with the wrist camera extrinsics variations enabled run:

.. code-block:: bash

   python -m osmo.submit_arena_experiment \
     --experiment_cfg isaaclab_arena_environments/robolab/experiment_configs/robolab_20_tasks_pi0.yaml \
     osmo.pool=isaac-dev-l40-03 \
     osmo.platform=ovx-l40 \
     'osmo.output_url="swift://pdx.s8k.io/AUTH_team-isaac/isaaclab_arena/workflows/{{workflow_id}}"' \
     osmo.workflow_name=robolab_20tasks_pi_extrinsics \
     experiment_cfg.shared.variations.droid_abs_joint_pos.camera_extrinsics_wrist_camera.enabled=true

As for the first submission, replace the pool, platform and ``osmo.output_url`` with your own values. If you built your
own images, add ``experiment_runner.image`` and ``policy_servers.pi0_remote.image`` from :ref:`osmo-before-you-submit`.

Download the results as described above:

.. code-block:: bash

   osmo data download <UPLOADED_PATH> <PATH_TO_DOWNLOAD_FOLDER>

Here the workflow ID in ``<UPLOADED_PATH>`` starts with ``robolab_20tasks_pi_extrinsics-``.

To analyze the results, for sensitivity to camera extrinsics variations, run:

.. code-block:: bash

   python -m isaaclab_arena.analysis.sensitivity.generate_report \
     --outcome success \
     --factors droid_abs_joint_pos.camera_extrinsics_wrist_camera \
     --output <PATH_TO_DOWNLOAD_FOLDER>/camera_extrinsics_sensitivity_report.png \
     --episode_results <PATH_TO_DOWNLOAD_FOLDER>/banana_in_bowl_pi0/episode_results_rebuild0.jsonl

Each Run writes its own ``episode_results_rebuild0.jsonl`` under
``<PATH_TO_DOWNLOAD_FOLDER>/<run_name>/``. Replace ``banana_in_bowl_pi0`` with the Run
you want to analyze.

For our experiment, the sensitivity analysis report looks like this:

.. figure:: ../../../images/multinode_sensitivty_results_pi0_100_episodes.png
   :width: 100%
   :alt: Sensitivity analysis report for camera extrinsics variations
   :align: center

   Sensitivity analysis report for camera extrinsics variations for the ``pi0.5`` policy on the ``banana_in_bowl`` task.

.. note::

  Running sensitivity analysis on multi-policy runs is not yet supported.
  We're working on supporting this in the future on ``main``.
  Reach out at `Isaac Lab Arena Issues <https://github.com/isaac-sim/IsaacLab-Arena/issues>`_ if you need this now.


Adjust the Experiment at submission time
----------------------------------------

You can adjust an Experiment at submission time without editing its YAML file. OSMO nests the
Experiment below ``experiment_cfg``, so Experiment override paths start with that prefix.

To inspect the effective Run values and submission settings, use the ``--list_overrides`` flag.
Shared values have already been expanded into the Runs in this output; inspect the Experiment YAML
to see which paths are declared below ``shared``.

.. code-block:: bash

   python -m osmo.submit_arena_experiment \
     --experiment_cfg isaaclab_arena_environments/robolab/experiment_configs/robolab_20_tasks_pi0_and_cosmos.yaml \
     --list_overrides

For example, to shorten every Run to four episodes, override the value declared below ``shared``:

.. code-block:: bash

   python -m osmo.submit_arena_experiment \
     --experiment_cfg isaaclab_arena_environments/robolab/experiment_configs/robolab_20_tasks_pi0_and_cosmos.yaml \
     experiment_cfg.shared.rollout_limit.num_episodes=4

To shorten only the banana in bowl ``pi0.5`` Run to four episodes:

.. code-block:: bash

   python -m osmo.submit_arena_experiment \
     --experiment_cfg isaaclab_arena_environments/robolab/experiment_configs/robolab_20_tasks_pi0_and_cosmos.yaml \
     experiment_cfg.runs.banana_in_bowl_pi0.rollout_limit.num_episodes=4

Of particular note is the ability to override the way the experiment is executed.
Overrides prefixed with ``osmo.`` set the workflow's scheduling and per-Run resources, and the image overrides
choose the containers. The most common ones are:

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Override
     - Default
     - Meaning
   * - ``osmo.workflow_name``
     - ``arena-workflow``
     - Name the workflow appears under in OSMO.
   * - ``osmo.pool``
     - ``isaac-dev-l40s-04``
     - Target compute pool.
   * - ``osmo.platform``
     - ``ovx-l40s``
     - Hardware platform requested for each Run.
   * - ``osmo.labels``
     - ``[workstreams=isaac_lab_arena]``
     - OSMO labels attached to the workflow, as ``key=value`` entries.
       Replace them with ``'osmo.labels=["team=robotics","project=alpha"]'`` or clear them with ``'osmo.labels=[]'``.
   * - ``osmo.gpus``
     - ``1``
     - GPUs requested per Run.
   * - ``osmo.cpus``
     - ``15``
     - CPU cores requested per Run.
   * - ``osmo.memory``
     - ``120Gi``
     - Memory requested per Run.
   * - ``osmo.storage``
     - ``200Gi``
     - Storage requested per Run.
   * - ``osmo.output_url``
     - ``swift://pdx.s8k.io/...``
     - Storage URL for collected results, such as ``s3://`` or ``swift://``.
       Use ``{{workflow_id}}`` for a unique path per workflow.
   * - ``experiment_runner.image``
     - ``nvcr.io/nvstaging/isaac-amr/isaaclab_arena:latest``
     - Image of every Run and of the task that collects the results.
   * - ``policy_servers.<policy>.image``
     - One image per policy, listed by ``--list_overrides``
     - Image of the policy servers of that policy, for example ``policy_servers.pi0_remote.image``.

Overrides prefixed with ``policy_server_osmo.`` (``pool``, ``platform``, ``cpus``, ``memory`` and
``storage``) set the workflow of a policy server that runs in its own workflow. Unset fields keep the
server type's defaults; its image is set with ``policy_servers.<policy>.image`` like any other server.
:doc:`DreamZero <../../development_team_internal/dreamzero>` shows an example.
