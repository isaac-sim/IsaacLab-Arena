DreamZero
=========

DreamZero is a World Action Model with a checkpoint fine-tuned on DROID
(``GEAR-Dreams/DreamZero-DROID``). Arena ships a thin WebSocket client
(``DreamZeroRemotePolicy``) that talks to a DreamZero inference server running remotely.

.. note::

   DreamZero inference requires an H100-class GPU. This guide starts the server
   on an OSMO cluster and runs Arena locally. `Evaluate on OSMO`_ runs both on OSMO.
   Before continuing, follow the :ref:`OSMO setup instructions <osmo-setup>` and
   identify an H100-capable pool. Replace ``isaac-dev-h100-01`` below with the name
   of that pool.

The setup uses two terminals: the **DreamZero server** (terminal 1, hosts the model remotely on OSMO)
and the **Arena Experiment Runner** (terminal 2, runs the simulation and exchanges observations
and actions with the server).

Terminal 1 — DreamZero server
------------------------------

**Start the prebuilt server on OSMO**

Arena provides a prebuilt server image with the DreamZero code and public
``GEAR-Dreams/DreamZero-DROID`` checkpoint. Submit the server workflow to the H100 pool:

.. code-block:: bash

   osmo workflow submit isaaclab_arena_policies/isaaclab_arena_dreamzero/docker/dreamzero_inference_server.yaml \
       --pool isaac-dev-h100-01 \
       --set port=5000

The command prints the workflow ID. Once its ``serve`` task is running, forward the
server port to your machine:

.. code-block:: bash

   osmo workflow port-forward <WORKFLOW_ID> serve --port 5000

Leave the port-forward command running. The workflow uses a single H100 GPU and serves
the baked checkpoint from ``/workspace/dreamzero/checkpoints/DreamZero-DROID``.

Terminal 2 — Experiment Runner
------------------------------

Arena includes a one-Run YAML configuration. It selects the environment, the DreamZero policy,
the language instruction, and a three-episode rollout:

.. dropdown:: Configuration file (``droid_pnp_dreamzero_experiment.yaml``)
   :animate: fade-in

   .. literalinclude:: ../../../isaaclab_arena_environments/experiment_configs/droid_pnp_dreamzero_experiment.yaml
      :language: yaml

The policy configuration uses ``localhost:5000`` by default, matching the port forward
from terminal 1.

**Run DreamZero closed-loop**

Open a second terminal, enter the Arena container with ``./docker/run_docker.sh``, and
start the rollout:

.. code-block:: bash

   python isaaclab_arena/evaluation/experiment_runner.py \
     --viz kit \
     --experiment_config isaaclab_arena_environments/experiment_configs/droid_pnp_dreamzero_experiment.yaml

The runner reads the other values from YAML and records the Run under the name
``droid_pnp_dreamzero``. Run headless by omitting ``--viz kit``.

Evaluate on OSMO
----------------

To run the whole evaluation on OSMO, submit the same Experiment from the root of the Arena
repository:

.. code-block:: bash

   python -m osmo.submit_arena_experiment \
     --experiment_cfg isaaclab_arena_environments/experiment_configs/droid_pnp_dreamzero_experiment.yaml \
     osmo.workflow_name=droid_pnp_dreamzero \
     osmo.pool=isaac-dev-l40-03 \
     osmo.platform=ovx-l40 \
     policy_server_osmo.pool=isaac-dev-h100-01

The DreamZero server needs an H100 GPU, and the simulation needs an RTX GPU such as an L40.
No pool offers both, so the command submits two workflows:

- ``droid_pnp_dreamzero-server-0`` runs the DreamZero server in the H100 pool set by
  ``policy_server_osmo.pool``.
- ``droid_pnp_dreamzero`` runs the Experiment Runner in the RTX pool set by ``osmo.pool``. The
  Experiment Runner reaches the server through ``osmo workflow port-forward`` and cancels the
  server workflow when the Run ends.

Replace the pool and platform names with those of your cluster. Each DreamZero Run gets its own
server workflow, named ``<osmo.workflow_name>-server-<run index>``. Change the server's resources
with ``policy_server_osmo.platform``, ``policy_server_osmo.cpus``, ``policy_server_osmo.memory`` and
``policy_server_osmo.storage``, and its image with ``policy_servers.dreamzero_remote.image``.

The Experiment Runner logs in to OSMO with the GENERIC credential ``osmo-token``. Its
``login_yaml_b64`` field holds your OSMO ``login.yaml``, base64-encoded. Create it once:

.. code-block:: bash

   base64 -w0 ~/.config/osmo/login.yaml > login_yaml_b64.txt
   osmo credential set osmo-token --type GENERIC --payload-file login_yaml_b64=login_yaml_b64.txt
   rm login_yaml_b64.txt

To use a credential with another name, add ``experiment_runner.osmo_token_credential=<name>``.

A server workflow keeps running until its own ``osmo.exec_timeout`` when its Experiment Runner
cannot cancel it:

- The Experiment workflow is cancelled while queued, so the Run never starts.
- The Experiment Runner task is killed before its exit handler runs.
- The Experiment Runner cannot log in to OSMO because the ``osmo-token`` credential is empty or not
  valid base64. The Run is recorded as failed, but the exit handler cannot authenticate to cancel
  the server workflow. The task log names the server workflow and the cancel command.

Cancel it with ``osmo workflow cancel <WORKFLOW_ID>``. When the Experiment workflow submission
fails, the command prints this for each server workflow it already submitted.
