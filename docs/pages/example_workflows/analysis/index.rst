Evaluation
==========

Which tested environment conditions are associated with a policy's success? Arena's evaluation
workflows turn controlled evaluation sweeps into an answer. Vary factors such as camera pose,
lighting, object mass, or table material, record the outcome of each episode, then estimate a joint
posterior that highlights which factor values are associated with success or failure.

This walkthrough uses an OpenPI policy and varies its wrist-camera position. The
:doc:`Run an Evaluation <variations>` workflow records the episode results and presents them in an
HTML report. The :doc:`Sensitivity Analysis <../sensitivity_analysis/sensitivity_analysis>`
workflow then uses the same results to show which camera offsets were associated with success.
For deterministic comparisons across different parallel environment counts, follow
:doc:`Run an Evaluation with Recorded Variations <recorded_variations>`.
To discover manipulation mistakes in a completed evaluation and detect them in future policy runs,
see :doc:`Generate failure predicates from a cube evaluation <generate_failure_predicates>`.

:runtime_setup_tabs:

In another terminal on the host, start the OpenPI server from the repository root:

.. code-block:: bash

   ./isaaclab_arena_policies/isaaclab_arena_openpi/docker/run_openpi_server.sh

Leave the server running while you complete the evaluation workflow. You can stop it before
starting Sensitivity Analysis and Recorded Variations. For installation, model variants, and
server options, see
:doc:`../../quickstart/running_a_real_policy/openpi`.

Create the output directory used throughout this walkthrough:

.. code-block:: bash

   export CAMERA_SENSITIVITY_OUTPUT_DIR="$HOME/eval/camera_sensitivity_workflow"
   mkdir -p "${CAMERA_SENSITIVITY_OUTPUT_DIR}"

Arena requires the workflow directory to be empty.

.. toctree::
   :maxdepth: 1

   variations
   Sensitivity Analysis <../sensitivity_analysis/sensitivity_analysis>
   Multi-Node Evaluation <../multi_node_evaluation/multi_node_evaluation>
   Run an Evaluation with Recorded Variations <recorded_variations>
   generate_failure_predicates
