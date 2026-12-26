Policy Post-Training
--------------------

This workflow covers post-training an example policy using the generated dataset,
here we use `GR00T N1.6 <https://research.nvidia.com/labs/gear/gr00t-n1_6/>`_ as the base model.

Use the Arena runtime for dataset download and LeRobot conversion. Run GR00T
finetuning from the native Isaac-GR00T ``uv`` environment in ``submodules/Isaac-GR00T``,
not from the Arena runtime.

:runtime_setup_tabs:

Once the runtime is ready, set the dataset and models directories.

.. code-block:: bash

   export DATASET_DIR="$HOME/datasets/isaaclab_arena/locomanipulation_tutorial"
   export MODELS_DIR="$HOME/models/isaaclab_arena/locomanipulation_tutorial"

Note that this tutorial assumes that you've completed the
:doc:`preceding step (Data Generation) <step_3_data_generation>` or downloaded the pre-generated dataset.

.. dropdown:: Download Pre-generated Dataset (skip preceding steps)
   :animate: fade-in

   These commands can be used to download the mimic-generated HDF5 dataset ready for policy post-training,
   such that the preceding steps can be skipped.

   To download run:

   .. code-block:: bash

      hf download \
         nvidia/Arena-G1-Loco-Manipulation-Task \
         arena_g1_loco_manipulation_dataset_generated.hdf5 \
         --repo-type dataset \
         --revision arena_v0.2_lab_v3.0 \
         --local-dir $DATASET_DIR

Step 1: Convert to LeRobot Format
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

GR00T N1.6 requires the dataset to be in LeRobot format.
We provide a script to convert from the IsaacLab Mimic generated HDF5 dataset to LeRobot format.
Note that this conversion step can be skipped by downloading the pre-converted LeRobot format dataset.

.. dropdown:: Download Pre-converted LeRobot Dataset (skip conversion step)
   :animate: fade-in

   These commands can be used to download the pre-converted LeRobot format dataset,
   such that the conversion step can be skipped.

   To download run:

   .. code-block:: bash

      hf download \
         nvidia/Arena-G1-Loco-Manipulation-Task \
         --include lerobot/* \
         --repo-type dataset \
         --revision arena_v0.2_lab_v3.0 \
         --local-dir $DATASET_DIR/arena_g1_loco_manipulation_dataset_generated

   If you download this dataset, you can skip the conversion step below and continue to the next step.

The converter calls ``ffprobe``, which the Docker container already provides. On a native host,
install it first if it is missing:

.. code-block:: bash

   sudo apt-get install -y ffmpeg

Convert the HDF5 dataset to LeRobot format for policy post-training:

.. code-block:: bash

   python isaaclab_arena_policies/isaaclab_arena_gr00t/lerobot/convert_hdf5_to_lerobot.py \
     --yaml_file isaaclab_arena_policies/isaaclab_arena_gr00t/lerobot/config/g1_locomanip_config.yaml


This creates a folder ``$DATASET_DIR/arena_g1_loco_manipulation_dataset_generated/lerobot`` containing parquet files with states/actions,
MP4 camera recordings, and dataset metadata.
If the converter skips a trajectory it cannot load, the exported episodes still have consecutive indices
starting at zero. The converter writes a single training split covering all exported episodes in
``meta/info.json``, replacing any split ranges in the template. The chunk count includes the last partial chunk.
Conversion fails if no trajectory can be converted.

The converter is controlled by a config file at ``isaaclab_arena_policies/isaaclab_arena_gr00t/lerobot/config/g1_locomanip_config.yaml``.

.. dropdown:: Configuration file (``g1_locomanip_config.yaml``)
   :animate: fade-in

   .. code-block:: yaml

      # Input/Output paths
      data_root: ~/datasets/isaaclab_arena/locomanipulation_tutorial
      hdf5_name: "arena_g1_loco_manipulation_dataset_generated.hdf5"

      # Task description
      language_instruction: "Pick up the brown box and place it in the blue bin"
      task_index: 2

      # Data field mappings
      state_name_sim: "robot_joint_pos"
      action_name_sim: "processed_actions"
      pov_cam_name_sim: "robot_head_cam"

      # Output configuration
      fps: 50
      chunks_size: 1000


Step 2: Post-train Policy
^^^^^^^^^^^^^^^^^^^^^^^^^

We post-train the GR00T N1.6 policy on the task.

The GR00T N1.6 policy has 3 billion parameters so post-training is an expensive operation.
We provide one post-training option, 8 GPUs with 48GB memory, to achieve the best quality.

.. note::

   Blackwell GPUs with compute capability ``sm_120`` require CUDA 12.8 or newer. The
   `GR00T environment setup guide <https://github.com/NVIDIA/Isaac-GR00T/blob/e29d8fc50b0e4745120ae3fb72447986fe638aa6/README.md#set-up-the-environment>`_
   specifies CUDA 12.8 and ``pytorch-cu128`` for RTX 5090 systems.

Training takes approximately 4-8 hours on 8x L40s GPUs.

Compute Requirements:

- **GPUs:** 8x with at least 48 GB VRAM each (e.g. L40s, GB200, etc.)
- **System RAM:** 512 GB or more recommended — multi-GPU training with large batch sizes
  and multiple dataloader workers requires substantial host memory

.. note::

   If your system has less RAM or fewer GPUs, you can reduce ``global_batch_size`` and
   ``dataloader_num_workers`` to fit your hardware. Training will still work but will take
   longer to converge.

Training Configuration:

- **Base Model:** GR00T-N1.6-3B (foundation model)
- **Tuned Modules:** Visual backbone, projector, diffusion model
- **Frozen Modules:** LLM (language model)
- **Batch Size:** 96 (adjust based on GPU memory)
- **Training Steps:** 20,000

To post-train the policy, open another terminal, separate from the Arena runtime,
and ``cd`` to ``submodules/Isaac-GR00T``. Set up GR00T's native ``uv`` environment by following
the `GR00T environment setup guide <https://github.com/NVIDIA/Isaac-GR00T/blob/e29d8fc50b0e4745120ae3fb72447986fe638aa6/README.md#set-up-the-environment>`_,
then run the finetuning command below. The paths assume the default ``$HOME/datasets`` and
``$HOME/models`` locations; adjust them if you use other directories.

.. code-block:: bash

   uv run python -m torch.distributed.run --nproc_per_node=8 --standalone \
     gr00t/experiment/launch_finetune.py \
     --dataset-path ~/datasets/isaaclab_arena/locomanipulation_tutorial/arena_g1_loco_manipulation_dataset_generated/lerobot \
     --output-dir ~/models/isaaclab_arena/locomanipulation_tutorial \
     --modality-config-path ../../isaaclab_arena_policies/isaaclab_arena_gr00t/embodiments/g1/g1_sim_wbc_data_config.py \
     --global-batch-size 96 \
     --max-steps 20000 \
     --num-gpus 8 \
     --save-steps 5000 \
     --save-total-limit 5 \
     --base-model-path nvidia/GR00T-N1.6-3B \
     --no-tune-llm \
     --tune-visual \
     --tune-projector \
     --tune-diffusion-model \
     --dataloader-num-workers 16 \
     --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
     --embodiment-tag NEW_EMBODIMENT


If you have less powerful GPUs, please see the `GR00T fine-tuning recommendations <https://github.com/NVIDIA/Isaac-GR00T/blob/e29d8fc50b0e4745120ae3fb72447986fe638aa6/README.md#recommended-fine-tuning-configuration>`_
for information on how to adjust the training configuration to your hardware, to achieve
the best results. We recommend fine-tuning the visual backbone, projector, and diffusion model for better results.
