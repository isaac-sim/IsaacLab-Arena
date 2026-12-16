Kitchen Benchmark Catalog
=========================

The kitchen benchmark contains 67 DROID tasks defined as environment graph
YAML specs under ``isaaclab_arena_environments/kitchen_bench/``.
π0.5 (``pi05_droid_jointpos``, DROID adapter) was evaluated on 100 episodes per
environment: the original 42 environments on October 28, 2026, the eight
additional appliance environments on October 29–30, 2026, and the nine
``kitchen_bench_spatial_*`` placement environments on November 22, 2026. The
eight ``kitchen_bench_press_*`` button environments were evaluated on 10 episodes
per environment on November 27, 2026. The lemon and orange shelf-to-plate
environments were re-evaluated on 100 episodes on December 7, 2026, after their
layouts changed.

.. list-table:: Task categories
   :header-rows: 1
   :widths: 60 15 25

   * - Task category
     - Number of tasks
     - pi0.5 success rate

   * - Open door
     - 9
     - 48.4%

   * - Press button
     - 10
     - 33.0%

   * - Turn knob
     - 11
     - 37.6%

   * - Single-object pick-and-place (container)
     - 18
     - 40.4%

   * - Multi-level pick-and-place
     - 3
     - 21.0%

   * - Multi-object pick-and-place
     - 3
     - 32.3%

   * - Spatial placement
     - 11
     - 39.2%

   * - Stacking
     - 2
     - 42.0%

   * - **Total**
     - **67**
     - **38.6%**

To run one of these environments, set ``environment.type`` in an
:doc:`Arena Experiment <../concepts/concept_arena_experiments>` Run to the path
of its spec. This command runs the open-fridge spec with the zero-action policy
in a Run named ``kitchen_bench``:

.. code-block:: bash

   python isaaclab_arena/evaluation/experiment_runner.py \
     --viz kit \
     runs.kitchen_bench.environment.type=isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_open_fridge.yaml \
     runs.kitchen_bench.policy.type=zero_action \
     runs.kitchen_bench.rollout_limit.num_steps=100

Replace the path with another spec from the table below to run that environment.
The Experiments in ``isaaclab_arena_environments/kitchen_bench/experiment_configs/``
evaluate π0.5 and Cosmos on several specs. They need running policy servers; see
:doc:`../concepts/policy/server_client_policies`.

Each row links to the source YAML and shows a Pi policy execution recorded from
the maintained DROID external camera. Rows are grouped by task category.

.. list-table::
   :header-rows: 1
   :widths: 20 30 12 38
   :class: kitchen-bench-catalog

   * - Task category
     - Environment graph YAML
     - pi0.5 success rate
     - Pi policy execution
   * - Open door
     - `kitchen_bench_lightwheel_open_cabinet_u_shaped_with_island_farmhouse2.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_open_cabinet_u_shaped_with_island_farmhouse2.yaml>`_
     - 12%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_open_cabinet_u_shaped_with_island_farmhouse2.gif
          :alt: Pi policy opening a cabinet in the U-shaped farmhouse kitchen
          :width: 100%
   * - Open door
     - `kitchen_bench_lightwheel_open_freezer_g_shaped_large_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_open_freezer_g_shaped_large_scandinavian.yaml>`_
     - 64%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_open_freezer_g_shaped_large_scandinavian.gif
          :alt: Pi policy opening the freezer in the G-shaped Scandinavian kitchen
          :width: 100%
   * - Open door
     - `kitchen_bench_lightwheel_open_fridge.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_open_fridge.yaml>`_
     - 59%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_open_fridge_pi.gif
          :alt: Pi policy opening the refrigerator in the Lightwheel kitchen
          :width: 100%
   * - Open door
     - `kitchen_bench_lightwheel_open_fridge_g_shaped_large_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_open_fridge_g_shaped_large_scandinavian.yaml>`_
     - 63%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_open_fridge_g_shaped_large_scandinavian.gif
          :alt: Pi policy opening the refrigerator in the G-shaped Scandinavian kitchen
          :width: 100%
   * - Open door
     - `kitchen_bench_lightwheel_open_fridge_u_shaped_with_island_farmhouse2.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_open_fridge_u_shaped_with_island_farmhouse2.yaml>`_
     - 71%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_open_fridge_u_shaped_with_island_farmhouse2.gif
          :alt: Pi policy opening the refrigerator in the U-shaped farmhouse kitchen
          :width: 100%
   * - Open door
     - `kitchen_bench_lightwheel_open_microwave.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_open_microwave.yaml>`_
     - 63%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_open_microwave_pi.gif
          :alt: Pi policy opening the microwave in the Lightwheel kitchen
          :width: 100%
   * - Open door
     - `kitchen_bench_lightwheel_open_microwave_g_shaped_large_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_open_microwave_g_shaped_large_scandinavian.yaml>`_
     - 18%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_open_microwave_g_shaped_large_scandinavian.gif
          :alt: Pi policy opening the microwave in the G-shaped Scandinavian kitchen
          :width: 100%
   * - Open door
     - `kitchen_bench_lightwheel_open_oven_g_shaped_large_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_open_oven_g_shaped_large_scandinavian.yaml>`_
     - 69%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_open_oven_g_shaped_large_scandinavian.gif
          :alt: Pi policy opening the oven in the G-shaped Scandinavian kitchen
          :width: 100%
   * - Open door
     - `kitchen_bench_lightwheel_open_right_microwave_l_shaped_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_open_right_microwave_l_shaped_scandinavian.yaml>`_
     - 17%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_open_right_microwave_l_shaped_scandinavian_pi05.gif
          :alt: Pi0.5 policy opening the right-wall microwave in the Scandinavian kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Press button
     - `kitchen_bench_lightwheel_press_left_toaster_cancel_button_g_shaped_large_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_press_left_toaster_cancel_button_g_shaped_large_scandinavian.yaml>`_
     - 8%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_press_left_toaster_cancel_button_g_shaped_large_scandinavian.gif
          :alt: Pi policy pressing the left toaster cancel button in the G-shaped Scandinavian kitchen
          :width: 100%
   * - Press button
     - `kitchen_bench_lightwheel_press_right_toaster_cancel_button_g_shaped_large_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_press_right_toaster_cancel_button_g_shaped_large_scandinavian.yaml>`_
     - 12%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_press_right_toaster_cancel_button_g_shaped_large_scandinavian.gif
          :alt: Pi policy pressing the right toaster cancel button in the G-shaped Scandinavian kitchen
          :width: 100%
   * - Press button
     - `kitchen_bench_press_blender_one_wall_coastal.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_press_blender_one_wall_coastal.yaml>`_
     - 10%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_press_blender_one_wall_coastal_pi05.gif
          :alt: Pi0.5 policy: Press the power button to the right of the blender's speed dial.
          :width: 100%

       Pi0.5, 4x speed.
   * - Press button
     - `kitchen_bench_press_toaster_oven_galley_industrial.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_press_toaster_oven_galley_industrial.yaml>`_
     - 60%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_press_toaster_oven_galley_industrial_pi05.gif
          :alt: Pi0.5 policy: Press the button below the timer knob on the right of the toaster oven's front panel.
          :width: 100%

       Pi0.5, 2x speed.
   * - Press button
     - `kitchen_bench_press_espresso_machine_u_shaped_modern1.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_press_espresso_machine_u_shaped_modern1.yaml>`_
     - 10%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_press_espresso_machine_u_shaped_modern1_pi05.gif
          :alt: Pi0.5 policy: Press the leftmost power button above the pressure gauge on the espresso machine.
          :width: 100%

       Pi0.5, 2x speed.
   * - Press button
     - `kitchen_bench_press_microwave_g_shaped_large_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_press_microwave_g_shaped_large_scandinavian.yaml>`_
     - 80%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_press_microwave_g_shaped_large_scandinavian_pi05.gif
          :alt: Pi0.5 policy: Press the large rectangular door-release button at the bottom right of the microwave.
          :width: 100%

       Pi0.5, 2x speed.
   * - Press button
     - `kitchen_bench_press_stand_mixer_g_shaped_farmhouse2.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_press_stand_mixer_g_shaped_farmhouse2.yaml>`_
     - 10%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_press_stand_mixer_g_shaped_farmhouse2_pi05.gif
          :alt: Pi0.5 policy: Press the head-lock button on the left side of the stand mixer.
          :width: 100%

       Pi0.5, 2x speed.
   * - Press button
     - `kitchen_bench_press_toaster053_g_shaped_rustic.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_press_toaster053_g_shaped_rustic.yaml>`_
     - 60%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_press_toaster053_g_shaped_rustic_pi05.gif
          :alt: Pi0.5 policy: Press the small cancel button beside the browning dial on the toaster.
          :width: 100%

       Pi0.5, 2x speed.
   * - Press button
     - `kitchen_bench_press_electric_kettle_one_wall_with_island_farmhouse1.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_press_electric_kettle_one_wall_with_island_farmhouse1.yaml>`_
     - 20%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_press_electric_kettle_one_wall_with_island_farmhouse1_pi05.gif
          :alt: Pi0.5 policy: Press the lid-release button on top of the kettle handle.
          :width: 100%

       Pi0.5, 2x speed.
   * - Press button
     - `kitchen_bench_press_coffee_machine108_u_shaped_with_island_farmhouse2.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_press_coffee_machine108_u_shaped_with_island_farmhouse2.yaml>`_
     - 60%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_press_coffee_machine108_u_shaped_with_island_farmhouse2_pi05.gif
          :alt: Pi0.5 policy: Press the right round button above the coffee dispenser.
          :width: 100%

       Pi0.5, 2x speed.
   * - Turn knob
     - `kitchen_bench_lightwheel_turn_oven_temperature_knob_g_shaped_large_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_turn_oven_temperature_knob_g_shaped_large_scandinavian.yaml>`_
     - 31%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_turn_oven_temperature_knob_g_shaped_large_scandinavian.gif
          :alt: Pi policy turning the oven temperature knob in the G-shaped Scandinavian kitchen
          :width: 100%
   * - Turn knob
     - `kitchen_bench_replicator_g_shape_turn_stand_mixer_knob.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_g_shape_turn_stand_mixer_knob.yaml>`_
     - 34%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_g_shape_turn_stand_mixer_knob_pi05.gif
          :alt: Pi0.5 policy turning the stand mixer speed knob in the G-shaped kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Turn knob
     - `kitchen_bench_lightwheel_turn_toaster_oven_timer_knob_l_shaped_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_turn_toaster_oven_timer_knob_l_shaped_scandinavian.yaml>`_
     - 39%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_turn_toaster_oven_timer_knob_l_shaped_scandinavian_pi05.gif
          :alt: Pi0.5 policy turning the toaster oven timer in the Scandinavian kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Turn knob
     - `kitchen_bench_turn_blender008_one_wall_coastal.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_turn_blender008_one_wall_coastal.yaml>`_
     - 33%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_turn_blender008_one_wall_coastal_pi05.gif
          :alt: Pi0.5 policy turning the blender speed dial in the coastal kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Turn knob
     - `kitchen_bench_turn_forgecad_air_fryer_galley_industrial.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_turn_forgecad_air_fryer_galley_industrial.yaml>`_
     - 13%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_turn_forgecad_air_fryer_galley_industrial_pi05.gif
          :alt: Pi0.5 policy turning the air fryer timer dial in the industrial kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Turn knob
     - `kitchen_bench_turn_palatial_toaster_u_shaped_modern1.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_turn_palatial_toaster_u_shaped_modern1.yaml>`_
     - 23%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_turn_palatial_toaster_u_shaped_modern1_pi05.gif
          :alt: Pi0.5 policy turning the toaster browning dial in the modern kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Turn knob
     - `kitchen_bench_turn_forgecad_toaster_g_shaped_rustic.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_turn_forgecad_toaster_g_shaped_rustic.yaml>`_
     - 51%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_turn_forgecad_toaster_g_shaped_rustic_pi05.gif
          :alt: Pi0.5 policy turning the toaster dial in the rustic kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Turn knob
     - `kitchen_bench_turn_toaster_oven001_u_shaped_with_island_farmhouse2.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_turn_toaster_oven001_u_shaped_with_island_farmhouse2.yaml>`_
     - 38%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_turn_toaster_oven001_u_shaped_with_island_farmhouse2_pi05.gif
          :alt: Pi0.5 policy turning the toaster oven temperature knob in the farmhouse kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Turn knob
     - `kitchen_bench_turn_blender003_l_shaped_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_turn_blender003_l_shaped_scandinavian.yaml>`_
     - 36%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_turn_blender003_l_shaped_scandinavian_pi05.gif
          :alt: Pi0.5 policy turning the blender speed dial in the Scandinavian kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Turn knob
     - `kitchen_bench_turn_stand_mixer003_g_shaped_large_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_turn_stand_mixer003_g_shaped_large_scandinavian.yaml>`_
     - 32%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_turn_stand_mixer003_g_shaped_large_scandinavian_pi05.gif
          :alt: Pi0.5 policy turning the stand mixer knob in the Scandinavian kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Turn knob
     - `kitchen_bench_turn_toaster002_one_wall_with_island_farmhouse1.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_turn_toaster002_one_wall_with_island_farmhouse1.yaml>`_
     - 84%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_turn_toaster002_one_wall_with_island_farmhouse1_pi05.gif
          :alt: Pi0.5 policy turning the toaster dial in the farmhouse kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Single-object pick-and-place (container)
     - `kitchen_bench_lightwheel_pick_and_place.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_pick_and_place.yaml>`_
     - 63%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_pick_and_place_pi.gif
          :alt: Pi policy placing mustard in a bowl in the Lightwheel kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_lightwheel_place_ladle_in_plate_g_shaped_large_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_place_ladle_in_plate_g_shaped_large_scandinavian.yaml>`_
     - 6%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_place_ladle_in_plate_g_shaped_large_scandinavian_pi.gif
          :alt: Pi policy placing a ladle in a plate in the G-shaped Scandinavian kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_lightwheel_place_lime_in_wooden_bowl_l_shaped_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_place_lime_in_wooden_bowl_l_shaped_scandinavian.yaml>`_
     - 5%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_place_lime_in_wooden_bowl_l_shaped_scandinavian_pi.gif
          :alt: Pi policy placing a lime in a wooden bowl in the L-shaped Scandinavian kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_lightwheel_place_pepsi_in_basket_u_shaped_with_island_farmhouse2.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_place_pepsi_in_basket_u_shaped_with_island_farmhouse2.yaml>`_
     - 24%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_place_pepsi_in_basket_u_shaped_with_island_farmhouse2_pi.gif
          :alt: Pi policy placing a Pepsi can in a basket in the U-shaped farmhouse kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_replicator_g_shape_banana_bowl.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_g_shape_banana_bowl.yaml>`_
     - 88%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_g_shape_banana_bowl_pi.gif
          :alt: Pi policy placing a banana in a bowl in the G-shaped kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_replicator_g_shape_bowl_sink.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_g_shape_bowl_sink.yaml>`_
     - 89%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_g_shape_bowl_sink_pi.gif
          :alt: Pi policy placing a bowl in the sink in the G-shaped kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_replicator_g_shape_mustard_bowl.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_g_shape_mustard_bowl.yaml>`_
     - 2%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_g_shape_mustard_bowl_pi.gif
          :alt: Pi policy placing mustard in a bowl in the G-shaped kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_replicator_l_island_banana_bowl.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_l_island_banana_bowl.yaml>`_
     - 57%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_l_island_banana_bowl_pi.gif
          :alt: Pi policy placing a banana in a bowl in the L-shaped island kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_replicator_l_island_bowl_sink.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_l_island_bowl_sink.yaml>`_
     - 0%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_l_island_bowl_sink_pi.gif
          :alt: Pi policy placing a bowl in the sink in the L-shaped island kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_replicator_l_island_mustard_bowl.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_l_island_mustard_bowl.yaml>`_
     - 8%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_l_island_mustard_bowl_pi.gif
          :alt: Pi policy placing mustard in a bowl in the L-shaped island kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_replicator_l_shape_banana_bowl.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_l_shape_banana_bowl.yaml>`_
     - 23%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_l_shape_banana_bowl_pi.gif
          :alt: Pi policy placing a banana in a bowl in the L-shaped kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_replicator_l_shape_bowl_sink.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_l_shape_bowl_sink.yaml>`_
     - 52%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_l_shape_bowl_sink_pi.gif
          :alt: Pi policy placing a bowl in the sink in the L-shaped kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_replicator_l_shape_mustard_bowl.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_l_shape_mustard_bowl.yaml>`_
     - 6%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_l_shape_mustard_bowl_pi.gif
          :alt: Pi policy placing mustard in a bowl in the L-shaped kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_replicator_peninsula_bowl_sink.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_peninsula_bowl_sink.yaml>`_
     - 95%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_peninsula_bowl_sink_pi.gif
          :alt: Pi policy placing a bowl in the sink in the peninsula kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_replicator_peninsula_mustard_bowl.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_peninsula_mustard_bowl.yaml>`_
     - 9%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_peninsula_mustard_bowl_pi.gif
          :alt: Pi policy placing mustard in a bowl in the peninsula kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_replicator_u_shape_banana_bowl.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_u_shape_banana_bowl.yaml>`_
     - 87%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_u_shape_banana_bowl_pi.gif
          :alt: Pi policy placing a banana in a bowl in the U-shaped kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_replicator_u_shape_bowl_sink.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_u_shape_bowl_sink.yaml>`_
     - 88%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_u_shape_bowl_sink_pi.gif
          :alt: Pi policy placing a bowl in the sink in the U-shaped kitchen
          :width: 100%
   * - Single-object pick-and-place (container)
     - `kitchen_bench_replicator_u_shape_mustard_bowl.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_u_shape_mustard_bowl.yaml>`_
     - 26%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_u_shape_mustard_bowl_pi.gif
          :alt: Pi policy placing mustard in a bowl in the U-shaped kitchen
          :width: 100%
   * - Multi-level pick-and-place
     - `kitchen_bench_lightwheel_pick_lemon_shelf_on_plate_u_shaped_with_island_farmhouse2.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_pick_lemon_shelf_on_plate_u_shaped_with_island_farmhouse2.yaml>`_
     - 17%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_pick_lemon_shelf_on_plate_u_shaped_with_island_farmhouse2_pi05.gif
          :alt: Pi0.5 policy moving a lemon from the shelf to a plate in the U-shaped farmhouse kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Multi-level pick-and-place
     - `kitchen_bench_lightwheel_pick_orange_shelf_on_plate_u_shaped_with_island_farmhouse2.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_pick_orange_shelf_on_plate_u_shaped_with_island_farmhouse2.yaml>`_
     - 19%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_pick_orange_shelf_on_plate_u_shaped_with_island_farmhouse2_pi05.gif
          :alt: Pi0.5 policy moving an orange from the shelf to a plate in the U-shaped farmhouse kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Multi-level pick-and-place
     - `kitchen_bench_lightwheel_pick_apple_shelf_in_bowl_u_shaped_with_island_farmhouse2.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_pick_apple_shelf_in_bowl_u_shaped_with_island_farmhouse2.yaml>`_
     - 27%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_pick_apple_shelf_in_bowl_u_shaped_with_island_farmhouse2_pi05.gif
          :alt: Pi0.5 policy moving an apple from the shelf to a red bowl in the farmhouse kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Multi-object pick-and-place
     - `kitchen_bench_lightwheel_place_bananas_in_wooden_bowl_u_shaped_with_island_farmhouse2.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_place_bananas_in_wooden_bowl_u_shaped_with_island_farmhouse2.yaml>`_
     - 22%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_place_bananas_in_wooden_bowl_u_shaped_with_island_farmhouse2_pi.gif
          :alt: Pi policy placing bananas in a wooden bowl in the U-shaped farmhouse kitchen
          :width: 100%
   * - Multi-object pick-and-place
     - `kitchen_bench_replicator_g_shape_banana_and_orange_in_bowl.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_g_shape_banana_and_orange_in_bowl.yaml>`_
     - 21%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_g_shape_banana_and_orange_in_bowl_pi05.gif
          :alt: Pi0.5 policy placing a banana and an orange into a wooden bowl in the G-shaped kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Multi-object pick-and-place
     - `kitchen_bench_lightwheel_place_three_fruits_in_wooden_bowl_l_shaped_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_place_three_fruits_in_wooden_bowl_l_shaped_scandinavian.yaml>`_
     - 54%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_place_three_fruits_in_wooden_bowl_l_shaped_scandinavian_pi05.gif
          :alt: Pi0.5 policy placing a lime, lemon, and apple into a wooden bowl in the Scandinavian kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Spatial placement
     - `kitchen_bench_replicator_g_shape_banana_in_left_bowl.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_g_shape_banana_in_left_bowl.yaml>`_
     - 36%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_g_shape_banana_in_left_bowl_pi05.gif
          :alt: Pi0.5 policy placing a banana into the left red bowl in the G-shaped kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Spatial placement
     - `kitchen_bench_replicator_peninsula_soup_in_far_bowl.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_peninsula_soup_in_far_bowl.yaml>`_
     - 25%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_peninsula_soup_in_far_bowl_pi05.gif
          :alt: Pi0.5 policy placing a soup can into the farther red bowl in the peninsula kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Spatial placement
     - `kitchen_bench_spatial_apple_in_right_bowl_g_shape.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_spatial_apple_in_right_bowl_g_shape.yaml>`_
     - 75.0%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_spatial_apple_in_right_bowl_g_shape_pi05.gif
          :alt: Pi0.5 placing an apple in the right bowl in the G-shaped kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Spatial placement
     - `kitchen_bench_spatial_bagel_on_plate_left_of_mug_l_island.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_spatial_bagel_on_plate_left_of_mug_l_island.yaml>`_
     - 22.0%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_spatial_bagel_on_plate_left_of_mug_l_island_pi05.gif
          :alt: Pi0.5 placing a bagel on the plate to the left of the mug in the L-island kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Spatial placement
     - `kitchen_bench_spatial_lemon_on_near_plate_peninsula.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_spatial_lemon_on_near_plate_peninsula.yaml>`_
     - 80.0%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_spatial_lemon_on_near_plate_peninsula_pi05.gif
          :alt: Pi0.5 placing a lemon on the nearer plate in the peninsula kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Spatial placement
     - `kitchen_bench_spatial_lime_in_bowl_between_landmarks_coastal.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_spatial_lime_in_bowl_between_landmarks_coastal.yaml>`_
     - 25.0%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_spatial_lime_in_bowl_between_landmarks_coastal_pi05.gif
          :alt: Pi0.5 placing a lime in the bowl between the mug and mustard bottle in the coastal kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Spatial placement
     - `kitchen_bench_spatial_orange_in_front_right_bowl_l_island.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_spatial_orange_in_front_right_bowl_l_island.yaml>`_
     - 92.0%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_spatial_orange_in_front_right_bowl_l_island_pi05.gif
          :alt: Pi0.5 placing an orange in the front-right of four bowls in the L-island kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Spatial placement
     - `kitchen_bench_spatial_orange_in_back_right_bowl_l_island.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_spatial_orange_in_back_right_bowl_l_island.yaml>`_
     - 1.0%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_spatial_orange_in_back_right_bowl_l_island_pi05.gif
          :alt: Pi0.5 placing an orange in the back-right of four bowls in the L-island kitchen
          :width: 100%

       Pi0.5, 3x speed.
   * - Spatial placement
     - `kitchen_bench_spatial_pepper_in_middle_bowl_scandinavian.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_spatial_pepper_in_middle_bowl_scandinavian.yaml>`_
     - 12.0%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_spatial_pepper_in_middle_bowl_scandinavian_pi05.gif
          :alt: Pi0.5 placing a pepper in the middle bowl in the Scandinavian kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Spatial placement
     - `kitchen_bench_spatial_sponge_on_tray_behind_plate_u_shape.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_spatial_sponge_on_tray_behind_plate_u_shape.yaml>`_
     - 63.0%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_spatial_sponge_on_tray_behind_plate_u_shape_pi05.gif
          :alt: Pi0.5 placing a sponge on the tray behind the plate in the U-shaped kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Spatial placement
     - `kitchen_bench_spatial_red_onion_in_bowl_nearest_pepper_farmhouse.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_spatial_red_onion_in_bowl_nearest_pepper_farmhouse.yaml>`_
     - 0.0%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_spatial_red_onion_in_bowl_nearest_pepper_farmhouse_pi05.gif
          :alt: Pi0.5 placing the red onion in the far bowl instead of the bowl nearest the pepper in the farmhouse kitchen
          :width: 100%

       Pi0.5 failure: the onion goes in the far bowl, 2x speed.
   * - Stacking
     - `kitchen_bench_replicator_g_shape_mustard_on_wooden_block.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_g_shape_mustard_on_wooden_block.yaml>`_
     - 37%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_replicator_g_shape_mustard_on_wooden_block_pi05.gif
          :alt: Pi0.5 policy placing a mustard bottle onto a wooden block in the G-shaped kitchen
          :width: 100%

       Pi0.5, 2x speed.
   * - Stacking
     - `kitchen_bench_lightwheel_stack_soup_on_cracker_box_one_wall_coastal.yaml <https://github.com/isaac-sim/IsaacLab-Arena/blob/main/isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_stack_soup_on_cracker_box_one_wall_coastal.yaml>`_
     - 47%
     - .. image:: ../../images/kitchen_bench/kitchen_bench_lightwheel_stack_soup_on_cracker_box_one_wall_coastal_pi05.gif
          :alt: Pi0.5 policy placing a soup can onto a cracker box in the coastal kitchen
          :width: 100%

       Pi0.5, 2x speed.
