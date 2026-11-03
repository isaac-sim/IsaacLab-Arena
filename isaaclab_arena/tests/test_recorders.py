# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from isaaclab_arena.terms.recorders import make_trajectory_recorder_terms_cfg

TRAJECTORY_TERM_NAMES = (
    "record_initial_state",
    "record_post_step_states",
    "record_pre_step_actions",
    "record_post_step_processed_actions",
    "record_episode_id",
    "record_gripper_state",
)


def test_trajectory_terms_cfg_has_all_terms():
    terms_cfg = make_trajectory_recorder_terms_cfg()

    for term_name in TRAJECTORY_TERM_NAMES:
        assert getattr(terms_cfg, term_name, None) is not None, f"missing trajectory term {term_name}"
    assert terms_cfg.record_end_effector_poses_0.frame_transformer_name == "ee_frame"
    assert terms_cfg.record_end_effector_poses_0.asset_name == "robot"


def test_single_frame_transformer_adds_one_end_effector_poses_term():
    terms_cfg = make_trajectory_recorder_terms_cfg({"left_ee_frame": "left_arm"})

    assert terms_cfg.record_end_effector_poses_0.frame_transformer_name == "left_ee_frame"
    assert terms_cfg.record_end_effector_poses_0.asset_name == "left_arm"
    assert not hasattr(terms_cfg, "record_end_effector_poses_1")


def test_multiple_frame_transformers_on_one_articulation_share_it():
    terms_cfg = make_trajectory_recorder_terms_cfg({"left_ee_frame": "robot", "right_ee_frame": "robot"})

    assert terms_cfg.record_end_effector_poses_0.frame_transformer_name == "left_ee_frame"
    assert terms_cfg.record_end_effector_poses_1.frame_transformer_name == "right_ee_frame"
    assert terms_cfg.record_end_effector_poses_0.asset_name == "robot"
    assert terms_cfg.record_end_effector_poses_1.asset_name == "robot"


def test_frame_transformers_on_separate_articulations_keep_their_own():
    terms_cfg = make_trajectory_recorder_terms_cfg({"left_ee_frame": "left_robot", "right_ee_frame": "right_robot"})

    assert terms_cfg.record_end_effector_poses_0.asset_name == "left_robot"
    assert terms_cfg.record_end_effector_poses_1.asset_name == "right_robot"


def test_poses_only_terms_keep_sensor_owners_and_leave_out_scene_wide_terms():
    terms_cfg = make_trajectory_recorder_terms_cfg(
        {"left_ee_frame": "left_robot", "right_ee_frame": "right_robot"}, poses_only=True
    )

    for term_name in TRAJECTORY_TERM_NAMES:
        assert not hasattr(terms_cfg, term_name), f"unexpected scene-wide term {term_name}"
    assert terms_cfg.record_end_effector_poses_0.frame_transformer_name == "left_ee_frame"
    assert terms_cfg.record_end_effector_poses_0.asset_name == "left_robot"
    assert terms_cfg.record_end_effector_poses_1.frame_transformer_name == "right_ee_frame"
    assert terms_cfg.record_end_effector_poses_1.asset_name == "right_robot"
