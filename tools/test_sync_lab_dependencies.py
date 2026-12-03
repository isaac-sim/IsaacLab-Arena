# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for inheriting Lab pins and detecting installed dependency drift without a simulator."""

import tomllib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sync_lab_dependencies import (
    active_requirements,
    installed_mismatches,
    main,
    project_with_lab_constraints,
    without_generated_constraints,
)

PROJECT = """[project]
name = "arena"
[tool.uv]
override-dependencies = ["numpy==2.3.1"]
constraint-dependencies = [
    # An intentional Arena constraint.
    "pandas==2.2.3",
]
prerelease = "if-necessary-or-explicit"
"""

LAB_EXPORT = """hydra-core==1.4.0.dev10 ; sys_platform == 'linux'
hydra-core==1.3.8 ; sys_platform == 'win32'
numpy==2.5.1
pandas==3.0.5
omegaconf==2.4.0
"""


class TestLabConstraints(unittest.TestCase):
    def test_inherits_lab_pins_with_explicit_arena_exceptions(self):
        text = project_with_lab_constraints(PROJECT, LAB_EXPORT, b"lab lock")
        settings = tomllib.loads(text)["tool"]["uv"]
        self.assertEqual(
            settings["constraint-dependencies"],
            ["pandas==2.2.3", "hydra-core==1.4.0.dev10", "omegaconf==2.4.0"],
        )
        self.assertEqual(settings["override-dependencies"], ["numpy==2.3.1"])

    def test_retains_authored_configuration_and_comments(self):
        text = project_with_lab_constraints(PROJECT, LAB_EXPORT, b"lab lock")
        self.assertEqual(without_generated_constraints(text), PROJECT)

    def test_generation_is_idempotent(self):
        text = project_with_lab_constraints(PROJECT, LAB_EXPORT, b"lab lock")
        self.assertEqual(project_with_lab_constraints(text, LAB_EXPORT, b"lab lock"), text)

    def test_updates_inherited_versions_after_lab_changes(self):
        text = project_with_lab_constraints(PROJECT, LAB_EXPORT, b"lab lock")
        updated = project_with_lab_constraints(text, LAB_EXPORT.replace("2.4.0", "2.4.1"), b"new lock")
        self.assertTrue('"omegaconf==2.4.1"' in updated)
        self.assertNotIn('"omegaconf==2.4.0"', updated)

    def test_a_new_explicit_exception_replaces_an_inherited_pin(self):
        text = project_with_lab_constraints(PROJECT, LAB_EXPORT, b"lab lock")
        text = text.replace('"numpy==2.3.1"', '"numpy==2.3.1", "omegaconf==2.3.1"')
        updated = project_with_lab_constraints(text, LAB_EXPORT, b"lab lock")
        constraints = tomllib.loads(updated)["tool"]["uv"]["constraint-dependencies"]
        self.assertNotIn("omegaconf==2.4.0", constraints)

    def test_detects_a_different_lab_lock_even_if_selected_versions_match(self):
        self.assertNotEqual(
            project_with_lab_constraints(PROJECT, LAB_EXPORT, b"old lock"),
            project_with_lab_constraints(PROJECT, LAB_EXPORT, b"new lock"),
        )

    def test_exception_names_are_canonicalized(self):
        project = PROJECT.replace("pandas==2.2.3", "Some_Package==1.0")
        text = project_with_lab_constraints(project, "some-package==2.0", b"lab lock")
        self.assertNotIn('"some-package==2.0"', text)

    def test_an_exception_for_another_platform_does_not_remove_the_linux_pin(self):
        project = PROJECT.replace("numpy==2.3.1", "numpy==2.3.1; sys_platform == 'win32'")
        text = project_with_lab_constraints(project, LAB_EXPORT, b"lab lock")
        self.assertTrue('"numpy==2.5.1"' in text)

    def test_duplicate_active_versions_are_rejected(self):
        with self.assertRaisesRegex(AssertionError, "Conflicting locked requirements for hydra-core"):
            active_requirements("hydra-core==1.3.8\nhydra-core==1.4.0.dev10\n")

    def test_requirements_only_for_other_platforms_are_omitted(self):
        requirements = active_requirements("windows-only==1 ; sys_platform == 'win32'\nlinux-only==2\n")
        self.assertEqual(set(requirements), {"linux-only"})

    def test_preserves_locked_git_sources(self):
        text = project_with_lab_constraints(PROJECT, "example @ git+https://example.com/repo.git@abc123", b"lock")
        self.assertTrue('"example @ git+https://example.com/repo.git@abc123"' in text)


class TestInstalledDependencies(unittest.TestCase):
    def test_accepts_matching_versions_including_prereleases(self):
        requirements = active_requirements("hydra-core==1.4.0.dev10\nomegaconf==2.4.0")
        self.assertEqual(installed_mismatches(requirements, {"hydra-core": "1.4.0.dev10", "omegaconf": "2.4.0"}), [])

    def test_identifies_the_original_docker_native_mismatch(self):
        requirements = active_requirements("hydra-core==1.4.0.dev10")
        errors = installed_mismatches(requirements, {"hydra-core": "1.3.8"})
        self.assertEqual(errors, ["hydra-core: installed 1.3.8, locked ==1.4.0.dev10"])

    def test_identifies_missing_dependencies(self):
        requirements = active_requirements("hydra-core==1.4.0.dev10")
        self.assertEqual(
            installed_mismatches(requirements, {}), ["hydra-core: missing (locked: hydra-core==1.4.0.dev10)"]
        )

    def test_base_image_exceptions_must_be_explicit(self):
        requirements = active_requirements("isaacsim-kernel==6.2.0\nhydra-core==1.4.0.dev10")
        installed = {"hydra-core": "1.4.0.dev10"}
        self.assertEqual(len(installed_mismatches(requirements, installed)), 1)
        self.assertEqual(installed_mismatches(requirements, installed, ("isaacsim",)), [])

    def test_checks_git_commits_instead_of_only_the_package_version(self):
        requirements = active_requirements("example @ git+https://example.com/repo.git@abc123")
        installed = {"example": "0.1"}
        source = {"example": {"vcs_info": {"commit_id": "abc123"}}}
        self.assertEqual(installed_mismatches(requirements, installed, installed_sources=source), [])
        source["example"]["vcs_info"]["commit_id"] = "old"
        self.assertEqual(
            installed_mismatches(requirements, installed, installed_sources=source),
            ["example: installed Git commit old, locked abc123"],
        )

    def test_does_not_hide_a_shadowing_base_image_distribution(self):
        distributions = [
            SimpleNamespace(metadata={"Name": "hydra-core"}, version=version, read_text=lambda _: None)
            for version in ("1.3.8", "1.4.0.dev10")
        ]
        with (
            patch("sys.argv", ["sync_lab_dependencies.py", "--check-installed"]),
            patch("sync_lab_dependencies.export_requirements", return_value="hydra-core==1.4.0.dev10"),
            patch("sync_lab_dependencies.metadata.distributions", return_value=distributions),
            self.assertRaisesRegex(AssertionError, "hydra-core: installed 1.3.8, locked ==1.4.0.dev10"),
        ):
            main()


if __name__ == "__main__":
    unittest.main()
