# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for dependency checks without requiring a simulator."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from check_dependency_versions import locked_versions, main, version_differences


class TestDependencyVersions(unittest.TestCase):
    def test_hydra_regression_is_a_failure(self):
        differences, failures = version_differences({"hydra-core": "1.3.8"}, {"hydra-core": "1.4.0.dev10"}, set())
        self.assertEqual(differences, ["hydra-core: native lock 1.3.8, installed 1.4.0.dev10"])
        self.assertEqual(failures, differences)

    def test_matching_prerelease_passes(self):
        self.assertEqual(
            version_differences({"hydra-core": "1.4.0.dev10"}, {"hydra-core": "1.4.0.dev10"}, set()), ([], [])
        )

    def test_other_shared_differences_are_informational(self):
        differences, failures = version_differences({"pandas": "2.2.3"}, {"pandas": "3.0.5"}, set())
        self.assertEqual(differences, ["pandas: native lock 2.2.3, installed 3.0.5"])
        self.assertEqual(failures, [])

    def test_missing_optional_packages_are_ignored(self):
        self.assertEqual(version_differences({"isaacsim-kernel": "6.2.0"}, {}, set()), ([], []))

    def test_missing_critical_package_fails(self):
        _, failures = version_differences({"newton": "1.6.1"}, {}, set())
        self.assertEqual(failures, ["newton: native lock 1.6.1, installed missing"])

    def test_exception_applies_only_to_the_named_package(self):
        differences, failures = version_differences(
            {"numpy": "2.3.1", "torch": "2.11.0"},
            {"numpy": "2.5.1", "torch": "2.10.0"},
            {"numpy"},
        )
        self.assertEqual(len(differences), 2)
        self.assertEqual(failures, ["torch: native lock 2.11.0, installed 2.10.0"])

    def test_markers_and_non_registry_sources(self):
        requirements = (
            "hydra-core==1.4.0.dev10\n"
            "Some_Package==2 ; python_version < '2'\n"
            "Other_Package==3\n"
            "git-package @ git+https://example.com/repo.git@abc123\n"
        )
        self.assertEqual(locked_versions(requirements), {"hydra-core": "1.4.0.dev10", "other-package": "3"})

    def test_first_distribution_is_not_hidden_by_a_later_matching_copy(self):
        distributions = [
            SimpleNamespace(metadata={"Name": "hydra-core"}, version=version) for version in ("1.3.8", "1.4.0.dev10")
        ]
        with (
            patch("sys.argv", ["check_dependency_versions.py"]),
            patch("check_dependency_versions.subprocess.check_output", return_value="hydra-core==1.4.0.dev10"),
            patch("check_dependency_versions.metadata.distributions", return_value=distributions),
            patch("builtins.print"),
            self.assertRaisesRegex(AssertionError, "hydra-core: native lock 1.4.0.dev10, installed 1.3.8"),
        ):
            main()


if __name__ == "__main__":
    unittest.main()
