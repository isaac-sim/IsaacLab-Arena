# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests that the relation solver's core imports only its own modules and its dependencies, so it runs without the
rest of Arena or Isaac Lab."""

import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from isaaclab_arena.tests.utils.constants import TestConstants

REPOSITORY_ROOT = Path(TestConstants.repo_root)
"""Root of the Arena checkout."""

ARENA_SIDE_RELATIONS_MODULES = (
    "isaaclab_arena.relations.geometry.background_collision_object",
    "isaaclab_arena.relations.geometry.passive_collision_objects",
    "isaaclab_arena.relations.physics_settle_params",
    "isaaclab_arena.relations.placement_asset",
    "isaaclab_arena.relations.relation_registration",
    "isaaclab_arena.relations.runtime",
)
"""Modules in isaaclab_arena/relations/ that use Arena assets or the simulator, with their submodules. The other
modules there belong to the core."""

CORE_UTILS_MODULES = (
    "isaaclab_arena.utils.bounding_box",
    "isaaclab_arena.utils.pose",
    "isaaclab_arena.utils.quaternion",
    "isaaclab_arena.utils.random",
    "isaaclab_arena.utils.trimesh",
    "isaaclab_arena.utils.yaw",
)
"""Modules in isaaclab_arena/utils/ that belong to the core."""

ANCESTOR_PACKAGES = ("isaaclab_arena", "isaaclab_arena.utils")
"""Packages that hold core modules without being part of the core; importing a core module runs their __init__.py."""

ALLOWED_NON_STANDARD_MODULES = (
    "numpy",
    "rerun",
    "torch",
    "trimesh",
    "warp",
)
"""Modules outside the standard library and Arena that the core may import, with their submodules."""

_PLACEMENT_WITHOUT_ISAAC_LAB_SCRIPT = """
import importlib
import json
import sys

# Any import of Isaac Lab or the optional rerun now raises ImportError.
sys.modules["isaaclab"] = None
sys.modules["rerun"] = None

from isaaclab_arena.relations.object_placer import ObjectPlacer
from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
from isaaclab_arena.relations.placeable_object import PlaceableObject
from isaaclab_arena.relations.relations import IsAnchor, On
from isaaclab_arena.utils.bounding_box import AxisAlignedBoundingBox
from isaaclab_arena.utils.pose import Pose


class Box(PlaceableObject):
    def __init__(self, name, size_xyz):
        super().__init__()
        self.name = name
        self._bounding_box = AxisAlignedBoundingBox(min_point=(0.0, 0.0, 0.0), max_point=size_xyz)

    def get_bounding_box(self):
        return self._bounding_box


table = Box("table", (1.0, 1.0, 0.1))
table.add_relation(IsAnchor())
table.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))
mug = Box("mug", (0.1, 0.1, 0.1))
mug.add_relation(On(table, clearance_m=0.01))

(result,) = ObjectPlacer(params=ObjectPlacerParams()).place(objects=[table, mug])
x, y, z = result.positions[mug]
assert result.success, result.validation_results
assert 0.0 <= x <= 0.9 and 0.0 <= y <= 0.9 and z >= 0.1, result.positions[mug]
# Placing objects loads only some core modules, so import the rest too.
for module in json.loads(sys.argv[1]):
    importlib.import_module(module)
print(json.dumps(sorted(name for name in sys.modules if name.split(".")[0] == "isaaclab_arena")))
"""


def _is_module_or_submodule(module: str, parent_module: str) -> bool:
    """Return whether a module is the parent module or one of its submodules."""
    return module == parent_module or module.startswith(parent_module + ".")


def _module_name(path: Path) -> str:
    """Return the dotted module name of a Python file in the checkout."""
    parts = path.relative_to(REPOSITORY_ROOT).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _get_core_files() -> list[Path]:
    """Return the Python files of the relation solver's core."""
    core_files = []
    for path in (REPOSITORY_ROOT / "isaaclab_arena" / "relations").rglob("*.py"):
        module = _module_name(path)
        if not any(_is_module_or_submodule(module, arena_module) for arena_module in ARENA_SIDE_RELATIONS_MODULES):
            core_files.append(path)
    for module in CORE_UTILS_MODULES:
        core_files.append(REPOSITORY_ROOT / (module.replace(".", "/") + ".py"))
    return sorted(core_files)


def _get_arena_module_file(name: str) -> Path | None:
    """Return the file of the longest dotted prefix of a name that is an Arena module, or None if there is none."""
    parts = name.split(".")
    for length in range(len(parts), 0, -1):
        module_path = REPOSITORY_ROOT.joinpath(*parts[:length])
        for path in (module_path.with_suffix(".py"), module_path / "__init__.py"):
            if path.is_file():
                return path
    return None


def _get_imported_names(path: Path) -> set[str]:
    """Return the names a file imports, at any scope, as absolute module or module.attribute names."""
    module = _module_name(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    imported_names = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            imported_names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported_module = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            imported_names.update(f"{imported_module}.{alias.name}" for alias in node.names)
    return imported_names


def _get_dynamic_import_uses(path: Path) -> list[str]:
    """Return where a file names __import__ or import_module, as file:line, including imports under another name."""
    uses = []
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Name):
            names = [node.id]
        elif isinstance(node, ast.Attribute):
            names = [node.attr]
        elif isinstance(node, ast.ImportFrom):
            names = [alias.name for alias in node.names]
        else:
            continue
        if any(name in ("__import__", "import_module") for name in names):
            uses.append(f"{path.relative_to(REPOSITORY_ROOT)}:{node.lineno}")
    return uses


def _is_allowed_import(name: str, core_files: set[Path]) -> bool:
    """Return whether the core may import a name: a core module, a standard-library module or a dependency."""
    if name.split(".")[0] == "isaaclab_arena":
        return _get_arena_module_file(name) in core_files
    if name.split(".")[0] in sys.stdlib_module_names:
        return True
    return any(_is_module_or_submodule(name, allowed_module) for allowed_module in ALLOWED_NON_STANDARD_MODULES)


def test_core_imports_only_core_modules_and_dependencies():
    core_files = _get_core_files()
    assert all(path.is_file() for path in core_files), [str(path) for path in core_files if not path.is_file()]
    disallowed_imports = []
    for path in core_files:
        for name in sorted(_get_imported_names(path)):
            if not _is_allowed_import(name, set(core_files)):
                disallowed_imports.append(f"{path.relative_to(REPOSITORY_ROOT)} imports {name}")
    assert not disallowed_imports, "The relation solver's core imports modules outside it:\n" + "\n".join(
        disallowed_imports
    )


def test_core_imports_modules_only_with_import_statements():
    dynamic_import_uses = [use for path in _get_core_files() for use in _get_dynamic_import_uses(path)]
    assert (
        not dynamic_import_uses
    ), "The relation solver's core imports modules dynamically, which the import check cannot follow:\n" + "\n".join(
        dynamic_import_uses
    )


def test_core_places_objects_without_isaac_lab_or_other_arena_modules():
    core_modules = sorted(_module_name(path) for path in _get_core_files())
    result = subprocess.run(
        [TestConstants.python_path, "-c", _PLACEMENT_WITHOUT_ISAAC_LAB_SCRIPT, json.dumps(core_modules)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    loaded_modules = json.loads(result.stdout.strip().splitlines()[-1])
    other_modules = [name for name in loaded_modules if name not in core_modules and name not in ANCESTOR_PACKAGES]
    assert not other_modules, f"Importing the core and placing objects loaded Arena modules outside it: {other_modules}"
