#!/usr/bin/env python3
from __future__ import annotations

# Import-surface hygiene tests.
#
# The goal here is not runtime behavior. The goal is to ensure lightweight
# helpers do not drag in optional heavy dependencies at import time.
import importlib
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_lightweight_package_imports_avoid_optional_runtime_dependencies() -> None:
    script = """
import builtins
import sys

sys.path.insert(0, '.')

real_import = builtins.__import__

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    root_name = name.split('.')[0]
    if root_name in {'warp', 'websockets', 'PIL'}:
        raise RuntimeError(f'blocked import: {name}')
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = guarded_import

import warpcraft.engine as engine
import warpcraft.engine.runtime_api as runtime_api
import warpcraft.env
import warpcraft.utils.ai_viewer
import warpcraft.utils.viewer_tuning as viewer_tuning
import warpcraft.utils.web_viewer
from warpcraft.engine.contracts import ActionStep
from warpcraft.utils.action_tensor_contract import ActionChannel

assert ActionStep is not None
assert ActionChannel is not None
assert engine.__spec__.submodule_search_locations is not None
assert hasattr(runtime_api, 'create_player')
assert hasattr(runtime_api, 'create_world')
assert hasattr(runtime_api, 'Environment')
assert hasattr(runtime_api, 'PlainEnvironment')
assert hasattr(runtime_api, 'step')
assert hasattr(runtime_api, 'render')
assert not hasattr(engine, 'create_player')
assert not hasattr(engine, 'create_world')
assert not hasattr(engine, 'SourceWorld')
assert not hasattr(engine, 'BuiltWorld')
assert not hasattr(engine, 'PreparedSourceWorld')
assert viewer_tuning.VIEWER_LOOK_DELTA_DEG > 0.0
print('ok')
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize(
    "module_name",
    [
        "warpcraft.env.escape_room_constants",
        "warpcraft.env.escape_room_factory",
        "warpcraft.env.escape_room_spec",
        "warpcraft.env.escape_room_task",
        "warpcraft.env.legacy_escape_room_spec",
        "warpcraft.env.many_rooms_factory",
        "warpcraft.env.many_rooms_spec",
        "warpcraft.env.many_rooms_task",
        "warpcraft.env.memory_maze_constants",
        "warpcraft.env.memory_maze_episode_bank",
        "warpcraft.env.memory_maze_factory",
        "warpcraft.env.memory_maze_task",
        "warpcraft.env.legacy_escape_room_factory",
        "warpcraft.env.legacy_escape_room_task",
    ],
)
def test_deleted_env_shim_modules_are_not_importable(module_name: str) -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module_name)


@pytest.mark.parametrize(
    "module_name",
    [
        "warpcraft.engine.env_runtime",
        "warpcraft.engine.env_spec",
        "warpcraft.engine.free_runtime_api",
        "warpcraft.engine.environment",
        "warpcraft.engine.world_api",
    ],
)
def test_deleted_engine_split_modules_are_not_importable(module_name: str) -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module_name)


def test_env_package_exports_plain_env_builder_names() -> None:
    envs = importlib.import_module("warpcraft.env")

    assert hasattr(envs, "create_escape_room")
    assert hasattr(envs, "create_legacy_escape_room")
    assert hasattr(envs, "create_boad")
    assert hasattr(envs, "create_many_rooms")
    assert hasattr(envs, "create_memory_maze")
    assert hasattr(envs, "create_new_memory_maze")
    assert not hasattr(envs, "build_many_rooms")
    assert not hasattr(envs, "DoorSpec")
    assert not hasattr(envs, "EscapeRoomSpec")
    assert not hasattr(envs, "LegacyEscapeRoomSpec")
    assert not hasattr(envs, "build_escape_room_spec")
    assert not hasattr(envs, "build_legacy_escape_room_spec")
    assert not hasattr(envs, "export_escape_room_source_world")
    assert not hasattr(envs, "generate_escape_room_voxels")
    assert not hasattr(envs, "make_escape_room_env")
    assert not hasattr(envs, "make_many_rooms_env")
    assert not hasattr(envs, "make_memory_maze_env")
    assert not hasattr(envs, "make_legacy_escape_room_env")
    assert not hasattr(envs, "EscapeRoomTask")
    assert not hasattr(envs, "BoadTask")
    assert not hasattr(envs, "ManyRoomsTask")
    assert not hasattr(envs, "MemoryMazeTask")
    assert not hasattr(envs, "LegacyEscapeRoomTask")
    assert not hasattr(envs, "EscapeRoomEnv")
    assert not hasattr(envs, "BoadEnv")
    assert not hasattr(envs, "ManyRoomsEnv")
    assert not hasattr(envs, "MemoryMazeEnv")
    assert not hasattr(envs, "LegacyEscapeRoomEnv")


def test_many_rooms_builder_surface_is_self_contained_without_warp() -> None:
    many_rooms = importlib.import_module("warpcraft.env.many_rooms")
    built = many_rooms.build_many_rooms()
    source = (ROOT / "warpcraft" / "env" / "many_rooms" / "env.py").read_text()

    assert built.room_tile.width == 30
    assert built.room_grid.width == 10
    assert tuple(int(v) for v in built.source_world.shape) == (300, 300, 64)
    assert built.spawn_absolute == (165.0, 165.0, 8.0)
    assert many_rooms.UNLIMITED_PLACE_COUNT == 1_000_000
    assert not hasattr(many_rooms, "build_many_rooms_room_grid")
    assert not hasattr(many_rooms, "build_many_rooms_room_tile")
    assert not hasattr(many_rooms, "many_rooms_spawn_absolute")
    assert not hasattr(many_rooms, "room_side_door_coords")
    assert 'environment_kwargs["source_world"] =' not in source
    assert "environment_kwargs.setdefault(" not in source
    assert "world_kwargs.update(environment_kwargs)" not in source
    assert "def _many_rooms_world_args(" not in source
    assert "many_rooms_authoring" not in source
    assert "many_rooms_constants" not in source
    assert "def _many_rooms_authoring(" not in source


def test_engine_split_files_stay_deleted() -> None:
    engine_root = ROOT / "warpcraft" / "engine"
    assert not (engine_root / "basic_world.py").exists()
    assert not (engine_root / "bootstrap.py").exists()
    assert not (engine_root / "env_runtime.py").exists()
    assert not (engine_root / "env_spec.py").exists()
    assert not (engine_root / "free_runtime_api.py").exists()
    assert not (engine_root / "world_surface.py").exists()
    assert not (engine_root / "world_api.py").exists()
    assert not (engine_root / "environment.py").exists()
    assert (engine_root / "window_refill.py").exists()
    assert (engine_root / "render_pipeline.py").exists()
    assert (engine_root / "reset_pipeline.py").exists()
    assert (engine_root / "state_allocation.py").exists()


def test_engine_root_namespace_has_no_hidden_runtime_api() -> None:
    engine = importlib.import_module("warpcraft.engine")

    assert not hasattr(engine, "create_player")
    assert not hasattr(engine, "create_world")
    assert not hasattr(engine, "step")
    assert not hasattr(engine, "render")
    assert not hasattr(engine, "World")


def test_engine_runtime_api_module_is_small_explicit_surface() -> None:
    runtime_api = importlib.import_module("warpcraft.engine.runtime_api")

    assert hasattr(runtime_api, "create_player")
    assert hasattr(runtime_api, "create_world")
    assert hasattr(runtime_api, "Environment")
    assert hasattr(runtime_api, "PlainEnvironment")
    assert hasattr(runtime_api, "step")
    assert hasattr(runtime_api, "render")
    assert not hasattr(runtime_api, "World")
    assert not hasattr(runtime_api, "BasicWorld")
    assert not hasattr(runtime_api, "BuiltWorld")
    assert not hasattr(runtime_api, "PreparedSourceWorld")
    assert not hasattr(runtime_api, "SourceWorld")
    assert not hasattr(runtime_api, "StartingInventory")
    assert not hasattr(runtime_api, "MovementConfig")
    assert not hasattr(runtime_api, "parse_ascii_layout")
    assert not hasattr(runtime_api, "extrude_ascii_layout_to_voxels")
    assert not hasattr(runtime_api, "default_runtime_center_block_coords")
    assert not hasattr(runtime_api, "fit_source_world_to_runtime_window")


def test_env_runtime_types_are_plain_classes() -> None:
    runtime_api = importlib.import_module("warpcraft.engine.runtime_api")
    many_rooms_module = importlib.import_module("warpcraft.env.many_rooms")
    escape_room_module = importlib.import_module("warpcraft.env.escape_room")
    memory_maze_module = importlib.import_module("warpcraft.env.memory_maze")
    legacy_escape_room_module = importlib.import_module("warpcraft.env.legacy_escape_room")

    assert many_rooms_module.ManyRooms.__bases__ == (runtime_api.Environment,)
    assert escape_room_module.EscapeRoom.__bases__ == (runtime_api.Environment,)
    assert memory_maze_module.MemoryMaze.__bases__ == (runtime_api.Environment,)
    assert legacy_escape_room_module.LegacyEscapeRoom.__bases__ == (runtime_api.Environment,)


def test_env_runtime_classes_expose_explicit_engine_method_surface() -> None:
    many_rooms_module = importlib.import_module("warpcraft.env.many_rooms")
    escape_room_module = importlib.import_module("warpcraft.env.escape_room")
    memory_maze_module = importlib.import_module("warpcraft.env.memory_maze")
    legacy_escape_room_module = importlib.import_module("warpcraft.env.legacy_escape_room")

    for cls in (
        many_rooms_module.ManyRooms,
        escape_room_module.EscapeRoom,
        memory_maze_module.MemoryMaze,
        legacy_escape_room_module.LegacyEscapeRoom,
    ):
        assert hasattr(cls, "step")
        assert hasattr(cls, "render")
        assert hasattr(cls, "collect_pending_reset_world_indices")
        assert hasattr(cls, "reset_requested_worlds")
        assert hasattr(cls, "write_action")


def test_dead_helper_names_stay_deleted() -> None:
    engine = importlib.import_module("warpcraft.engine")
    runtime_api = importlib.import_module("warpcraft.engine.runtime_api")

    assert not hasattr(runtime_api, "random_floor_objects")
    assert not hasattr(engine, "World")
