from __future__ import annotations

# The supported public surface of the WarpCraft engine.
#
# Big picture:
#   External research code builds worlds, drives simulation and rendering,
#   and reads state through this facade. Every name in `__all__` belongs to
#   the supported public contract. Changes to its meaning, trajectories or
#   pixels need an explicit compatibility decision. Other engine module paths
#   describe implementation details and may move during refactoring.
#
# Two rules shape the file:
#
#   1. Importing `warpcraft.api`, and reading its world-description names
#      (`SourceWorld`, `MaterialTables`, `MovementConfig`, `LightingMode`,
#      the action enums), must not import
#      Warp or Torch: CPU-only tooling builds worlds and configs with them.
#      Every name is therefore resolved lazily on first access (PEP 562
#      `__getattr__`); live-runtime names (`create_world`, `Environment`,
#      `set_player_position`) load the engine when touched. The static
#      imports below exist only for type checkers.
#
#   2. The facade adds no behaviour. Each name is the engine's own object; the
#      facade only says which objects are public.
#
# Lecture outline:
#   build      SourceWorld + MaterialTables + MovementConfig + LightingMode
#              (build_minecraft_texture_tables / build_minecraft_xcross_tables
#              fill a world's block atlas from an asset directory the caller
#              ships, leaving every other world's art alone)
#        |
#        v
#   create     create_world(...) -> Environment
#        |
#        v
#   drive      ActionStep + Environment.step, or batched writes to
#              environment.episode.action[:, ActionChannel.*]; Environment.render
#        |
#        v
#   place      set_player_position / offset_player_position
#        |
#        v
#   extend     System + invalidate_graph_capture (kernel-level extension),
#              set_render_overlay (draw over finished frames),
#              set_player_render_position (render the view from elsewhere)
#
# The engine's built-in block ids (`BLOCK_AIR` ... `BLOCK_ANDESITE`) are the
# voxel values `build_default_material_tables` gives a look and collision;
# they are world-description names too.
import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .engine.body_command_probe import CommandProbeResult
    from .engine.constants import (
        SIMULATION_DT,
        BLOCK_AIR, BLOCK_GRASS, BLOCK_DIRT, BLOCK_STONE, BLOCK_BEDROCK, BLOCK_SAND, BLOCK_WATER, BLOCK_WOOD,
        BLOCK_LEAVES, BLOCK_GOAL, BLOCK_DOOR, BLOCK_PUSH_BLOCK, BLOCK_APPLE, BLOCK_SNOW, BLOCK_ROSE,
        BLOCK_PLANKS, BLOCK_COBBLESTONE, BLOCK_IRON_ORE, BLOCK_DIAMOND_ORE, BLOCK_COAL_ORE,
        BLOCK_CRAFTING_TABLE, BLOCK_FURNACE, BLOCK_GRAVEL, BLOCK_CLAY, BLOCK_MYCELIUM, BLOCK_PODZOL,
        BLOCK_ICE, BLOCK_PACKED_ICE, BLOCK_OBSIDIAN, BLOCK_GOLD_ORE, BLOCK_REDSTONE_ORE, BLOCK_LAPIS_ORE,
        BLOCK_EMERALD_ORE, BLOCK_TALLGRASS, BLOCK_RED_FLOWER, BLOCK_YELLOW_FLOWER, BLOCK_BROWN_MUSHROOM,
        BLOCK_RED_MUSHROOM, BLOCK_CACTUS, BLOCK_REEDS, BLOCK_VINE, BLOCK_LAVA, BLOCK_BIRCH_LOG,
        BLOCK_BIRCH_LEAVES, BLOCK_SPRUCE_LOG, BLOCK_SPRUCE_LEAVES, BLOCK_JUNGLE_LOG, BLOCK_JUNGLE_LEAVES,
        BLOCK_ACACIA_LOG, BLOCK_ACACIA_LEAVES, BLOCK_DARK_OAK_LOG, BLOCK_DARK_OAK_LEAVES, BLOCK_SNOW_LAYER,
        BLOCK_COARSE_DIRT, BLOCK_HARDENED_CLAY, BLOCK_STAINED_CLAY_ORANGE, BLOCK_STAINED_CLAY_YELLOW,
        BLOCK_STAINED_CLAY_RED, BLOCK_STAINED_CLAY_WHITE, BLOCK_STAINED_CLAY_BROWN, BLOCK_DEAD_BUSH,
        BLOCK_FERN, BLOCK_LILY_PAD, BLOCK_COCOA, BLOCK_MELON, BLOCK_MOSSY_COBBLESTONE,
        BLOCK_HUGE_MUSHROOM_STEM, BLOCK_HUGE_MUSHROOM_CAP, BLOCK_HUGE_BROWN_MUSHROOM_CAP, BLOCK_SPAWN_NODE,
        BLOCK_GRANITE, BLOCK_DIORITE, BLOCK_ANDESITE,
    )
    from .engine.body_commands import BodyCommand, BodyCommandResult
    from .engine.contracts import (
        ActionChannel,
        ActionStep,
        ContactFlag,
        DrawType,
        InteractAction,
        LocomotionAction,
        LookAction,
        PlayerDebugField,
        RayMask,
        RenderDirtyState,
    )
    from .engine.material_tables import MaterialTables, build_default_material_tables, set_block_nodebox
    from .env.diamond.mc_textures import build_minecraft_texture_tables, build_minecraft_xcross_tables
    from .engine.player_position import PlayerPose, ResetState, offset_player_position, read_player_pose, set_player_position
    from .engine.camera_views import CameraFrames, CameraPoses
    from .engine.runtime_api import (
        Environment,
        WorldOptions,
        create_world,
        set_player_render_position,
        set_render_overlay,
    )
    from .engine.runtime_policy import LightingMode, MovementConfig, StartingInventory
    from .engine.source_world import SourceWorld, SpawnPose
    from .engine.spatial_queries import RaycastResult
    from .engine.render_actors import RenderActors, RenderMesh, render_actors
    from .engine.topology import Portal, install_topology, periodic_portals
    from .engine.system_list import System, SystemPhase, invalidate_graph_capture


# Public name -> defining module. The defining module stays the single source
# of truth; this table only records which of its names are public.
_PUBLIC_NAMES: dict[str, str] = {
    "CommandProbeResult": "warpcraft.engine.body_command_probe",
    "DrawType": "warpcraft.engine.contracts",
    "SIMULATION_DT": "warpcraft.engine.constants",
    "Portal": "warpcraft.engine.topology",
    "install_topology": "warpcraft.engine.topology",
    "periodic_portals": "warpcraft.engine.topology",
    "RenderActors": "warpcraft.engine.render_actors",
    "RenderMesh": "warpcraft.engine.render_actors",
    "render_actors": "warpcraft.engine.render_actors",
    "BodyCommand": "warpcraft.engine.body_commands",
    "BodyCommandResult": "warpcraft.engine.body_commands",
    # World construction
    "SourceWorld": "warpcraft.engine.source_world",
    "SpawnPose": "warpcraft.engine.source_world",
    "CameraPoses": "warpcraft.engine.camera_views",
    "CameraFrames": "warpcraft.engine.camera_views",
    "PlayerPose": "warpcraft.engine.player_position",
    "ResetState": "warpcraft.engine.player_position",
    "MaterialTables": "warpcraft.engine.material_tables",
    "build_default_material_tables": "warpcraft.engine.material_tables",
    "set_block_nodebox": "warpcraft.engine.material_tables",
    "build_minecraft_texture_tables": "warpcraft.env.diamond.mc_textures",
    "build_minecraft_xcross_tables": "warpcraft.env.diamond.mc_textures",
    "MovementConfig": "warpcraft.engine.runtime_policy",
    "StartingInventory": "warpcraft.engine.runtime_policy",
    "LightingMode": "warpcraft.engine.runtime_policy",
    # Live environment
    "Environment": "warpcraft.engine.runtime_api",
    "WorldOptions": "warpcraft.engine.runtime_api",
    "create_world": "warpcraft.engine.runtime_api",
    "set_render_overlay": "warpcraft.engine.runtime_api",
    "set_player_render_position": "warpcraft.engine.runtime_api",
    # Actions
    "ActionStep": "warpcraft.engine.contracts",
    "ContactFlag": "warpcraft.engine.contracts",
    "PlayerDebugField": "warpcraft.engine.contracts",
    "RayMask": "warpcraft.engine.contracts",
    "RaycastResult": "warpcraft.engine.spatial_queries",
    "ActionChannel": "warpcraft.engine.contracts",
    "LocomotionAction": "warpcraft.engine.contracts",
    "LookAction": "warpcraft.engine.contracts",
    "InteractAction": "warpcraft.engine.contracts",
    # Rendering contract
    "RenderDirtyState": "warpcraft.engine.contracts",
    # Player placement (global block coordinates)
    "set_player_position": "warpcraft.engine.player_position",
    "read_player_pose": "warpcraft.engine.player_position",
    "offset_player_position": "warpcraft.engine.player_position",
    # Kernel-level extension
    "System": "warpcraft.engine.system_list",
    "SystemPhase": "warpcraft.engine.system_list",
    "invalidate_graph_capture": "warpcraft.engine.system_list",
    # Built-in block ids
    "BLOCK_AIR": "warpcraft.engine.constants",
    "BLOCK_GRASS": "warpcraft.engine.constants",
    "BLOCK_DIRT": "warpcraft.engine.constants",
    "BLOCK_STONE": "warpcraft.engine.constants",
    "BLOCK_BEDROCK": "warpcraft.engine.constants",
    "BLOCK_SAND": "warpcraft.engine.constants",
    "BLOCK_WATER": "warpcraft.engine.constants",
    "BLOCK_WOOD": "warpcraft.engine.constants",
    "BLOCK_LEAVES": "warpcraft.engine.constants",
    "BLOCK_GOAL": "warpcraft.engine.constants",
    "BLOCK_DOOR": "warpcraft.engine.constants",
    "BLOCK_PUSH_BLOCK": "warpcraft.engine.constants",
    "BLOCK_APPLE": "warpcraft.engine.constants",
    "BLOCK_SNOW": "warpcraft.engine.constants",
    "BLOCK_ROSE": "warpcraft.engine.constants",
    "BLOCK_PLANKS": "warpcraft.engine.constants",
    "BLOCK_COBBLESTONE": "warpcraft.engine.constants",
    "BLOCK_IRON_ORE": "warpcraft.engine.constants",
    "BLOCK_DIAMOND_ORE": "warpcraft.engine.constants",
    "BLOCK_COAL_ORE": "warpcraft.engine.constants",
    "BLOCK_CRAFTING_TABLE": "warpcraft.engine.constants",
    "BLOCK_FURNACE": "warpcraft.engine.constants",
    "BLOCK_GRAVEL": "warpcraft.engine.constants",
    "BLOCK_CLAY": "warpcraft.engine.constants",
    "BLOCK_MYCELIUM": "warpcraft.engine.constants",
    "BLOCK_PODZOL": "warpcraft.engine.constants",
    "BLOCK_ICE": "warpcraft.engine.constants",
    "BLOCK_PACKED_ICE": "warpcraft.engine.constants",
    "BLOCK_OBSIDIAN": "warpcraft.engine.constants",
    "BLOCK_GOLD_ORE": "warpcraft.engine.constants",
    "BLOCK_REDSTONE_ORE": "warpcraft.engine.constants",
    "BLOCK_LAPIS_ORE": "warpcraft.engine.constants",
    "BLOCK_EMERALD_ORE": "warpcraft.engine.constants",
    "BLOCK_TALLGRASS": "warpcraft.engine.constants",
    "BLOCK_RED_FLOWER": "warpcraft.engine.constants",
    "BLOCK_YELLOW_FLOWER": "warpcraft.engine.constants",
    "BLOCK_BROWN_MUSHROOM": "warpcraft.engine.constants",
    "BLOCK_RED_MUSHROOM": "warpcraft.engine.constants",
    "BLOCK_CACTUS": "warpcraft.engine.constants",
    "BLOCK_REEDS": "warpcraft.engine.constants",
    "BLOCK_VINE": "warpcraft.engine.constants",
    "BLOCK_LAVA": "warpcraft.engine.constants",
    "BLOCK_BIRCH_LOG": "warpcraft.engine.constants",
    "BLOCK_BIRCH_LEAVES": "warpcraft.engine.constants",
    "BLOCK_SPRUCE_LOG": "warpcraft.engine.constants",
    "BLOCK_SPRUCE_LEAVES": "warpcraft.engine.constants",
    "BLOCK_JUNGLE_LOG": "warpcraft.engine.constants",
    "BLOCK_JUNGLE_LEAVES": "warpcraft.engine.constants",
    "BLOCK_ACACIA_LOG": "warpcraft.engine.constants",
    "BLOCK_ACACIA_LEAVES": "warpcraft.engine.constants",
    "BLOCK_DARK_OAK_LOG": "warpcraft.engine.constants",
    "BLOCK_DARK_OAK_LEAVES": "warpcraft.engine.constants",
    "BLOCK_SNOW_LAYER": "warpcraft.engine.constants",
    "BLOCK_COARSE_DIRT": "warpcraft.engine.constants",
    "BLOCK_HARDENED_CLAY": "warpcraft.engine.constants",
    "BLOCK_STAINED_CLAY_ORANGE": "warpcraft.engine.constants",
    "BLOCK_STAINED_CLAY_YELLOW": "warpcraft.engine.constants",
    "BLOCK_STAINED_CLAY_RED": "warpcraft.engine.constants",
    "BLOCK_STAINED_CLAY_WHITE": "warpcraft.engine.constants",
    "BLOCK_STAINED_CLAY_BROWN": "warpcraft.engine.constants",
    "BLOCK_DEAD_BUSH": "warpcraft.engine.constants",
    "BLOCK_FERN": "warpcraft.engine.constants",
    "BLOCK_LILY_PAD": "warpcraft.engine.constants",
    "BLOCK_COCOA": "warpcraft.engine.constants",
    "BLOCK_MELON": "warpcraft.engine.constants",
    "BLOCK_MOSSY_COBBLESTONE": "warpcraft.engine.constants",
    "BLOCK_HUGE_MUSHROOM_STEM": "warpcraft.engine.constants",
    "BLOCK_HUGE_MUSHROOM_CAP": "warpcraft.engine.constants",
    "BLOCK_HUGE_BROWN_MUSHROOM_CAP": "warpcraft.engine.constants",
    "BLOCK_SPAWN_NODE": "warpcraft.engine.constants",
    "BLOCK_GRANITE": "warpcraft.engine.constants",
    "BLOCK_DIORITE": "warpcraft.engine.constants",
    "BLOCK_ANDESITE": "warpcraft.engine.constants",
}

# Literal so type checkers can read it; tests keep it equal to _PUBLIC_NAMES.
__all__ = [
    "CommandProbeResult",
    "DrawType",
    "SIMULATION_DT",
    "Portal",
    "install_topology",
    "periodic_portals",
    "RenderActors",
    "RenderMesh",
    "render_actors",
    "BodyCommand",
    "BodyCommandResult",
    "ActionChannel",
    "ActionStep",
    "CameraPoses",
    "CameraFrames",
    "ContactFlag",
    "Environment",
    "InteractAction",
    "LightingMode",
    "LocomotionAction",
    "LookAction",
    "MaterialTables",
    "MovementConfig",
    "PlayerPose",
    "PlayerDebugField",
    "RayMask",
    "RaycastResult",
    "RenderDirtyState",
    "ResetState",
    "SourceWorld",
    "SpawnPose",
    "StartingInventory",
    "System",
    "SystemPhase",
    "WorldOptions",
    "build_default_material_tables",
    "build_minecraft_texture_tables",
    "build_minecraft_xcross_tables",
    "create_world",
    "invalidate_graph_capture",
    "offset_player_position",
    "read_player_pose",
    "set_block_nodebox",
    "set_player_position",
    "set_render_overlay",
    "set_player_render_position",
    "BLOCK_AIR",
    "BLOCK_GRASS",
    "BLOCK_DIRT",
    "BLOCK_STONE",
    "BLOCK_BEDROCK",
    "BLOCK_SAND",
    "BLOCK_WATER",
    "BLOCK_WOOD",
    "BLOCK_LEAVES",
    "BLOCK_GOAL",
    "BLOCK_DOOR",
    "BLOCK_PUSH_BLOCK",
    "BLOCK_APPLE",
    "BLOCK_SNOW",
    "BLOCK_ROSE",
    "BLOCK_PLANKS",
    "BLOCK_COBBLESTONE",
    "BLOCK_IRON_ORE",
    "BLOCK_DIAMOND_ORE",
    "BLOCK_COAL_ORE",
    "BLOCK_CRAFTING_TABLE",
    "BLOCK_FURNACE",
    "BLOCK_GRAVEL",
    "BLOCK_CLAY",
    "BLOCK_MYCELIUM",
    "BLOCK_PODZOL",
    "BLOCK_ICE",
    "BLOCK_PACKED_ICE",
    "BLOCK_OBSIDIAN",
    "BLOCK_GOLD_ORE",
    "BLOCK_REDSTONE_ORE",
    "BLOCK_LAPIS_ORE",
    "BLOCK_EMERALD_ORE",
    "BLOCK_TALLGRASS",
    "BLOCK_RED_FLOWER",
    "BLOCK_YELLOW_FLOWER",
    "BLOCK_BROWN_MUSHROOM",
    "BLOCK_RED_MUSHROOM",
    "BLOCK_CACTUS",
    "BLOCK_REEDS",
    "BLOCK_VINE",
    "BLOCK_LAVA",
    "BLOCK_BIRCH_LOG",
    "BLOCK_BIRCH_LEAVES",
    "BLOCK_SPRUCE_LOG",
    "BLOCK_SPRUCE_LEAVES",
    "BLOCK_JUNGLE_LOG",
    "BLOCK_JUNGLE_LEAVES",
    "BLOCK_ACACIA_LOG",
    "BLOCK_ACACIA_LEAVES",
    "BLOCK_DARK_OAK_LOG",
    "BLOCK_DARK_OAK_LEAVES",
    "BLOCK_SNOW_LAYER",
    "BLOCK_COARSE_DIRT",
    "BLOCK_HARDENED_CLAY",
    "BLOCK_STAINED_CLAY_ORANGE",
    "BLOCK_STAINED_CLAY_YELLOW",
    "BLOCK_STAINED_CLAY_RED",
    "BLOCK_STAINED_CLAY_WHITE",
    "BLOCK_STAINED_CLAY_BROWN",
    "BLOCK_DEAD_BUSH",
    "BLOCK_FERN",
    "BLOCK_LILY_PAD",
    "BLOCK_COCOA",
    "BLOCK_MELON",
    "BLOCK_MOSSY_COBBLESTONE",
    "BLOCK_HUGE_MUSHROOM_STEM",
    "BLOCK_HUGE_MUSHROOM_CAP",
    "BLOCK_HUGE_BROWN_MUSHROOM_CAP",
    "BLOCK_SPAWN_NODE",
    "BLOCK_GRANITE",
    "BLOCK_DIORITE",
    "BLOCK_ANDESITE",
]


# Hidden from type checkers, so a misspelled name is reported instead of
# silently typing as `object`.
if not TYPE_CHECKING:

    def __getattr__(name: str) -> object:
        module_name = _PUBLIC_NAMES.get(name)
        if module_name is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        value = getattr(importlib.import_module(module_name), name)
        globals()[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted(set(globals()) | set(__all__))
