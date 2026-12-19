#!/usr/bin/env python3
from __future__ import annotations

# Browser viewer server.
#
# File map:
#   HTTP server for the client page
#   WebSocket server for control messages
#   ViewerRuntime wrapper around one env-owned world instance
#   viewer_policies owns checkpoint adapters; viewer_worlds owns task creation
#
# The browser sends simple action flags, the server steps the simulation, and
# the reply is a freshly encoded JPEG frame.
import argparse
import asyncio
import faulthandler
import io
import json
import functools
import math
import os
import signal
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from warpcraft.utils.action_tensor_contract import clear_actions, write_action
from warpcraft.utils.debug_tensor_contract import read_player_debug_row
from warpcraft.utils.viewer_constants import DEFAULT_TARGET_FPS as DEFAULT_TARGET_FPS, viewer_frame_interval_s
from warpcraft.utils.viewer_input_contract import (
    snapshot_viewer_message,
    validate_viewer_message,
    viewer_message_to_action_step,
)
from warpcraft.engine.commands import run_command
from warpcraft.resources import ResourceId
from warpcraft.utils.viewer_tuning import viewer_tuned_movement
from warpcraft.utils.viewer_minimap import MinimapProvider, MinimapSnapshot

from warpcraft.utils.viewer_policies import (
    ViewerPolicy,
    ModernPPOViewerPolicy,
    WarpCraftFPVEnvViewerPolicy,
    WarpCraftFPVEnvTransformerViewerPolicy,
    read_checkpoint_env_params,
    load_viewer_policy,
    _load_modern_ppo_viewer_policy,
    _load_ppo_viewer_policy,
    _load_ppo_transformer_viewer_policy,
    _load_dreamerv3_viewer_policy,
    DreamerViewerPolicy,
)
from warpcraft.utils.viewer_worlds import _create_source_world_runtime, _create_named_env_world


CLIENT_HTML_RESOURCE = ResourceId("warpcraft.utils", "web_viewer_client.html")
CLIENT_HTML = CLIENT_HTML_RESOURCE.read_text(encoding="utf-8")
MAX_WS_WRITE_BUFFER_BYTES = 1 << 20


def _enable_crash_logging() -> None:
    # The H100 viewer is usually launched with stdout/stderr redirected into
    # `~/.cache/warpcraft/viewer.log`.  Enabling faulthandler here means native
    # crashes (segfault, abort, watchdog kill) dump a Python traceback into
    # that same file instead of dying silently.
    try:
        faulthandler.enable(file=sys.stderr, all_threads=True)
    except Exception:
        return


def _viewer_log(message: str) -> None:
    try:
        os.write(2, f"[viewer] {message}\n".encode("utf-8"))
    except Exception:
        print(f"[viewer] {message}", flush=True)




# Block / item id ↔ name lookups derived from the authoritative
# `engine.constants` module.  Hard-coded copies drifted whenever blocks
# were added/renumbered (e.g. when biome blocks landed and pushed
# `crafting_table` from id 70 → 40), causing the HUD to print bogus
# names like "block#40" or the wrong block entirely.  Building the dict
# programmatically removes the drift surface — adding a new BLOCK_FOO in
# engine/constants.py automatically lights up "foo" in the viewer.
def _build_id_name_table(prefix: str) -> dict[int, str]:
    """Return {id: lowercase_name} for every `<prefix>_<NAME>` int constant.

    `prefix` is "BLOCK" or "ITEM".  The leading prefix is stripped, the
    name lower-cased, and only int-valued attributes are picked up so
    config-style strings (e.g. block-prefix metadata) are ignored.
    """
    from warpcraft.engine import constants as _c
    table: dict[int, str] = {}
    head = f"{prefix}_"
    for attr in dir(_c):
        if not attr.startswith(head):
            continue
        value = getattr(_c, attr)
        if not isinstance(value, int) or isinstance(value, bool):
            continue
        # On collisions the first symbol wins — block_prefix vs the actual
        # block.  We hit none in practice but the deterministic order
        # (`dir()` returns alphabetical) makes the choice reproducible.
        table.setdefault(value, attr[len(head):].lower())
    return table


_BLOCK_NAMES = _build_id_name_table("BLOCK")
_ITEM_NAMES = _build_id_name_table("ITEM")

# Tool labels carry the title-case display strings the HUD wants.  Built
# from the constants too so `equip_*pickaxe` decoding stays in sync with
# the catalog without hand-editing this file every time tools change.
def _build_tool_table() -> dict[int, str]:
    from warpcraft.engine import constants as _c
    labels = {0: "Hand"}
    if hasattr(_c, "ITEM_WOODEN_PICKAXE"):
        labels[int(_c.ITEM_WOODEN_PICKAXE)] = "Wood Pick"
    if hasattr(_c, "ITEM_STONE_PICKAXE"):
        labels[int(_c.ITEM_STONE_PICKAXE)] = "Stone Pick"
    if hasattr(_c, "ITEM_IRON_PICKAXE"):
        labels[int(_c.ITEM_IRON_PICKAXE)] = "Iron Pick"
    return labels


_TOOL_NAMES = _build_tool_table()

_MILESTONE_NAMES = (
    "log", "planks", "stick", "crafting_table", "wood_pick",
    "cobblestone", "stone_pick", "iron_ore", "furnace",
    "iron_ingot", "iron_pick", "diamond",
)


def _block_name(block_id: int) -> str:
    return _BLOCK_NAMES.get(block_id, f"block#{block_id}")


def _resolve_block_name(block_id: int, environment: object) -> str:
    if getattr(environment, "env_name", None) == "globo":
        try:
            import warpcraft.env.globo.blocks as _gb
            name = next(
                (a[len("BLOCK_"):].lower() for a in dir(_gb)
                 if a.startswith("BLOCK_") and getattr(_gb, a) == block_id),
                None,
            )
            if name:
                return name
        except Exception:
            pass
    return _block_name(block_id)


@dataclass
class _BoadDebugPre:
    score: float
    hunger: float
    thirst: float
    health: float
    selected_block: int
    dirt_count: int


def _read_boad_debug_safe(environment: object) -> _BoadDebugPre | None:
    if getattr(environment, "env_name", None) != "boad":
        return None
    try:
        from warpcraft.engine.constants import BLOCK_DIRT

        debug = read_player_debug_row(environment.player.debug, 0)
        return _BoadDebugPre(
            score=debug.score,
            hunger=debug.hunger,
            thirst=debug.thirst,
            health=debug.health,
            selected_block=int(environment.player.selected_block[0].item()),
            dirt_count=int(environment.player.inventory[0, BLOCK_DIRT].item()),
        )
    except Exception:
        return None


@dataclass
class _GloboDebugPre:
    score: float
    hunger: float
    thirst: float
    energy: float
    health: float
    selected_block: int
    dirt_count: int
    is_sleeping: int


def _read_globo_debug_safe(environment: object) -> _GloboDebugPre | None:
    if getattr(environment, "env_name", None) != "globo":
        return None
    try:
        from warpcraft.engine.constants import BLOCK_DIRT

        debug = read_player_debug_row(environment.player.debug, 0)
        return _GloboDebugPre(
            score=debug.score,
            hunger=debug.hunger,
            thirst=debug.thirst,
            energy=debug.energy,
            health=debug.health,
            selected_block=int(environment.player.selected_block[0].item()),
            dirt_count=int(environment.player.inventory[0, BLOCK_DIRT].item()),
            is_sleeping=int(environment.is_sleeping[0].item()) if hasattr(environment, "is_sleeping") else 0,
        )
    except Exception:
        return None


def _globo_available_egg_count(environment: object) -> int:
    if getattr(environment, "env_name", None) != "globo":
        return 0
    try:
        hunger = float(environment.player.hunger[0].item())
        energy = float(environment.player.energy[0].item())
        cfg = environment.config
        if hunger <= float(cfg.egg_hunger_min) or energy <= float(cfg.egg_energy_min):
            return 0
        hunger_count = int((hunger - float(cfg.egg_hunger_min) - 1.0e-4) // float(cfg.egg_hunger_cost)) + 1
        energy_count = int((energy - float(cfg.egg_energy_min) - 1.0e-4) // float(cfg.egg_energy_cost)) + 1
        return max(0, min(hunger_count, energy_count))
    except Exception:
        return 0


def _diff_boad_log(
    pre: _BoadDebugPre,
    environment: object,
    action_step: object,
) -> tuple[str, ...]:
    try:
        post = read_player_debug_row(environment.player.debug, 0)
    except Exception:
        return ()

    lines: list[str] = []
    from warpcraft.engine.contracts import InteractAction

    interact = getattr(action_step, "interact", None)
    if interact == InteractAction.BREAK_BLOCK:
        hunger_delta = post.hunger - pre.hunger
        score_delta = post.score - pre.score
        raycast_block = int(post.task_debug_0)
        if hunger_delta > 0.5:
            lines.append(f"Ate apple: food +{hunger_delta:.0f} ({post.hunger:.0f})")
        elif score_delta > 0.5:
            lines.append(f"Collected rose: score +{score_delta:.0f} ({post.score:.0f})")
        elif raycast_block != 0:
            lines.append(f"Break: hit {_block_name(raycast_block)} (not collectible)")
        else:
            lines.append("Break: missed (nothing in range)")

    health_delta = post.health - pre.health
    if health_delta < -0.01:
        lines.append(f"Damage: HP {post.health:.1f} ({health_delta:+.1f})")
    if post.health <= 0.0 and pre.health > 0.0:
        lines.append(f"DIED! score={post.score:.0f}")

    return tuple(lines)


def _diff_globo_log(
    pre: _GloboDebugPre,
    environment: object,
    action_step: object,
) -> tuple[str, ...]:
    try:
        post = read_player_debug_row(environment.player.debug, 0)
    except Exception:
        return ()

    lines: list[str] = []
    from warpcraft.engine.contracts import InteractAction
    from warpcraft.engine.constants import BLOCK_DIRT
    from warpcraft.env.globo.blocks import BLOCK_EGG, BLOCK_SLEEP

    interact = getattr(action_step, "interact", None)
    if interact == InteractAction.BREAK_BLOCK:
        score_delta = post.score - pre.score
        raycast_block = int(post.task_debug_0)

        food_eaten = False
        try:
            from warpcraft.env.globo.food_table import GLOBO_FOOD_TABLE
            food_effect = next((e for e in GLOBO_FOOD_TABLE if e.block_id == raycast_block), None)
            if food_effect is not None:
                food_eaten = True
                name = _resolve_block_name(raycast_block, environment)
                stat_parts: list[str] = []
                hunger_delta = post.hunger - pre.hunger
                thirst_delta = post.thirst - pre.thirst
                energy_delta = post.energy - pre.energy
                if abs(hunger_delta) > 0.5:
                    stat_parts.append(f"food {hunger_delta:+.0f} ({post.hunger:.0f})")
                if abs(thirst_delta) > 0.5:
                    stat_parts.append(f"water {thirst_delta:+.0f} ({post.thirst:.0f})")
                if abs(energy_delta) > 0.5:
                    stat_parts.append(f"energy {energy_delta:+.0f} ({post.energy:.0f})")
                suffix = (": " + ", ".join(stat_parts)) if stat_parts else ""
                lines.append(f"Ate {name}{suffix}")
        except Exception:
            pass

        if not food_eaten:
            if score_delta > 0.5:
                lines.append(f"Collected rose: score +{score_delta:.0f} ({post.score:.0f})")
            elif raycast_block != 0:
                lines.append(f"Break: hit {_resolve_block_name(raycast_block, environment)} (not collectible)")
            else:
                lines.append("Break: missed (nothing in range)")

    if interact == InteractAction.PLACE_BLOCK:
        food_delta = post.hunger - pre.hunger
        if pre.selected_block == BLOCK_EGG and food_delta < -0.5:
            lines.append(f"Placed egg: hunger {food_delta:.0f} ({post.hunger:.0f})")
        elif pre.selected_block == BLOCK_DIRT and pre.dirt_count > int(environment.player.inventory[0, BLOCK_DIRT].item()):
            lines.append(f"Placed dirt ({int(environment.player.inventory[0, BLOCK_DIRT].item())})")
        elif pre.selected_block == BLOCK_DIRT:
            lines.append("Cannot place dirt: no dirt selected or no free target")
        elif pre.selected_block == BLOCK_EGG:
            lines.append("Cannot place egg: need hunger > 500 and energy > 500")
        elif pre.selected_block == BLOCK_SLEEP:
            pass  # PLACE_BLOCK with sleep selected → kernel converts to SLEEP; logged below

    if interact == InteractAction.SLEEP:
        sleeping = getattr(environment, "is_sleeping", None)
        if sleeping is not None:
            try:
                from warpcraft.env.globo.kernels import SLEEP_AWAKE, SLEEP_BLOCKED, SLEEP_SLEEPING
                sleep_state = int(sleeping[0].item())
                if sleep_state == SLEEP_BLOCKED:
                    lines.append("No room to sleep")
                elif sleep_state == SLEEP_SLEEPING:
                    lines.append("Fell asleep")
                else:
                    lines.append("Woke up")
            except Exception:
                pass
    # Detect auto-wake (energy reached max — no SLEEP action involved).
    try:
        from warpcraft.env.globo.kernels import SLEEP_AWAKE, SLEEP_SLEEPING
        sleeping = getattr(environment, "is_sleeping", None)
        if (
            sleeping is not None
            and pre.is_sleeping == SLEEP_SLEEPING
            and int(sleeping[0].item()) == SLEEP_AWAKE
            and interact != InteractAction.SLEEP
        ):
            lines.append("Woke up (energy full)")
    except Exception:
        pass

    health_delta = post.health - pre.health
    if health_delta < -0.01:
        lines.append(f"Damage: HP {post.health:.1f} ({health_delta:+.1f})")
    if post.health <= 0.0 and pre.health > 0.0:
        lines.append(f"DIED! score={post.score:.0f}")

    return tuple(lines)


@dataclass
class _DiamondDebugPre:
    equipped: int
    milestones_done: int
    inventory_snapshot: dict[str, int]
    cumulative_reward: float


def _read_diamond_debug_safe(environment: object) -> _DiamondDebugPre | None:
    if getattr(environment, "env_name", None) != "diamond":
        return None
    try:
        equipped = int(environment.player.selected_block[0].item())
        milestones = environment.milestones[0]
        milestones_done = int(milestones.sum().item())
        inv = environment.player.inventory[0]
        # Snapshot key inventory items for diff logging.
        from warpcraft.engine.constants import (
            BLOCK_COBBLESTONE, BLOCK_COAL_ORE, BLOCK_CRAFTING_TABLE,
            BLOCK_FURNACE, BLOCK_IRON_ORE, BLOCK_PLANKS, BLOCK_WOOD,
            ITEM_DIAMOND, ITEM_IRON_INGOT, ITEM_IRON_PICKAXE,
            ITEM_STICK, ITEM_STONE_PICKAXE, ITEM_WOODEN_PICKAXE,
        )
        inv_snap = {
            "wood": int(inv[BLOCK_WOOD].item()),
            "planks": int(inv[BLOCK_PLANKS].item()),
            "stick": int(inv[ITEM_STICK].item()),
            "cobble": int(inv[BLOCK_COBBLESTONE].item()),
            "coal": int(inv[BLOCK_COAL_ORE].item()),
            "iron_ore": int(inv[BLOCK_IRON_ORE].item()),
            "iron_ingot": int(inv[ITEM_IRON_INGOT].item()),
            "diamond": int(inv[ITEM_DIAMOND].item()),
            "craft_table": int(inv[BLOCK_CRAFTING_TABLE].item()),
            "furnace": int(inv[BLOCK_FURNACE].item()),
            "wood_pick": int(inv[ITEM_WOODEN_PICKAXE].item()),
            "stone_pick": int(inv[ITEM_STONE_PICKAXE].item()),
            "iron_pick": int(inv[ITEM_IRON_PICKAXE].item()),
        }
        cumulative = getattr(environment, "_diamond_cumulative_reward", 0.0)
        return _DiamondDebugPre(
            equipped=equipped,
            milestones_done=milestones_done,
            inventory_snapshot=inv_snap,
            cumulative_reward=cumulative,
        )
    except Exception:
        return None


def _diff_diamond_log(
    pre: _DiamondDebugPre | None,
    environment: object,
) -> tuple[str, ...]:
    if pre is None:
        return ()
    try:
        post = _read_diamond_debug_safe(environment)
        if post is None:
            return ()
    except Exception:
        return ()

    lines: list[str] = []
    reward = float(environment.episode.reward[0].item())

    # Track cumulative reward on the environment object.
    environment._diamond_cumulative_reward = pre.cumulative_reward + reward

    # Milestone achievement.
    if post.milestones_done > pre.milestones_done:
        milestones = environment.milestones[0]
        for i, name in enumerate(_MILESTONE_NAMES):
            if i < len(milestones) and int(milestones[i].item()) == 1:
                # Check if this is newly achieved by comparing counts.
                pass
        lines.append(f"MILESTONE {post.milestones_done}/12! (+{reward:.1f} reward)")

    # Tool change.
    if post.equipped != pre.equipped:
        tool_name = _TOOL_NAMES.get(post.equipped, _ITEM_NAMES.get(post.equipped, f"item#{post.equipped}"))
        lines.append(f"Equipped: {tool_name}")

    # Inventory changes.
    for key in pre.inventory_snapshot:
        old_val = pre.inventory_snapshot[key]
        new_val = post.inventory_snapshot.get(key, old_val)
        if new_val > old_val:
            lines.append(f"+{new_val - old_val} {key} ({new_val})")
        elif new_val < old_val:
            lines.append(f"-{old_val - new_val} {key} ({new_val})")

    return tuple(lines)


def _read_env_debug_pre(
    environment: object,
) -> _BoadDebugPre | _GloboDebugPre | _DiamondDebugPre | None:
    env_name = getattr(environment, "env_name", None)
    if env_name == "boad":
        return _read_boad_debug_safe(environment)
    if env_name == "globo":
        return _read_globo_debug_safe(environment)
    if env_name == "diamond":
        return _read_diamond_debug_safe(environment)
    return None


def _diff_env_debug_log(
    pre: _BoadDebugPre | _GloboDebugPre | _DiamondDebugPre | None,
    environment: object,
    action_step: object,
) -> tuple[str, ...]:
    if isinstance(pre, _BoadDebugPre):
        return _diff_boad_log(pre, environment, action_step)
    if isinstance(pre, _GloboDebugPre):
        return _diff_globo_log(pre, environment, action_step)
    if isinstance(pre, _DiamondDebugPre):
        return _diff_diamond_log(pre, environment)
    return ()


def _read_diamond_ui_state(environment: object) -> dict | None:
    # Build a lightweight state snapshot the browser needs to update button
    # availability and equipped-tool highlighting.
    if getattr(environment, "env_name", None) != "diamond":
        return None
    try:
        from warpcraft.engine.constants import (
            BLOCK_COBBLESTONE, BLOCK_COAL_ORE, BLOCK_CRAFTING_TABLE,
            BLOCK_FURNACE, BLOCK_IRON_ORE, BLOCK_PLANKS, BLOCK_WOOD,
            ITEM_DIAMOND, ITEM_IRON_INGOT, ITEM_IRON_PICKAXE,
            ITEM_STICK, ITEM_STONE_PICKAXE, ITEM_WOODEN_PICKAXE,
        )
        inv = environment.player.inventory[0]
        return {
            "equipped": int(environment.player.selected_block[0].item()),
            "milestones": int(environment.milestones[0].sum().item()),
            "inv": {
                "wood": int(inv[BLOCK_WOOD].item()),
                "planks": int(inv[BLOCK_PLANKS].item()),
                "stick": int(inv[ITEM_STICK].item()),
                "cobble": int(inv[BLOCK_COBBLESTONE].item()),
                "coal": int(inv[BLOCK_COAL_ORE].item()),
                "iron_ore": int(inv[BLOCK_IRON_ORE].item()),
                "iron_ingot": int(inv[ITEM_IRON_INGOT].item()),
                "diamond": int(inv[ITEM_DIAMOND].item()),
                "craft_table": int(inv[BLOCK_CRAFTING_TABLE].item()),
                "furnace": int(inv[BLOCK_FURNACE].item()),
                "wood_pick": int(inv[ITEM_WOODEN_PICKAXE].item()),
                "stone_pick": int(inv[ITEM_STONE_PICKAXE].item()),
                "iron_pick": int(inv[ITEM_IRON_PICKAXE].item()),
            },
        }
    except Exception:
        return None


@functools.cache
def _globo_block_labels() -> dict[int, str]:
    # Globo loot holds Globo's own blocks (flora, food) as well as engine
    # blocks, so the slot labels need both name tables; Globo names win.
    # Built once, on the first Globo panel.
    from warpcraft.env.globo import blocks, flora

    labels = {block_id: name.replace("_", " ").title() for block_id, name in _BLOCK_NAMES.items()}
    for module in (blocks, flora):
        for attr in dir(module):
            value = getattr(module, attr)
            if attr.startswith("BLOCK_") and isinstance(value, int) and not isinstance(value, bool):
                labels[value] = attr[len("BLOCK_"):].replace("_", " ").title()
    return labels


def _read_globo_ui_state(environment: object) -> dict | None:
    if getattr(environment, "env_name", None) != "globo":
        return None
    try:
        block_labels = _globo_block_labels()
        hotbar_slot = int(environment._selected_hotbar_slot[0].item()) if hasattr(environment, "_selected_hotbar_slot") else 0
        from warpcraft.env.globo.kernels import SLEEP_SLEEPING
        sleeping = int(environment.is_sleeping[0].item()) == SLEEP_SLEEPING if hasattr(environment, "is_sleeping") else False
        egg_available = _globo_available_egg_count(environment)
        # Both loot slots come from the slots the step kernel fills. The panel
        # used to show slot 0 as dirt from a per-block total nothing updated
        # and slot 1 as permanently empty.
        loot_ids = environment._loot_block_id[0].tolist()
        loot_counts = environment._loot_count[0].tolist()
        loot_slots = []
        for slot, (block_id, count) in enumerate(zip(loot_ids, loot_counts)):
            held = int(block_id) > 0 and int(count) > 0
            loot_slots.append({
                "item": "loot" if held else "empty",
                "label": block_labels.get(int(block_id), f"Block {int(block_id)}") if held else "",
                "count": int(count) if held else 0,
                "selected": hotbar_slot == slot,
                "select_craft": 2 + slot,
                "drop_craft": 4 + slot,
            })
        return {
            "selected_hotbar_slot": hotbar_slot,
            "egg_available": egg_available,
            "sleeping": sleeping,
            "loot_slots": loot_slots,
            "egg_slot": {
                "item": "egg",
                "count": egg_available,
                "selected": hotbar_slot == 2,
                "select_craft": 1,
            },
            "sleep_slot": {
                "selected": hotbar_slot == 3,
                "select_craft": 6,
            },
        }
    except Exception:
        return None


def _read_minimap_state(environment: object, last_seed: int) -> MinimapSnapshot:
    if getattr(environment, "env_name", None) != "new_memory_maze":
        return MinimapSnapshot(None, last_seed)
    try:
        from warpcraft.env.new_memory_maze.env import (
            COLOR_MEMORY_FLOOR,
            COLOR_MEMORY_TARGET_BLUE,
            COLOR_MEMORY_TARGET_GREEN,
            COLOR_MEMORY_TARGET_PURPLE,
            COLOR_MEMORY_TARGET_RED,
            COLOR_MEMORY_TARGET_SALMON,
            COLOR_MEMORY_TARGET_YELLOW,
            MEMORY_MAZE_CAMERA_FOV_DEG,
            MEMORY_MAZE_CELL_SCALE,
            MEMORY_MAZE_WALL_PALETTE,
        )

        def _rgb(hex_color: int) -> list[int]:
            return [(hex_color >> 16) & 0xFF, (hex_color >> 8) & 0xFF, hex_color & 0xFF]

        state = environment.env_state
        player = environment.player
        seed = int(state.layout_seed[0].item())
        origin = state.grid_origin[0]

        origin_x = float(environment.sliding.window_origin_x[0])
        origin_y = float(environment.sliding.window_origin_y[0])
        pos = player.pos[0]
        agent = {
            "x": float(pos[0].item()) + origin_x,
            "y": float(pos[1].item()) + origin_y,
            "yaw": float(player.yaw[0].item()),
        }

        slot_colors = (
            COLOR_MEMORY_TARGET_RED,
            COLOR_MEMORY_TARGET_GREEN,
            COLOR_MEMORY_TARGET_BLUE,
            COLOR_MEMORY_TARGET_PURPLE,
            COLOR_MEMORY_TARGET_YELLOW,
            COLOR_MEMORY_TARGET_SALMON,
        )
        current_target = int(state.current_target[0].item())
        target_pos = state.target_pos[0]

        targets = [
            {
                "x": math.floor(float(target_pos[slot, 0].item()) + origin_x) + 0.5,
                "y": math.floor(float(target_pos[slot, 1].item()) + origin_y) + 0.5,
                "color": _rgb(slot_colors[slot % len(slot_colors)]),
                "active": slot == current_target,
            }
            for slot in range(int(environment.n_targets))
        ]

        snapshot = {
            "seed": seed,
            "cell_scale": MEMORY_MAZE_CELL_SCALE,
            "grid_origin": [int(origin[0].item()), int(origin[1].item())],
            "agent": agent,
            "targets": targets,
            "targets_obtained": int(state.targets_obtained[0].item()),
        }

        if seed != last_seed:
            entry = environment.maze_bank.entries[seed]
            snapshot["grid"] = list(entry.grid_lines)
            snapshot["grid_side"] = entry.grid_side
            snapshot["floor_color"] = _rgb(COLOR_MEMORY_FLOOR)
            snapshot["wall_palette"] = [_rgb(c) for c in MEMORY_MAZE_WALL_PALETTE]
            snapshot["fov_deg"] = float(MEMORY_MAZE_CAMERA_FOV_DEG)
        return MinimapSnapshot(snapshot, seed)
    except Exception:
        return MinimapSnapshot(None, last_seed)


# The Globo hotbar shows the same icons the in-frame HUD draws. They come from
# the selected asset pack or the generated defaults, never from bytes embedded
# in the page.
VIEWER_ICON_NAMES = ("lay_egg", "lay_egg_disabled", "sleep")


def encode_viewer_icons() -> dict[str, bytes]:
    from PIL import Image
    from warpcraft.resources.asset_directory import load_visual_texture, resolve_asset_directory

    icons = {}
    asset_directory = resolve_asset_directory()
    for name in VIEWER_ICON_NAMES:
        pixels = load_visual_texture(ResourceId("warpcraft.env.globo", f"main/textures/{name}.png"), asset_directory)
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        icons[f"/textures/globo/{name}.png"] = buffer.getvalue()
    return icons


def make_http_handler(http_port: int, ws_port: int) -> type[SimpleHTTPRequestHandler]:

    # The viewer has two network halves:
    #
    #   HTTP
    #       serves the browser page itself
    #
    #   WebSocket
    #       carries live control messages and frame replies
    #
    # This function builds the tiny HTTP side. It serves the embedded HTML
    # client and the hotbar icons it references, and nothing else. The page
    # names the WebSocket port's offset from the HTTP port, which
    # `--ws-port` sets independently (the client used to assume +1). The
    # browser adds it to the port it reached, so a forward or container
    # mapping that keeps the two ports' spacing still connects.
    page = CLIENT_HTML.replace("__VIEWER_WS_PORT_OFFSET__", str(int(ws_port) - int(http_port))).encode("utf-8")
    icons = encode_viewer_icons()

    class Handler(SimpleHTTPRequestHandler):
        def _serve(self, send_body: bool) -> None:
            if self.path in ("/", "/index.html"):
                body, content_type = page, "text/html; charset=utf-8"
            elif self.path in icons:
                body, content_type = icons[self.path], "image/png"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            if send_body:
                self.wfile.write(body)

        def do_GET(self) -> None:
            self._serve(send_body=True)

        def do_HEAD(self) -> None:
            self._serve(send_body=False)

        def log_message(self, _format: str, *_args) -> None:
            return

    return Handler


@dataclass
class ViewerRuntime:

    # This dataclass is the server-side "live viewer session state".
    #
    #   environment
    #       the actual simulation being stepped
    #
    #   action_t / reset_t
    #       direct tensor views for writing controls into the environment
    #
    #   client_lock
    #       a gate that ensures only one browser drives the environment at a time
    #
    #   worker
    #       the one thread that touches the environment: resets, commands,
    #       movement settings, steps, renders and frame encoding all run on it
    #       in order, so the event loop stays free for pings and input
    #
    #   policy
    #       optional trained policy that drives the environment instead of
    #       the browser's input messages. When set, the browser becomes a
    #       passive display; the viewer calls `policy.sample_action()` every
    #       tick to produce the 4-channel action tuple for the env.
    environment: object
    action_t: object
    reset_t: object
    client_lock: Optional[asyncio.Lock]
    worker: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="viewer-environment"))
    policy: Optional["ViewerPolicy"] = None
    minimap_provider: MinimapProvider = _read_minimap_state
    _last_pointed_block: int = -1
    _diamond_ui_state: dict[str, object] | None = None
    _globo_ui_state: dict[str, object] | None = None
    _minimap_state: dict[str, object] | None = None
    # Seed of the last emitted wall grid; resend only when the layout changes.
    _minimap_seed: int = -1
    # (revision, state) of the update that carried the current layout. The
    # send loop can drop that frame, so it merges this into later updates
    # until the client has been sent the revision.
    _minimap_keyframe: tuple[int, dict[str, object]] | None = None
    _command_queue: list[str] = field(default_factory=list)
    _movement_updates: list[dict[str, object]] = field(default_factory=list)

    @property
    def minimap_snapshot(self) -> MinimapSnapshot:
        return MinimapSnapshot(self._minimap_state, self._minimap_seed)

    def refresh_minimap(self) -> None:
        snapshot = self.minimap_provider(self.environment, self._minimap_seed)
        if snapshot.state is not None and snapshot.revision != self._minimap_seed:
            self._minimap_keyframe = (snapshot.revision, snapshot.state)
        self._minimap_state = snapshot.state
        self._minimap_seed = snapshot.revision

    # The minimap update for a client last sent `sent_revision`, and the
    # revision it now has. A client behind the current layout gets the
    # layout merged in.
    def minimap_message(self, sent_revision: int) -> tuple[dict[str, object] | None, int]:
        snapshot, keyframe = self.minimap_snapshot, self._minimap_keyframe
        if snapshot.state is None:
            return None, sent_revision
        if keyframe is not None and keyframe[0] == snapshot.revision != sent_revision:
            return {**keyframe[1], **snapshot.state}, snapshot.revision
        return snapshot.state, sent_revision

    def queue_command(self, text: str) -> None:
        self._command_queue.append(text)

    # Movement settings arrive with input on the event loop but change the
    # environment, so they are checked there and applied by the worker
    # between ticks. Applying them on the event loop raced the worker.
    def queue_movement_update(self, config: dict) -> None:
        updates = viewer_movement_updates(config, self)
        if updates:
            self._movement_updates.append(updates)

    def apply_movement_updates(self) -> None:
        if not self._movement_updates:
            return
        from dataclasses import replace
        from warpcraft.engine.system_list import invalidate_graph_capture

        pending, self._movement_updates = self._movement_updates, []
        for updates in pending:
            self.environment.movement = replace(self.environment.movement, **updates)
        invalidate_graph_capture(self.environment)

    # One frame's work on the worker: settings and console commands queued
    # since the last frame, then one tick.
    def tick(self, message: dict[str, object]) -> tuple[str, ...]:
        self.apply_movement_updates()
        command_lines = self.run_pending_commands()
        return command_lines + tuple(self.advance(message))

    def run_pending_commands(self) -> tuple[str, ...]:
        if not self._command_queue:
            return ()
        pending, self._command_queue = self._command_queue, []
        return tuple(run_command(self.environment, 0, text).message for text in pending)

    def _sync_cuda(self, stage: str) -> None:

        # CUDA kernel faults surface asynchronously. Force a device sync at
        # the viewer boundaries so the remote log tells us whether the bad
        # access happened during step, render, or frame readback.
        import torch

        device = getattr(self.environment, "torch_device", None)
        if device is None or getattr(device, "type", None) != "cuda":
            return
        try:
            torch.cuda.synchronize(device)
        except Exception:
            print(f"[viewer] CUDA failure during {stage}", flush=True)
            traceback.print_exc()
            raise

    def reset(self) -> None:

        # A browser-visible reset is not just flipping a flag. The viewer wants a
        # fresh frame representing the new episode start state:
        #
        #   clear old actions -> reset world 0 -> render the new starting frame
        clear_actions(self.action_t)
        self.environment.reset([0])
        self._sync_cuda("reset")
        self.environment.render()
        self._sync_cuda("reset.render")
        if self.policy is not None:
            self.policy.reset_episode_state()
        if hasattr(self.environment, "_diamond_cumulative_reward"):
            self.environment._diamond_cumulative_reward = 0.0
        self._minimap_seed = -1

    def step(self, message: dict[str, object]) -> tuple[bytes, tuple[str, ...]]:
        log_lines = self.advance(message)
        return self.encode_frame(), log_lines

    def advance(self, message: dict[str, object]) -> tuple[str, ...]:

        # One viewer command corresponds to exactly one simulation tick followed
        # by one freshly rendered JPEG frame. That keeps the browser protocol
        # easy to reason about:
        #
        #   input message in
        #   -> step environment once
        #   -> frame bytes out + log lines
        # R key triggers a manual reset.
        if message.get("reset"):
            self.reset()
            return ("=== GAME RESTARTED ===",)

        if self.policy is not None:
            # Policy-driven mode: browser input is ignored for action
            # selection. The policy reads directly from the env tensors
            # (inventory, milestones, equipped, frame) and produces the
            # 4-channel action tuple the diamond step kernel consumes.
            # The browser still receives the rendered frame for observation.
            action_codes = self.policy.sample_action(self.environment)
            action_step = self.policy.to_action_step(action_codes)
            clear_actions(self.action_t)
            self.policy.write_actions(self.action_t, action_codes)
        else:
            if not bool(getattr(self.environment.movement, "allow_strafe", True)):
                message = dict(message)
                message["turn_left"] = bool(message.get("turn_left")) or bool(message.get("strafe_left"))
                message["turn_right"] = bool(message.get("turn_right")) or bool(message.get("strafe_right"))
                message["strafe_left"] = False
                message["strafe_right"] = False
            action_step = viewer_message_to_action_step(message)
            clear_actions(self.action_t)
            write_action(self.action_t, 0, action_step)

            # Write env-specific inventory/craft action on channel 3.
            craft_code = message.get("craft", 0)
            if craft_code and isinstance(craft_code, (int, float)) and int(craft_code) > 0:
                from warpcraft.engine.contracts import ActionChannel
                self.action_t[0, int(ActionChannel.CRAFT)] = int(craft_code)

            self._apply_move_intent(message)
            self._apply_mouse_look(message)

        pre_snapshot = _read_env_debug_pre(self.environment)

        _player = getattr(self.environment, "player", None)
        _selected = getattr(_player, "selected_block", None) if _player is not None else None
        _prev_selected: int | None = None
        if (
            getattr(self.environment, "env_name", None) == "diamond"
            and _selected is not None
        ):
            from warpcraft.engine.contracts import ActionChannel as _AC
            from warpcraft.env.diamond.actions import CraftAction as _CA
            from warpcraft.engine.contracts import InteractAction as _IA
            _craft_ch = int(self.action_t[0, int(_AC.CRAFT)].item())
            _interact_ch = int(self.action_t[0, int(_AC.INTERACT)].item())
            # MineRL place_* parity: after an *actual* placement the held
            # tool reverts to whatever was held before.  Only save+restore
            # when the user is also asking the engine to place this tick
            # (`interact == PLACE_BLOCK`); when the user just clicks the
            # inventory cell to equip a placeable block (`craft=PLACE_*`,
            # `interact=NOOP`) the engine's `try_craft` updates
            # `selected_block` and we want that change to persist so the
            # HUD shows the table/furnace as equipped.
            if _interact_ch == int(_IA.PLACE_BLOCK) and _craft_ch in (
                int(_CA.PLACE_DIRT),
                int(_CA.PLACE_CRAFTING_TABLE),
                int(_CA.PLACE_FURNACE),
            ):
                _prev_selected = int(_selected[0].item())

        self.environment.step()
        self._sync_cuda("advance.step")

        if _prev_selected is not None and _selected is not None:
            _selected[0] = _prev_selected

        self.environment.render()
        self._sync_cuda("advance.render")

        log_lines = _diff_env_debug_log(pre_snapshot, self.environment, action_step)

        # Log when the crosshair target changes.
        pointed = self._read_crosshair_block()
        if pointed != self._last_pointed_block:
            self._last_pointed_block = pointed
            if pointed != 0:
                log_lines = log_lines + (f"Pointing at: {_resolve_block_name(pointed, self.environment)}",)

        # Auto-reset on real death (not timeout) so the viewer doesn't get stuck.
        try:
            done = int(self.environment.episode.done[0].item())
            time_limit = int(self.environment.episode.time_limit[0].item())
        except Exception:
            done = 0
            time_limit = 0
        if done and not time_limit:
            self.reset()
            self._last_pointed_block = -1
            log_lines = log_lines + ("=== GAME OVER — RESTARTING ===",)
        elif done and time_limit:
            self.reset()
            self._last_pointed_block = -1

        self._diamond_ui_state = _read_diamond_ui_state(self.environment)
        self._globo_ui_state = _read_globo_ui_state(self.environment)
        self.refresh_minimap()

        return log_lines

    def _apply_move_intent(self, message: dict[str, object]) -> None:
        forward = float(bool(message.get("move_forward"))) - float(bool(message.get("move_backward")))
        strafe = float(bool(message.get("strafe_right"))) - float(bool(message.get("strafe_left")))
        move_intent = self.environment.player.move_intent
        move_intent[0, 0] = forward
        move_intent[0, 1] = strafe

    def _apply_mouse_look(self, message: dict[str, object]) -> None:
        yaw_delta = float(message.get("look_yaw_delta", 0.0) or 0.0)
        pitch_delta = float(message.get("look_pitch_delta", 0.0) or 0.0)
        if not yaw_delta and not pitch_delta:
            return
        player = self.environment.player
        movement = self.environment.movement
        manual = self.policy is None
        if manual and movement.camera_noise_enabled:
            import random
            lo = float(movement.camera_noise_min)
            hi = float(movement.camera_noise_max)
            factor = lo + (hi - lo) * random.random()
            yaw_delta *= factor
            pitch_delta *= factor
        if manual and movement.camera_inertia_enabled:
            gain = 1.0 - float(movement.camera_inertia_retain)
            if yaw_delta:
                player.yaw_vel[0] += math.radians(yaw_delta) * gain
            if pitch_delta:
                player.pitch_vel[0] += math.radians(pitch_delta) * gain
        else:
            if yaw_delta:
                player.yaw[0] += math.radians(yaw_delta)
            if pitch_delta:
                player.pitch[0] += math.radians(pitch_delta)
        from warpcraft.engine.contracts import RenderDirtyState
        self.environment.episode.render_dirty[0] = int(RenderDirtyState.VISUALS_INVALIDATED)

    def _read_crosshair_block(self) -> int:
        try:
            hit_block = self.environment.frame.hit_block
            h = hit_block.shape[1] // 2
            w = hit_block.shape[2] // 2
            return int(hit_block[0, h, w, 0].item())
        except Exception:
            return 0

    def encode_frame(self) -> bytes:

        # The simulation renderer produces an RGBA tensor on the device. Browsers
        # want an encoded image payload. This helper is the format bridge:
        #
        #   RGBA tensor -> CPU numpy array -> JPEG bytes
        from PIL import Image

        self._sync_cuda("encode_frame.pre_copy")
        frame = self.environment.frame.rgba[0, :, :, :3].contiguous().cpu().numpy()
        image = Image.fromarray(frame)
        if image.width < 256 or image.height < 256:
            image = image.resize((512, 512), Image.Resampling.NEAREST)
        _draw_viewer_hud(image, viewer_hud_lines(self.environment))

        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=92, subsampling=0)
        return buf.getvalue()


def viewer_controls_hint(environment: object, *, policy_driven: bool) -> str:
    common = "R restart · / or T console"
    if policy_driven:
        return common

    movement = environment.movement
    if movement.allow_strafe:
        hints = ["WASD move" if movement.allow_backward else "WAD move"]
    else:
        hints = ["W/S move" if movement.allow_backward else "W forward"]

    # ViewerRuntime.advance maps A/D to turns when strafing is disabled.
    if movement.allow_pitch:
        if not movement.allow_strafe:
            hints.append("A/D turn")
        hints.append("arrows or mouse look")
    else:
        hints.append("←/→ or mouse turn" if movement.allow_strafe else "A/D, ←/→ or mouse turn")
    if movement.allow_jump:
        hints.append("Space jump")

    if environment.allows_interaction:
        if environment.env_name == "boad":
            hints.append("E collect")
        elif environment.env_name == "globo":
            hints.extend(("E interact", "F use selected slot", "Q drop"))
        elif environment.env_name == "diamond":
            hints.extend(("E break", "F place selected block"))
        else:
            hints.append("E break")
            # Rooms start with blocks to place. Imported worlds start empty.
            inventory = environment.starting_inventory
            if inventory.selected_block > 0 and inventory.selected_count > 0:
                hints.append("F place")

    hints.append(common)
    return " · ".join(hints)


def _format_hud_value(value: float) -> str:
    return str(int(round(float(value))))


def viewer_hud_lines(environment: object) -> tuple[str, ...]:
    if getattr(environment, "env_name", None) in ("boad", "globo"):
        try:
            debug = read_player_debug_row(environment.player.debug, 0)
        except Exception:
            return ()
        env_name = getattr(environment, "env_name", None)
        if env_name == "globo":
            sleeping = getattr(environment, "is_sleeping", None)
            sleep_label = ""
            if sleeping is not None:
                try:
                    from warpcraft.env.globo.kernels import SLEEP_SLEEPING
                    sleep_label = " [SLEEPING]" if int(sleeping[0].item()) == SLEEP_SLEEPING else ""
                except Exception:
                    pass

            # Show the live PlayerState.body_temp reading rounded to an integer.
            # The simulation updates it through thermal drift and recovery; this
            # badge does not display ambient temperature.
            try:
                body_c = float(environment.player.body_temp[0].item())
                body_line = f"Temp: {_format_hud_value(body_c)}"
            except Exception:
                body_line = None
            air_line = f"Air: {_format_hud_value(debug.air)}"
            if body_line is not None:
                air_line = f"{air_line}   {body_line}"
            lines = [
                f"Score: {_format_hud_value(debug.score)}   HP: {_format_hud_value(debug.hp)}",
                f"Hunger: {_format_hud_value(debug.food)}   Thirst: {_format_hud_value(debug.water)}",
                f"Energy: {_format_hud_value(debug.energy)}{sleep_label}",
                air_line,
            ]
            pos = environment.player.pos[0]
            wx = float(pos[0]) + float(environment.sliding.window_origin_x[0])
            wy = float(pos[1]) + float(environment.sliding.window_origin_y[0])
            wz = float(pos[2]) + float(getattr(environment, "window_origin_z", 0))
            lines.append(f"XYZ: {wx:.1f}, {wy:.1f}, {wz:.1f}")
            return tuple(lines)
        return (
            f"Score: {_format_hud_value(debug.score)}",
            f"HP: {_format_hud_value(debug.hp)}",
            f"Food: {_format_hud_value(debug.food)}",
            f"Water: {_format_hud_value(debug.water)}",
        )
    if getattr(environment, "env_name", None) == "diamond":
        return _diamond_hud_lines(environment)
    return ()


def _diamond_hud_lines(environment: object) -> tuple[str, ...]:
    try:
        milestones = environment.milestones[0]
        done_count = int(milestones.sum().item())
        cumulative = getattr(environment, "_diamond_cumulative_reward", 0.0)
        # Convert window-local position to source-world coordinates.
        pos = environment.player.pos[0]
        wx = float(pos[0]) + float(environment.sliding.window_origin_x[0])
        wy = float(pos[1]) + float(environment.sliding.window_origin_y[0])
        wz = float(pos[2]) + float(getattr(environment, "window_origin_z", 0))

        # Survival state. Kernel stores health/hunger normalized to [0, 1];
        # rescale to vanilla Minecraft's 0–20 so the HUD reads like the
        # in-game heart and drumstick counters the viewer user expects.
        health_pts = int(round(float(environment.player.health[0].item()) * 20.0))
        hunger_pts = int(round(float(environment.player.hunger[0].item()) * 20.0))

        lines = [
            f"HP: {health_pts}/20",
            f"Hunger: {hunger_pts}/20",
            f"Milestones: {done_count}/12",
            f"Score: {cumulative:.1f}",
            f"XYZ: {wx:.1f}, {wy:.1f}, {wz:.1f}",
        ]
        return tuple(lines)
    except Exception:
        return ()


def _draw_viewer_hud(image, lines: tuple[str, ...]) -> None:
    if not lines:
        return

    from PIL import ImageDraw, ImageFont

    draw = ImageDraw.Draw(image, mode="RGBA")
    font = ImageFont.load_default()
    padding_x = 10
    padding_y = 8
    line_gap = 4
    line_height = 0
    max_width = 0
    for line in lines:
        left, top, right, bottom = draw.textbbox((0, 0), line, font=font)
        max_width = max(max_width, right - left)
        line_height = max(line_height, bottom - top)
    box_width = max_width + (padding_x * 2)
    box_height = len(lines) * line_height + max(0, len(lines) - 1) * line_gap + (padding_y * 2)
    draw.rounded_rectangle(
        (8, 8, 8 + box_width, 8 + box_height),
        radius=8,
        fill=(0, 0, 0, 170),
        outline=(210, 210, 210, 140),
        width=1,
    )
    y = 8 + padding_y
    for line in lines:
        draw.text((8 + padding_x, y), line, font=font, fill=(245, 245, 245, 255))
        y += line_height + line_gap


@dataclass
class LatestFrameMailbox:
    # A size-1 mailbox for encoded frames + log lines.
    #
    # The newest frame always wins. If the sender falls behind, old frames are
    # overwritten instead of queued, which keeps latency bounded.
    # Log lines from dropped frames are accumulated so no events are lost.
    _frame: bytes | None = None
    _log_lines: tuple[str, ...] = ()
    _sequence: int = 0
    _condition: asyncio.Condition = field(default_factory=asyncio.Condition)

    def snapshot(self) -> tuple[int, bytes | None, tuple[str, ...]]:
        return self._sequence, self._frame, self._log_lines

    async def publish(self, frame: bytes, log_lines: tuple[str, ...] = ()) -> int:
        async with self._condition:
            # Accumulate log lines from dropped frames so events are never lost.
            if log_lines and self._log_lines:
                self._log_lines = self._log_lines + log_lines
            elif log_lines:
                self._log_lines = log_lines
            self._frame = frame
            self._sequence += 1
            self._condition.notify_all()
            return self._sequence

    async def wait_for_newer(self, last_sequence: int) -> tuple[int, bytes, tuple[str, ...]]:
        async with self._condition:
            while self._sequence <= last_sequence or self._frame is None:
                await self._condition.wait()
            log_lines = self._log_lines
            self._log_lines = ()
            return self._sequence, self._frame, log_lines


def prepare_runtime_for_viewer(
    runtime: ViewerRuntime,
    *,
    target_fps: float = DEFAULT_TARGET_FPS,
    policy_driven: bool = False,
) -> ViewerRuntime:
    # Apply viewer-only movement tuning without changing env defaults globally.
    # Skip the tuning when a policy is driving: the smooth 1°/tick override is
    # for mouse-drag control; a trained policy expects the env-level
    # look_delta_deg it trained under (e.g. 15°/action), and substituting 1°
    # would make the agent rotate 15× slower than during training.
    if not policy_driven:
        runtime.environment.movement = viewer_tuned_movement(runtime.environment.movement)
    if getattr(runtime.environment, "env_name", None) in ("boad", "globo") and hasattr(runtime.environment, "survival_step_seconds"):
        runtime.environment.survival_step_seconds = 1.0
        if hasattr(runtime.environment, "survival_tick_interval"):
            runtime.environment.survival_tick_interval = max(1, int(round(float(target_fps))))
    # Disable step-count timeout for interactive viewer sessions.
    if hasattr(runtime.environment, "max_episode_steps"):
        runtime.environment.max_episode_steps = 2**31 - 1
    return runtime


def _build_runtime(
    environment: object,
    *,
    target_fps: float = DEFAULT_TARGET_FPS,
    policy_driven: bool = False,
) -> ViewerRuntime:
    # Wrap one freshly created environment with the tensor views and viewer tuning the
    # browser server expects, then force an initial rendered frame.
    runtime = ViewerRuntime(
        environment=environment,
        action_t=environment.episode.action,
        reset_t=environment.episode.reset,
        client_lock=None,
    )
    prepare_runtime_for_viewer(runtime, target_fps=target_fps, policy_driven=policy_driven)
    # Compile and execute the first simulation step before advertising readiness.
    # Otherwise cold CUDA compilation blocks the WebSocket loop after a browser
    # connects. Reset afterward so clients still start at a fresh episode.
    try:
        clear_actions(runtime.action_t)
        environment.step()
        runtime._sync_cuda("startup.step")
        runtime.reset()
    except BaseException:
        environment.close()
        raise
    return runtime




def create_environment(
    env_name: str,
    world_path: str | None,
    exec_mode: int,
    gpu_id: int,
    *,
    target_fps: float = DEFAULT_TARGET_FPS,
    memory_maze_size: int = 9,
    new_memory_maze_bank: str = "",
    render_width: int = 512,
    render_height: int = 512,
    diamond_world_seed: int | None = None,
    diamond_move_speed: float | None = None,
    diamond_look_delta_deg: float | None = None,
    diamond_pitch_max_deg: float | None = None,
    use_minecraft_textures: bool = False,
    world_seed: int | None = None,
    policy_driven: bool = False,
) -> ViewerRuntime:

    # The viewer only needs one-world interactive simulation, but it still wants
    # all the usual engine setup hidden behind one helper. This function creates
    # exactly the kind of environment the browser UI expects:
    #
    #   one world
    #   no auto-reset
    #   chosen render resolution
    #   selected named env or exported source world
    if world_path is not None:
        environment = _create_source_world_runtime(
            world_path,
            exec_mode,
            gpu_id,
            render_width=render_width,
            render_height=render_height,
            use_minecraft_textures=use_minecraft_textures,
        )
        return _build_runtime(environment, target_fps=target_fps, policy_driven=policy_driven)

    environment = _create_named_env_world(
        env_name,
        exec_mode,
        gpu_id,
        memory_maze_size=memory_maze_size,
        new_memory_maze_bank=new_memory_maze_bank,
        render_width=render_width,
        render_height=render_height,
        diamond_world_seed=diamond_world_seed,
        diamond_move_speed=diamond_move_speed,
        diamond_look_delta_deg=diamond_look_delta_deg,
        diamond_pitch_max_deg=diamond_pitch_max_deg,
        use_minecraft_textures=use_minecraft_textures,
        world_seed=world_seed,
    )
    return _build_runtime(environment, target_fps=target_fps, policy_driven=policy_driven)


_VIEWER_MOVEMENT_FLOAT_FIELDS = (
    "look_delta_deg",
    "pitch_look_delta_deg",
    "move_inertia_retain",
    "camera_inertia_retain",
    "move_noise_min",
    "move_noise_max",
    "camera_noise_min",
    "camera_noise_max",
)
_VIEWER_MOVEMENT_BOOL_FIELDS = (
    "move_inertia_enabled",
    "camera_inertia_enabled",
    "move_noise_enabled",
    "camera_noise_enabled",
)


# The movement fields a viewer config message changes, checked. A policy
# drives with its own trained settings, so its sessions take none.
def viewer_movement_updates(config: dict, runtime: ViewerRuntime) -> dict[str, object]:
    if runtime.policy is not None:
        return {}
    updates: dict[str, object] = {}
    for name in _VIEWER_MOVEMENT_FLOAT_FIELDS:
        if name in config:
            value = float(config[name])
            if not math.isfinite(value):
                raise ValueError(f"viewer config {name} must be finite")
            updates[name] = value
    for name in _VIEWER_MOVEMENT_BOOL_FIELDS:
        if name in config:
            updates[name] = bool(config[name])
    return updates


def decode_viewer_message(message: str) -> dict[str, object]:

    # The viewer protocol is JSON with named boolean flags, not a positional
    # action array. This helper decodes the JSON string and enforces the basic
    # "must be an object/dictionary" rule before deeper validation happens.
    payload = json.loads(message)
    if not isinstance(payload, dict):
        raise ValueError("viewer payload must be a JSON object")
    return payload


async def ws_handler(websocket, runtime: ViewerRuntime, *, target_fps: float) -> None:

    # One controller owns the live session. The receiver merges the latest
    # continuous controls and preserves pending one-shot actions; a separate
    # render loop consumes them and publishes frames through a size-one mailbox.
    # Input messages and delivered frames therefore are not one-to-one.
    from websockets.exceptions import ConnectionClosed

    if runtime.client_lock is None:
        raise RuntimeError("viewer runtime lock not initialized")
    if runtime.client_lock.locked():
        await websocket.close(code=1013, reason="viewer busy")
        return

    _viewer_log("ws connected")

    current_message: dict[str, object] = {}
    frame_mailbox = LatestFrameMailbox()
    # Environment work runs on the runtime's worker thread, one job at a time,
    # so the event loop keeps answering pings and reading input while a slow
    # step, render or encode runs; it used to run them itself. A worker job
    # keeps running after its awaiting task is cancelled, so each is shielded
    # and tracked, and the connection waits for the last one before releasing
    # the client lock: the next client's reset or a shutdown never runs while
    # the worker still uses the environment.
    job_in_flight: asyncio.Future | None = None

    async def on_worker(function, *args):
        nonlocal job_in_flight
        job_in_flight = asyncio.get_running_loop().run_in_executor(runtime.worker, function, *args)
        return await asyncio.shield(job_in_flight)

    async def recv_loop() -> None:
        nonlocal current_message
        async for message in websocket:
            try:
                new_msg = decode_viewer_message(message)
                # Service/debug config messages are intercepted here and never
                # reach snapshot_viewer_message, which would reject unknown keys.
                if "config" in new_msg:
                    runtime.queue_movement_update(new_msg.pop("config"))
                    if not new_msg:
                        continue
                if "command" in new_msg:
                    runtime.queue_command(str(new_msg.pop("command")))
                    if not new_msg:
                        continue
                # A malformed control message closes the socket as bad data
                # (1003) here, rather than failing the render loop (1011).
                validate_viewer_message(new_msg)
                # Preserve oneshot values that haven't been consumed by
                # render_loop yet. Without this, rapid client sends can
                # overwrite a pending action with a zero before the render
                # loop snapshots it.
                for key in ("place_block", "reset", "sleep", "drop_item"):
                    if current_message.get(key) and not new_msg.get(key):
                        new_msg[key] = current_message[key]
                if current_message.get("craft", 0) and not new_msg.get("craft", 0):
                    new_msg["craft"] = current_message["craft"]
                for key in ("look_yaw_delta", "look_pitch_delta"):
                    prev = current_message.get(key, 0.0)
                    if prev:
                        new_msg[key] = float(new_msg.get(key, 0.0) or 0.0) + float(prev)
                current_message = new_msg
            except (json.JSONDecodeError, ValueError) as exc:
                await websocket.close(code=1003, reason=str(exc))
                return

    async def render_loop() -> None:
        frame_interval_s = viewer_frame_interval_s(target_fps)
        loop = asyncio.get_running_loop()
        frame_counter = 0
        initial_frame = await on_worker(runtime.encode_frame)
        _viewer_log("initial frame encoded")
        await frame_mailbox.publish(initial_frame)
        while True:
            frame_start = loop.time()
            frame_message = snapshot_viewer_message(current_message)
            frame_counter += 1
            if frame_counter <= 5 or frame_counter % 30 == 0:
                _viewer_log(f"render_loop frame={frame_counter} advance.start")
            log_lines = await on_worker(runtime.tick, frame_message)
            if frame_counter <= 5 or frame_counter % 30 == 0:
                _viewer_log(f"render_loop frame={frame_counter} advance.done")
            frame = await on_worker(runtime.encode_frame)
            if frame_counter <= 5 or frame_counter % 30 == 0:
                _viewer_log(f"render_loop frame={frame_counter} encode.done bytes={len(frame)}")
            await frame_mailbox.publish(frame, log_lines)
            frame_elapsed = loop.time() - frame_start
            await asyncio.sleep(max(0.0, frame_interval_s - frame_elapsed))

    async def send_loop() -> None:
        frame_interval_s = viewer_frame_interval_s(target_fps)
        last_sent_sequence = 0
        sent_minimap_revision = -1
        while True:
            next_sequence, frame, log_lines = await frame_mailbox.wait_for_newer(last_sent_sequence)
            transport = websocket.transport
            while transport is not None and transport.get_write_buffer_size() > MAX_WS_WRITE_BUFFER_BYTES:
                await asyncio.sleep(frame_interval_s / 4.0)
                transport = websocket.transport
                latest_sequence, latest_frame, latest_log = frame_mailbox.snapshot()
                if latest_sequence > next_sequence and latest_frame is not None:
                    next_sequence, frame = latest_sequence, latest_frame
                    if latest_log:
                        log_lines = log_lines + latest_log
            msg = {}
            if last_sent_sequence == 0:
                msg["controls_hint"] = controls_hint
            if log_lines:
                msg["log"] = list(log_lines)
            if runtime._diamond_ui_state is not None:
                msg["diamond"] = runtime._diamond_ui_state
            if runtime._globo_ui_state is not None:
                msg["globo"] = runtime._globo_ui_state
            minimap, sent_minimap_revision = runtime.minimap_message(sent_minimap_revision)
            if minimap is not None:
                msg["minimap"] = minimap
            if msg:
                await websocket.send(json.dumps(msg))
            await websocket.send(frame)
            if next_sequence <= 5 or next_sequence % 30 == 0:
                _viewer_log(f"send_loop sequence={next_sequence} sent bytes={len(frame)}")
            last_sent_sequence = next_sequence

    try:
        async with runtime.client_lock:
            await on_worker(runtime.reset)
            controls_hint = viewer_controls_hint(runtime.environment, policy_driven=runtime.policy is not None)
            recv_task = asyncio.create_task(recv_loop())
            render_task = asyncio.create_task(render_loop())
            send_task = asyncio.create_task(send_loop())
            done, pending = await asyncio.wait(
                {recv_task, render_task, send_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            _viewer_log(
                "ws task completed: "
                + ", ".join(
                    f"{'recv' if task is recv_task else 'render' if task is render_task else 'send'}"
                    for task in done
                )
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if job_in_flight is not None:
                await asyncio.wait({job_in_flight})
                if not job_in_flight.cancelled():
                    job_in_flight.exception()
            for task in done:
                exc = task.exception()
                if exc is not None and not isinstance(exc, ConnectionClosed):
                    raise exc
    except ConnectionClosed:
        _viewer_log("ws closed")
        return


LOOPBACK_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1"})


def websocket_origin_allowed(origin: str | None, host_header: str | None, *, bind_host: str) -> bool:

    # Browsers send `Origin` on every WebSocket handshake and let any page
    # open sockets to any address, including localhost. Without this check a
    # page the operator merely visits could take the controller slot, send
    # commands and rewrite movement settings. The page this server serves
    # connects back to the host it was loaded from, so its `Origin` hostname
    # equals the handshake's `Host`. A viewer bound to loopback also requires
    # a loopback name, which stops DNS rebinding from a public hostname.
    # Clients without `Origin` (scripts such as ai_viewer) are not browsers.
    from urllib.parse import urlsplit

    if origin is None:
        return True
    try:
        origin_parts = urlsplit(origin)
        host_parts = urlsplit(f"//{host_header or ''}")
        origin_hostname, request_hostname = origin_parts.hostname, host_parts.hostname
    except ValueError:
        return False
    if origin_parts.scheme not in ("http", "https") or not origin_hostname or origin_hostname != request_hostname:
        return False
    return bind_host not in LOOPBACK_HOSTNAMES or origin_hostname in LOOPBACK_HOSTNAMES


async def run_server(host: str, port: int, ws_port: int, runtime: ViewerRuntime, *, target_fps: float) -> None:

    # This function launches the two-part viewer server:
    #
    #   HTTP server
    #       serves the static HTML client
    #
    #   WebSocket server
    #       accepts live controls and returns JPEG frames
    #
    # The two servers share the same `ViewerRuntime`, which is why the browser
    # can both command and observe the same running simulation.
    import websockets

    runtime.client_lock = asyncio.Lock()
    httpd = ThreadingHTTPServer((host, port), make_http_handler(port, ws_port))
    http_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    http_thread.start()
    print(f"[http] Serving on http://{host}:{port}", flush=True)

    # Signals request shutdown on the event loop instead of raising inside an
    # arbitrary connection task, which can interrupt its cancellation cleanup.
    loop = asyncio.get_running_loop()
    shutdown_requested = asyncio.Event()

    def request_shutdown(_signum, _frame) -> None:
        loop.call_soon_threadsafe(shutdown_requested.set)

    previous_handlers = {
        signum: signal.signal(signum, request_shutdown)
        for signum in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        def reject_foreign_origin(connection, request):
            if websocket_origin_allowed(request.headers.get("Origin"), request.headers.get("Host"), bind_host=host):
                return None
            _viewer_log(f"ws rejected origin {request.headers.get('Origin')!r}")
            return connection.respond(HTTPStatus.FORBIDDEN, "Origin not allowed\n")

        async with websockets.serve(
            lambda websocket: ws_handler(websocket, runtime, target_fps=target_fps),
            host,
            ws_port,
            compression=None,
            process_request=reject_foreign_origin,
        ):
            print(f"[ws] Listening on ws://{host}:{ws_port}", flush=True)
            await shutdown_requested.wait()
    finally:
        httpd.shutdown()
        httpd.server_close()
        http_thread.join()
        runtime.worker.shutdown(wait=True)
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


# The Diamond settings the viewer builds its world with. Explicit flags win;
# a policy checkpoint then supplies what it recorded from training, and a
# Diamond policy also gets the pitch limit it trained with, so replay turns
# and walks the way training did.
def diamond_viewer_settings(args: argparse.Namespace) -> dict:
    settings = {
        "world_seed": args.diamond_world_seed if args.diamond_world_seed is not None else args.world_seed,
        "move_speed": args.diamond_move_speed,
        "look_delta_deg": args.diamond_look_delta_deg,
        "pitch_max_deg": None,
    }
    if args.policy_checkpoint:
        ckpt_params = read_checkpoint_env_params(args.policy_checkpoint)
        for key in ("world_seed", "move_speed", "look_delta_deg"):
            if settings[key] is None:
                settings[key] = ckpt_params[f"diamond_{key}"]
        if ckpt_params["env_name"] == "diamond":
            from warpcraft.train.envs import DIAMOND_PITCH_MAX_DEG
            settings["pitch_max_deg"] = DIAMOND_PITCH_MAX_DEG
    return settings


def main() -> None:

    # Docker delivers signals directly to this process as PID 1. Register both
    # explicitly so termination follows asyncio's cancellation and cleanup path,
    # including when a launcher inherited an ignored interrupt signal.
    _enable_crash_logging()
    previous_handlers = {
        signum: signal.signal(signum, signal.default_int_handler)
        for signum in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        _run_viewer()
    except KeyboardInterrupt:
        pass
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def _run_viewer() -> None:

    parser = argparse.ArgumentParser()
    # Loopback by default: the viewer has no authentication. Remote use binds
    # an address explicitly (the container and the remote launcher do).
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ws-port", type=int, default=8081)
    parser.add_argument("--world", default=None)
    parser.add_argument("--env", choices=("escape_room", "boad", "diamond", "globo", "many_rooms", "memory_maze", "new_memory_maze"), default="escape_room")
    parser.add_argument("--memory-maze-size", type=int, default=9)
    parser.add_argument("--new-memory-maze-bank", type=str, default="")
    parser.add_argument("--exec-mode", type=int, default=0, help="0=CPU, 1=CUDA")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--render-width", type=int, default=512)
    parser.add_argument("--render-height", type=int, default=512)
    parser.add_argument("--target-fps", type=float, default=DEFAULT_TARGET_FPS)
    parser.add_argument(
        "--world-seed",
        type=int,
        default=None,
        help="World seed passed to the active env (globo: GloboConfig.world_seed; "
             "diamond: fallback when --diamond-world-seed is not set). "
             "Omit to use the env's built-in default.",
    )
    parser.add_argument(
        "--diamond-world-seed",
        type=int,
        default=None,
        help="World seed for the diamond env. Pass the same seed the "
             "checkpoint was trained on (our curriculum runs use seed 6) "
             "so the viewer world matches the training distribution. "
             "Auto-filled from checkpoint metadata when --policy-checkpoint "
             "is supplied. Takes precedence over --world-seed for diamond.",
    )
    parser.add_argument(
        "--diamond-move-speed",
        type=float,
        default=None,
        help="Diamond env walk speed in blocks/sec. Defaults to the engine "
             "default (4.317 m/s). Auto-filled from checkpoint metadata "
             "when --policy-checkpoint is supplied so replay matches "
             "training.",
    )
    parser.add_argument(
        "--diamond-look-delta-deg",
        type=float,
        default=None,
        help="Camera turn per action in degrees. Defaults to engine default "
             "(5°). Auto-filled from checkpoint metadata when "
             "--policy-checkpoint is supplied.",
    )
    parser.add_argument(
        "--noise-seed",
        type=int,
        default=0,
        help="Seed offset for the move/camera control-noise RNG. Keeps the "
             "world identical while re-rolling the noise stream, so the same "
             "run can be replayed under different noise. Default 0",
    )
    parser.add_argument(
        "--minecraft-textures",
        action="store_true",
        help="Select the legacy Minecraft texture layout for a user-supplied "
             "Diamond asset pack. Missing textures use generated defaults.",
    )
    parser.add_argument(
        "--policy-checkpoint",
        type=str,
        default=None,
        help="Trusted policy checkpoint for automatic playback. Supported "
             "formats are legacy Torch PPO, modern PPO (Diamond, "
             "including prior-stack checkpoints), PPO transformer "
             "(New Memory Maze), and DreamerV3 (Diamond). The browser becomes "
             "a passive display; the checkpoint must match the environment's "
             "observation and action configuration.",
    )
    args = parser.parse_args()

    settings = diamond_viewer_settings(args)
    policy_driven = bool(args.policy_checkpoint)

    runtime = create_environment(
        args.env,
        args.world,
        args.exec_mode,
        args.gpu_id,
        target_fps=args.target_fps,
        memory_maze_size=args.memory_maze_size,
        new_memory_maze_bank=args.new_memory_maze_bank,
        render_width=args.render_width,
        render_height=args.render_height,
        diamond_world_seed=settings["world_seed"],
        diamond_move_speed=settings["move_speed"],
        diamond_look_delta_deg=settings["look_delta_deg"],
        diamond_pitch_max_deg=settings["pitch_max_deg"],
        use_minecraft_textures=args.minecraft_textures,
        world_seed=args.world_seed,
        policy_driven=policy_driven,
    )
    try:
        if args.noise_seed:
            from dataclasses import replace
            runtime.environment.movement = replace(
                runtime.environment.movement, noise_seed=args.noise_seed
            )
            print(f"[viewer] noise_seed={args.noise_seed}")
        _render_gamma = os.environ.get("WARPCRAFT_RENDER_GAMMA")
        if _render_gamma:
            runtime.environment.render_gamma = float(_render_gamma)
            print(f"[viewer] render_gamma={float(_render_gamma)} (whole-frame brightening)")
        _light_floor = os.environ.get("WARPCRAFT_LIGHT_FLOOR")
        if _light_floor and hasattr(runtime.environment, "cave_light_ambient_floor"):
            runtime.environment.cave_light_ambient_floor = float(_light_floor)
            print(f"[viewer] cave_light_ambient_floor={float(_light_floor)}")
        # Seconds for one full day->night->day cycle.  The diamond default is 400 s
        # (24,000 steps), far too slow to perceive surface brightness shifting while
        # watching live; shrink it so day/night dimming is visible in the viewer.
        _day_length = os.environ.get("WARPCRAFT_DAY_LENGTH")
        if _day_length and hasattr(runtime.environment, "day_length_steps"):
            from warpcraft.engine.constants import SIMULATION_DT
            runtime.environment.day_length_steps = max(1, int(float(_day_length) / SIMULATION_DT))
            print(f"[viewer] day_length={float(_day_length)}s ({runtime.environment.day_length_steps} steps)")
        if args.policy_checkpoint:
            runtime.policy = load_viewer_policy(args.policy_checkpoint, runtime.environment)
            print(
                f"[viewer] policy-driven mode: loaded {args.policy_checkpoint} "
                f"(world_seed={settings['world_seed']} "
                f"move_speed={settings['move_speed']} "
                f"look_delta_deg={settings['look_delta_deg']} "
                f"pitch_max_deg={settings['pitch_max_deg']} "
                f"sticky_jump_length={getattr(runtime.policy, '_sticky_jump_length', 0)})",
                flush=True,
            )
        # A checkpoint supplies the trained lightmap default. Apply the explicit
        # viewer override last and invalidate the startup frame before playback.
        _light_gamma = os.environ.get("WARPCRAFT_LIGHT_GAMMA")
        if _light_gamma and hasattr(runtime.environment, "cave_light_gamma"):
            from warpcraft.train.diamond_options import configure_cave_light_gamma
            configure_cave_light_gamma(runtime.environment, float(_light_gamma))
            print(f"[viewer] cave_light_gamma={float(_light_gamma)} (Minecraft lightmap gamma)")
        # The server encodes the cached frame before its first simulation tick.
        # Materialize the final startup settings before that frame or policy read.
        runtime.environment.render(force=True)
        runtime._sync_cuda("startup.render")
        asyncio.run(run_server(args.host, args.port, args.ws_port, runtime, target_fps=args.target_fps))
    finally:
        runtime.environment.close()


if __name__ == "__main__":
    main()
