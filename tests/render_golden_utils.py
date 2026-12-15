from __future__ import annotations

# Frozen render golden helpers.
#
# File map:
#   compact array encoding / decoding
#   walkable-cell sampling
#   pose capture for escape room and Memory Maze
#   manifest load / save helpers
#
# The active correctness oracle is now "warpcraft against approved warpcraft
# goldens". These helpers keep that oracle compact, reproducible, and easy to
# regenerate when visuals intentionally change.
import base64
import json
import math
import zlib
from pathlib import Path

import numpy as np

from warpcraft.env.escape_room import create_escape_room
from warpcraft.env.memory_maze import MEMORY_MAZE_FLOOR_Z, create_memory_maze
from warpcraft.engine.constants import BLOCK_AIR, BLOCK_SNOW_LAYER, BLOCK_STONE, BLOCK_WATER
from warpcraft.engine.runtime_policy import LightingMode
from warpcraft.env.diamond import create_diamond_env


ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "tests" / "goldens" / "render_goldens.json"
GOLDEN_RENDER_SIZE = 24
DEPTH_ATOL = 1e-6
DEPTH_RTOL = 1e-6


def encode_array(array: np.ndarray) -> dict[str, object]:
    payload = zlib.compress(np.ascontiguousarray(array).tobytes(order="C"), level=9)
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "encoding": "zlib+base64",
        "payload": base64.b64encode(payload).decode("ascii"),
    }


def decode_array(entry: dict[str, object]) -> np.ndarray:
    dtype = np.dtype(str(entry["dtype"]))
    shape = tuple(int(v) for v in entry["shape"])
    payload = base64.b64decode(str(entry["payload"]).encode("ascii"))
    raw = zlib.decompress(payload)
    return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()


def detect_walkable_cells(world: np.ndarray, floor_z: int) -> list[tuple[int, int]]:
    # A walkable cell needs:
    #
    #   solid floor at `floor_z`
    #   empty air in the next three voxels above it
    #
    # That matches the places a first-person camera can occupy without clipping
    # into geometry.
    z_top = min(world.shape[2], floor_z + 4)
    walkable: list[tuple[int, int]] = []
    for x in range(world.shape[0]):
        for y in range(world.shape[1]):
            if int(world[x, y, floor_z]) == 0:
                continue
            if np.any(world[x, y, floor_z + 1:z_top] != 0):
                continue
            walkable.append((x, y))
    if not walkable:
        raise AssertionError("failed to find any walkable cells for golden capture")
    return walkable


def sample_pose_specs(
    *,
    cells: list[tuple[int, int]],
    count: int,
    seed: int,
    z: float,
    pitch_mode: str,
    fixed_pitch: float | None = None,
) -> list[dict[str, float | str]]:
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(cells), size=count, replace=len(cells) < count)
    specs: list[dict[str, float | str]] = []
    for pose_idx, cell_idx in enumerate(chosen):
        x_cell, y_cell = cells[int(cell_idx)]
        if pitch_mode == "fixed":
            if fixed_pitch is None:
                raise ValueError("fixed_pitch must be provided for pitch_mode='fixed'")
            pitch = float(fixed_pitch)
        elif pitch_mode == "escape_room":
            pitch = float(rng.uniform(-0.35, 0.25))
        else:
            raise ValueError(f"unsupported pitch_mode={pitch_mode!r}")
        specs.append(
            {
                "name": f"pose_{pose_idx:02d}",
                "x": float(x_cell) + 0.5,
                "y": float(y_cell) + 0.5,
                "z": float(z),
                "yaw": float(rng.uniform(0.0, 2.0 * math.pi)),
                "pitch": pitch,
            }
        )
    return specs


def _capture_pose_sample(environment, pose: dict[str, float | str]) -> dict[str, object]:
    environment.player.pos[0] = environment.player.pos[0].new_tensor(
        [float(pose["x"]), float(pose["y"]), float(pose["z"])]
    )
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = float(pose["yaw"])
    environment.player.pitch[0] = float(pose["pitch"])
    environment.invalidate_render([0])
    environment.render()
    rgba = environment.frame.rgba[0].cpu().numpy().copy()
    depth = environment.frame.depth[0].cpu().numpy().copy()
    return {
        "name": str(pose["name"]),
        "pose": {
            "x": float(pose["x"]),
            "y": float(pose["y"]),
            "z": float(pose["z"]),
            "yaw": float(pose["yaw"]),
            "pitch": float(pose["pitch"]),
        },
        "rgba": encode_array(rgba),
        "depth": encode_array(depth),
    }


def _memory_maze_state(environment):
    return environment.env_state


def build_escape_room_golden_environment(*, render_width: int, render_height: int, exec_mode: int = 0):
    # Engine palette defaults are deterministic in a checkout and a wheel.
    return create_escape_room(
        num_worlds=1,
        auto_reset=False,
        exec_mode=exec_mode,
        render_width=render_width,
        render_height=render_height,
    )


def build_unlit_render_paths_environment(*, exec_mode: int = 0):
    # One deterministic scene that drives the materially different render
    # paths through the public environment renderer in a single frame:
    # opaque cubes, transparent cubes, deferred nodeboxes, a textured mob, an
    # analytic projectile, background sky, and populated light buffers whose
    # contributions unlit mode must suppress.
    environment = create_diamond_env(
        world_seed=7,
        world_size=(64, 64, 64),
        world_shape=(32, 32, 64),
        num_worlds=1,
        auto_reset=False,
        exec_mode=exec_mode,
        render_width=48,
        render_height=48,
        enable_sky_render=True,
        lighting_mode=LightingMode.UNLIT,
    )

    voxels = environment.world.voxels
    voxels[0].fill_(BLOCK_AIR)
    voxels[0, :, :, 0:4] = BLOCK_STONE
    voxels[0, 8:17, 23, 4:9] = BLOCK_STONE
    voxels[0, 12:15, 19, 4] = BLOCK_STONE
    voxels[0, 12:15, 19, 5] = BLOCK_SNOW_LAYER
    voxels[0, 18:21, 19, 4:7] = BLOCK_WATER

    environment.player.pos[0] = environment.player.pos.new_tensor([16.5, 16.5, 4.0])
    environment.player.vel[0].zero_()
    environment.player.yaw[0] = 0.0
    environment.player.pitch[0] = 0.0
    # Keep the comparison representative of ordinary play while deliberately
    # populating every light source that unlit mode must ignore.  Midday and a
    # full sky-light field make the corresponding lit render easy for a human
    # to read; full cave/point-light fields keep those suppression paths in the
    # exact golden too.
    environment.time_of_day[0] = 0.5
    environment.point_light.level.fill_(15)
    environment.sky_light_level.fill_(15)

    mob_runtime = environment._mob_runtime
    mobs = mob_runtime.mobs
    mobs.alive[0].zero_()
    mobs.alive[0, 0] = 1
    mobs.species_id[0, 0] = 0
    mobs.pos[0, 0] = mobs.pos.new_tensor([16.5, 20.5, 4.0])
    mobs.vel[0, 0].zero_()
    mobs.yaw[0, 0] = 0.0
    mobs.ai_state[0, 0] = 0
    mob_runtime._mob_in_window_indices[0].zero_()
    mob_runtime._mob_in_window_indices[0, 0] = 0
    mob_runtime._mob_in_window_count[0] = 1

    projectiles = mob_runtime.projectiles
    projectiles.alive[0].zero_()
    projectiles.alive[0, 0] = 1
    projectiles.pos[0, 0] = projectiles.pos.new_tensor([16.5, 18.0, 5.62])
    projectiles.vel[0, 0].zero_()
    projectiles.life[0, 0] = 1.0

    environment.invalidate_render([0])
    return environment


def capture_render_goldens() -> dict[str, object]:
    escape_environment = build_escape_room_golden_environment(
        render_width=GOLDEN_RENDER_SIZE,
        render_height=GOLDEN_RENDER_SIZE,
    )
    escape_world = escape_environment.world.source_world.cpu().numpy()
    escape_poses = sample_pose_specs(
        cells=detect_walkable_cells(escape_world, floor_z=7),
        count=6,
        seed=11,
        z=8.0,
        pitch_mode="escape_room",
    )

    memory_suites: list[tuple[int, int]] = [(9, 123), (15, 321)]
    suites: dict[str, object] = {
        "escape_room": {
            "env": "escape_room",
            "window_shape": [64, 64, 64],
            "render_size": [GOLDEN_RENDER_SIZE, GOLDEN_RENDER_SIZE],
            "samples": [_capture_pose_sample(escape_environment, pose) for pose in escape_poses],
        }
    }

    unlit_environment = build_unlit_render_paths_environment()
    unlit_pose = {
        "name": "combined_render_paths",
        "x": 16.5,
        "y": 16.5,
        "z": 4.0,
        "yaw": 0.0,
        "pitch": 0.0,
    }
    suites["unlit_render_paths"] = {
        "env": "diamond",
        "window_shape": list(unlit_environment.window_shape),
        "render_size": [48, 48],
        "samples": [_capture_pose_sample(unlit_environment, unlit_pose)],
    }

    for maze_size, rand_seed in memory_suites:
        environment = create_memory_maze(
            maze_size=maze_size,
            num_worlds=1,
            auto_reset=False,
            exec_mode=0,
            rand_seed=rand_seed,
            render_width=GOLDEN_RENDER_SIZE,
            render_height=GOLDEN_RENDER_SIZE,
        )
        world = environment.world.source_world.cpu().numpy()
        pitch = float(environment.player.pitch[0].item())
        poses = sample_pose_specs(
            cells=detect_walkable_cells(world, floor_z=MEMORY_MAZE_FLOOR_Z),
            count=6 if maze_size == 9 else 4,
            seed=maze_size * 17 + rand_seed,
            z=float(environment.player.pos[0, 2].item()),
            pitch_mode="fixed",
            fixed_pitch=pitch,
        )
        suite_name = f"memory_maze_{maze_size}"
        suites[suite_name] = {
            "env": "memory_maze",
            "maze_size": maze_size,
            "rand_seed": rand_seed,
            "layout_seed": int(_memory_maze_state(environment).layout_seed[0].item()),
            "window_shape": [64, 64, 64],
            "render_size": [GOLDEN_RENDER_SIZE, GOLDEN_RENDER_SIZE],
            "samples": [_capture_pose_sample(environment, pose) for pose in poses],
        }

    return {
        "format_version": 1,
        "suites": suites,
    }


def save_render_goldens(manifest: dict[str, object], output_path: Path = GOLDEN_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def load_render_goldens(path: Path = GOLDEN_PATH) -> dict[str, object]:
    return json.loads(path.read_text())
