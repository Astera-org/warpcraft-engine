#!/usr/bin/env python3
from __future__ import annotations

# Many-rooms edited continuation benchmark.
#
# This isolates the far-render continuation path in a world where the visible
# adjacent room contents come from the persistent source-edit overlay rather than
# the live window.
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_utils import benchmark_device_name, print_benchmark_header
from warpcraft.engine.constants import BLOCK_AIR
from warpcraft.env.many_rooms import (
    BLOCK_COLOR_10,
    ManyRoomsConfig,
    RoomSide,
    compute_room_side_door_coords,
    create_many_rooms,
    room_side_is_open,
)
from warpcraft.utils.action_tensor_contract import clear_actions, clear_resets


def sync_if_needed(exec_mode: int, gpu_id: int) -> None:
    if exec_mode == 1 and torch.cuda.is_available():
        torch.cuda.synchronize(gpu_id)


def persistent_edit_hash_slot_py(source_local_x: int, source_local_y: int, source_local_z: int, hash_capacity: int) -> int:
    mixed = source_local_x * 73856093
    mixed ^= source_local_y * 19349663
    mixed ^= source_local_z * 83492791
    return mixed % hash_capacity if hash_capacity > 0 else 0


def set_player_absolute(environment, abs_x: float, abs_y: float, abs_z: float, *, yaw: float = 0.0) -> None:
    origin_x, origin_y = environment.read_window_origin_xy_for(0)
    environment.player.pos[:, 0].fill_(float(abs_x) - float(origin_x))
    environment.player.pos[:, 1].fill_(float(abs_y) - float(origin_y))
    environment.player.pos[:, 2].fill_(float(abs_z))
    environment.player.vel.zero_()
    environment.player.yaw.fill_(float(yaw))
    environment.player.pitch.zero_()


def seed_overlay_plane(environment, coords: list[tuple[int, int, int]], block: int) -> None:
    environment.world.edit_count.fill_(len(coords))
    environment.world.edit_hash_slot.fill_(-1)
    environment.world.edit_source_x.fill_(-1)
    environment.world.edit_source_y.fill_(-1)
    environment.world.edit_source_z.fill_(-1)
    environment.world.edit_value.zero_()
    environment.world.edit_placed.zero_()
    hash_capacity = int(environment.edit_hash_capacity)
    for world_idx in range(environment.num_worlds):
        for edit_index, (abs_x, abs_y, abs_z) in enumerate(coords):
            source_local_x = abs_x - environment.source_origin_x
            source_local_y = abs_y - environment.source_origin_y
            source_local_z = abs_z - environment.source_origin_z
            environment.world.edit_source_x[world_idx, edit_index] = source_local_x
            environment.world.edit_source_y[world_idx, edit_index] = source_local_y
            environment.world.edit_source_z[world_idx, edit_index] = source_local_z
            environment.world.edit_value[world_idx, edit_index] = block
            slot = persistent_edit_hash_slot_py(source_local_x, source_local_y, source_local_z, hash_capacity)
            while int(environment.world.edit_hash_slot[world_idx, slot].item()) >= 0:
                slot = (slot + 1) % hash_capacity
            environment.world.edit_hash_slot[world_idx, slot] = edit_index


def build_overlay_workload_coords() -> tuple[ManyRoomsConfig, list[tuple[int, int, int]], list[tuple[int, int, int]], tuple[float, float, float]]:
    config = ManyRoomsConfig()
    if not room_side_is_open(config, 5, 5, RoomSide.POS_Y):
        raise AssertionError("expected open positive-Y doorway in canonical benchmark room")
    door_coords = compute_room_side_door_coords(config, 5, 5, RoomSide.POS_Y)
    sample_x, sample_y, _ = door_coords[len(door_coords) // 2]

    coords: list[tuple[int, int, int]] = []
    for abs_x in range(sample_x - 4, sample_x + 5):
        for abs_y in range(sample_y + 2, sample_y + 25):
            coords.append((abs_x, abs_y, 8))

    clear_coords: list[tuple[int, int, int]] = []
    for abs_x in range(sample_x - 6, sample_x + 7):
        for abs_y in range(sample_y + 1, sample_y + 28):
            for abs_z in range(8, 18):
                clear_coords.append((abs_x, abs_y, abs_z))

    camera_pose = (sample_x + 0.5, sample_y - 7.0, 7.6)
    return config, coords, clear_coords, camera_pose


def run_once(
    *,
    num_worlds: int,
    num_renders: int,
    warmup_renders: int,
    exec_mode: int,
    gpu_id: int,
    render_width: int,
    render_height: int,
) -> dict[str, float]:
    config, coords, clear_coords, camera_pose = build_overlay_workload_coords()
    environment = create_many_rooms(
        config=config,
        num_worlds=num_worlds,
        auto_reset=False,
        exec_mode=exec_mode,
        gpu_id=gpu_id,
        world_shape=(64, 64, 64),
        render_width=render_width,
        render_height=render_height,
    )
    for abs_x, abs_y, abs_z in clear_coords:
        environment.world.source_world[abs_x, abs_y, abs_z] = BLOCK_AIR
    environment.episode.reset[:] = 1
    environment.reset_requested_worlds()
    clear_actions(environment.episode.action)
    clear_resets(environment.episode.reset)
    set_player_absolute(environment, *camera_pose, yaw=0.0)
    seed_overlay_plane(environment, coords, BLOCK_COLOR_10)
    environment.invalidate_render()

    for _ in range(warmup_renders):
        environment.render(force=True)
    sync_if_needed(exec_mode, gpu_id)

    t0 = time.perf_counter()
    for _ in range(num_renders):
        environment.render(force=True)
    sync_if_needed(exec_mode, gpu_id)
    elapsed = time.perf_counter() - t0
    return {
        "renders_per_second": num_renders / elapsed,
        "edited_overlay_cells": float(len(coords)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-worlds", type=int, default=4096)
    parser.add_argument("--num-renders", type=int, default=128)
    parser.add_argument("--warmup-renders", type=int, default=16)
    parser.add_argument("--exec-mode", type=int, default=1)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--render-width", type=int, default=65)
    parser.add_argument("--render-height", type=int, default=65)
    args = parser.parse_args()

    print_benchmark_header(
        "warpcraft_many_rooms_edited_continuation_benchmark",
        gpu_id=args.gpu_id,
        torch_cuda_available=int(torch.cuda.is_available()),
        cuda_device_name=benchmark_device_name(args.gpu_id),
        num_worlds=args.num_worlds,
        num_renders=args.num_renders,
        warmup_renders=args.warmup_renders,
        exec_mode=args.exec_mode,
        render_width=args.render_width,
        render_height=args.render_height,
        workload="many_rooms_edited_continuation",
    )
    result = run_once(
        num_worlds=args.num_worlds,
        num_renders=args.num_renders,
        warmup_renders=args.warmup_renders,
        exec_mode=args.exec_mode,
        gpu_id=args.gpu_id,
        render_width=args.render_width,
        render_height=args.render_height,
    )
    print(f"renders_per_second={result['renders_per_second']:.6f}")
    print(f"edited_overlay_cells={int(result['edited_overlay_cells'])}")


if __name__ == "__main__":
    main()
