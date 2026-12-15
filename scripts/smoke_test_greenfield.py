#!/usr/bin/env python3
"""Smoke test: load an imported Greenfield export into the warpcraft runtime and render frames."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from warpcraft.utils.private_state import private_state_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("world_prefix", type=Path)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--exec-mode", type=int, default=1)
    parser.add_argument("--pos", type=float, nargs=3, default=None, help="global (x=mc_x, y=mc_z, z=height)")
    parser.add_argument("--yaw-deg", type=float, default=0.0)
    parser.add_argument("--pitch-deg", type=float, default=0.0)
    parser.add_argument("--out", type=Path, default=private_state_dir() / "greenfield_smoke",
                        help="output prefix (default: ~/.cache/warpcraft/greenfield_smoke)")
    parser.add_argument("--render-size", type=int, default=512)
    parser.add_argument("--window", type=int, nargs=3, default=None, help="active window shape; default = full source")
    args = parser.parse_args()

    import warpcraft.engine.runtime_api as engine
    from warpcraft.engine.player_position import set_player_position
    from warpcraft.engine.runtime_api import render_world
    from warpcraft.engine.world_converters import load_warpcraft_source_world

    source = load_warpcraft_source_world(args.world_prefix, fit_runtime_window=False)
    print(f"source world: shape={source.shape} origin={source.origin_block_coords}")

    window = tuple(args.window) if args.window else tuple(source.shape)
    env = engine.create_world(
        source_world=source,
        exec_mode=args.exec_mode,
        gpu_id=args.gpu_id,
        num_worlds=1,
        auto_reset=False,
        render_width=args.render_size,
        render_height=args.render_size,
        world_shape=window,
        max_episode_steps=1_000_000,
    )
    print(f"window shape: {env.window_shape}, sliding={int(env.sliding.sliding_enabled[0])}")
    print(f"spawned player at pos={env.player.pos[0].tolist()} yaw={float(env.player.yaw[0]):.2f}")

    if args.pos is not None:
        set_player_position(
            env,
            world_indices=[0],
            pos=tuple(args.pos),
            yaw=math.radians(args.yaw_deg),
            pitch=math.radians(args.pitch_deg),
        )
        print(f"teleported to {args.pos} yaw={args.yaw_deg}deg")

    render_world(env, force=True)
    rgba = env.frame.rgba[0].detach().cpu().numpy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    image_path = args.out.with_name(args.out.name + ".png")
    Image.fromarray(rgba).convert("RGB").save(image_path)
    print(f"wrote {image_path}")

    # A few forward steps to prove the sim loop works.
    env.episode.action[:, 0] = 1
    for _ in range(5):
        env.step()
    render_world(env, force=True)
    rgba2 = env.frame.rgba[0].detach().cpu().numpy()
    Image.fromarray(rgba2).convert("RGB").save(args.out.with_name(args.out.name + "_after5.png"))
    print(f"pos after 5 fwd steps: {env.player.pos[0].tolist()}")
    print("OK")


if __name__ == "__main__":
    main()
