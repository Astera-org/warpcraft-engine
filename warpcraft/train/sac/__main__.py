from __future__ import annotations

# FlashSAC's CLI combines common Diamond task/seed/checkpoint options with
# its replay and update schedule. Shared options retain their names across
# trainer lanes; algorithm-specific defaults and tuning remain here.

import argparse
import pathlib
import sys

import torch

from ..envs import make_diamond_env
from .config import FlashSACOverrides, build_flashsac_config
from .trainer import run as run_training


from warpcraft.train.diamond_options import (
    DIAMOND_WORKSTATION_TARGETS, DIAMOND_MOVE_SPEED, DIAMOND_LOOK_DELTA_DEG, seed_training_run,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train FlashSAC (arXiv 2604.04539) on the warpcraft diamond lane",
    )
    parser.add_argument("env_name", choices=["diamond"])

    # --- shared with dreamerv3 -----------------------------------------------
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--max-env-steps", type=float, default=1.0e8,
                        help="Total env-step budget. Default 100M.")
    parser.add_argument("--max_iterations", type=int, default=None,
                        help="Soft alias for --max-env-steps (× num_envs × 256).")
    parser.add_argument("--logdir", type=str, default="./logdir/flashsac")
    parser.add_argument("--exec-mode", type=int, default=1, help="0=CPU, 1=CUDA")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)

    # --- FlashSAC knobs -------------------------------------------------------
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=float, default=1.0e6)
    parser.add_argument("--image-size", type=int, default=64,
                        help="Square render size shared by Diamond's camera and the "
                             "FlashSAC encoder input.")
    parser.add_argument("--utd-num", type=int, default=2,
                        help="FlashSAC UTD numerator (default 2).")
    parser.add_argument("--utd-denom", type=int, default=1024,
                        help="FlashSAC UTD denominator (default 1024).")
    parser.add_argument("--warmup-steps", type=int, default=20_000,
                        help="Random-policy env-steps collected before the first update.")
    parser.add_argument("--lr-start", type=float, default=3.0e-4)
    parser.add_argument("--lr-end", type=float, default=1.5e-4)
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="Fixed entropy temperature (we don't auto-tune α; "
                             "FlashSAC paper uses a fixed exploration target).")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.01)
    parser.add_argument("--save-every-steps", type=float, default=200_000.0)

    # --- diamond CLI ---------------------------------------------------------
    parser.add_argument("--diamond-target-milestone", type=int, default=None)
    parser.add_argument("--diamond-target-workstation",
                        choices=sorted(DIAMOND_WORKSTATION_TARGETS), default=None)
    parser.add_argument("--diamond-world-seed", type=int, default=None)
    parser.add_argument("--diamond-max-episode-length", type=int, default=None)

    parser.add_argument("--load-checkpoint", type=str, default=None)
    parser.add_argument("--save-checkpoint", type=str, default=None)

    return parser.parse_args()


def _build_env_kwargs(args: argparse.Namespace) -> dict:
    target_workstation_block = None
    if args.diamond_target_workstation is not None:
        target_workstation_block = DIAMOND_WORKSTATION_TARGETS[args.diamond_target_workstation]

    if args.diamond_max_episode_length is not None:
        max_episode_length = int(args.diamond_max_episode_length)
    elif args.diamond_target_milestone is not None or target_workstation_block is not None:
        max_episode_length = 1024
    else:
        max_episode_length = None

    return {
        "target_milestone": args.diamond_target_milestone,
        "target_workstation_block": target_workstation_block,
        "max_episode_length": max_episode_length,
        "world_seed": args.diamond_world_seed,
        "move_speed": DIAMOND_MOVE_SPEED,
        "look_delta_deg": DIAMOND_LOOK_DELTA_DEG,
        "cam_res": (int(args.image_size), int(args.image_size)),
    }


def _resolve_max_env_steps(args: argparse.Namespace) -> float:
    if args.max_iterations is not None:
        return float(args.max_iterations) * float(args.num_envs) * 256.0
    return float(args.max_env_steps)


def main() -> int:
    args = _parse_args()

    # --- device --------------------------------------------------------------
    if args.exec_mode == 1 and not torch.cuda.is_available():
        print("[FlashSAC] --exec-mode 1 requested but CUDA unavailable; using CPU", file=sys.stderr)
        args.exec_mode = 0
    # --gpu-id places both the simulation and the learner; --seed seeds them.
    device = f"cuda:{int(args.gpu_id)}" if args.exec_mode == 1 else "cpu"
    seed_training_run(int(args.seed))

    mlp_keys = (
        "inventory", "equipped", "inventory_max", "health", "hunger", "breath",
    )

    # --- build config --------------------------------------------------------
    overrides = FlashSACOverrides(
        num_envs=int(args.num_envs),
        max_env_steps=int(_resolve_max_env_steps(args)),
        batch_size=int(args.batch_size),
        buffer_size=int(args.buffer_size),
        image_size=int(args.image_size),
        lr_start=float(args.lr_start),
        lr_end=float(args.lr_end),
        alpha=float(args.alpha),
        gamma=float(args.gamma),
        tau=float(args.tau),
        utd_numerator=int(args.utd_num),
        utd_denominator=int(args.utd_denom),
        warmup_steps=int(args.warmup_steps),
        save_every_steps=int(args.save_every_steps),
        seed=int(args.seed),
        gpu_id=int(args.gpu_id),
        exec_mode=int(args.exec_mode),
    )
    cfg = build_flashsac_config(overrides)
    cfg.device = device

    # --- launch --------------------------------------------------------------
    logdir = pathlib.Path(args.logdir)
    save_checkpoint = pathlib.Path(args.save_checkpoint) if args.save_checkpoint else None
    load_checkpoint = pathlib.Path(args.load_checkpoint) if args.load_checkpoint else None

    print(
        f"[FlashSAC] config: num_envs={cfg.num_envs} max_env_steps={cfg.max_env_steps} "
        f"batch_size={cfg.batch_size} buffer_size={cfg.buffer_size} "
        f"UTD={cfg.utd_numerator}/{cfg.utd_denominator} alpha={cfg.alpha} tau={cfg.tau} "
        f"lr={cfg.lr_start}->{cfg.lr_end} device={cfg.device}",
        flush=True,
    )

    # --- build env -----------------------------------------------------------
    # The environment holds GPU buffers and streams; it is built last, right
    # before the run, and released however the run ends. Built first, a
    # refused config left it open.
    env = make_diamond_env(
        num_envs=int(args.num_envs),
        exec_mode=int(args.exec_mode),
        gpu_id=int(args.gpu_id),
        rand_seed=int(args.seed),
        **_build_env_kwargs(args),
    )
    try:
        run_training(
            cfg=cfg,
            env=env,
            mlp_keys=mlp_keys,
            logdir=logdir,
            save_checkpoint=save_checkpoint,
            load_checkpoint=load_checkpoint,
        )
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
