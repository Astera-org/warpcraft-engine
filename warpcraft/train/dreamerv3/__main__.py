from __future__ import annotations

# DreamerV3's CLI connects batched Diamond transitions to replay sequences
# and world-model updates. Common task/seed/checkpoint options retain their
# names across trainer lanes; replay and model settings belong to Dreamer.
# Training uses an environment-step budget. The `max_iterations` alias
# translates an existing curriculum's iteration count into that budget.

import argparse
import pathlib
from dataclasses import asdict

import torch

from . import _vendored
from .batched_env import BatchedDiamondEnv
from .config import DreamerV3Overrides, build_dreamerv3_config


from warpcraft.train.diamond_options import (
    DIAMOND_WORKSTATION_TARGETS, DIAMOND_MOVE_SPEED, DIAMOND_LOOK_DELTA_DEG,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DreamerV3 (r2dreamer) on the warpcraft diamond lane",
    )
    parser.add_argument("env_name", choices=["diamond"])
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument(
        "--max-env-steps", type=float, default=1.0e6,
        help="Total env-step budget. DreamerV3 is step-budgeted, not "
             "iteration-budgeted; default 1M matches Crafter-class runs.",
    )
    parser.add_argument(
        "--max_iterations", type=int, default=None,
        help="Soft alias for `--max-env-steps`. Multiplies "
             "max_iterations × num_envs × 256 to land in PPO's iteration ↔ "
             "env-step ballpark, so curriculum scripts written for "
             "torch_ppo run without surgery.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exec-mode", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--logdir", type=str, default="./logdir/dreamerv3")
    parser.add_argument(
        "--batch-size", type=int, default=16,
        help="Replay-buffer batch size for world-model updates.",
    )
    parser.add_argument(
        "--batch-length", type=int, default=64,
        help="Sequence length of replay samples (T).",
    )
    parser.add_argument(
        "--train-ratio", type=float, default=512.0,
        help="Data steps per model update. Higher = fewer model updates per "
             "env step. Default 512 matches r2dreamer's Crafter recipe.",
    )
    parser.add_argument(
        "--buffer-size", type=float, default=5.0e5,
        help="Maximum replay storage in transitions.",
    )
    parser.add_argument(
        "--no-compile", action="store_true",
        help="Disable torch.compile of the model update path. Speeds up "
             "first iteration at the cost of long-run throughput.",
    )
    parser.add_argument(
        "--save-every-steps", type=float, default=0,
        help="Save the agent checkpoint every N env steps during training. "
             "0 (default) = save only at exit (upstream behavior). Useful "
             "for curriculum runs where you want to bootstrap the next "
             "stage before the budget elapses.",
    )
    parser.add_argument(
        "--model-size",
        choices=("size3M", "size6M", "size12M", "size25M", "size50M", "size100M", "size200M", "size400M"),
        default="size12M",
        help="World-model size preset (mirrors r2dreamer's "
             "configs/model/sizeNN.yaml). Default size12M matches the "
             "Crafter recipe; size50M+ is the regime where DreamerV3's "
             "headline numbers come from. Bigger models exploit warpcraft's "
             "high-throughput env stepping by absorbing more state diversity "
             "per gradient step. GPU memory scales roughly linearly with the "
             "size suffix.",
    )
    parser.add_argument(
        "--prioritized-replay", action="store_true",
        help="Value-prioritized replay: bias world-model training samples "
             "toward valuable (deep-milestone) trajectories, with a uniform "
             "coverage floor. Pair with a high --num_envs for cheap diverse "
             "collection. Pure-reward (no obs hint).",
    )
    parser.add_argument("--prioritized-oversample", type=int, default=4)
    parser.add_argument("--prioritized-alpha", type=float, default=1.0)
    parser.add_argument("--prioritized-floor", type=float, default=1.0)

    # Diamond curriculum flags — identical to torch_ppo's surface.
    parser.add_argument("--diamond-target-milestone", type=int, default=None)
    parser.add_argument(
        "--diamond-target-workstation",
        choices=sorted(DIAMOND_WORKSTATION_TARGETS),
        default=None,
    )
    parser.add_argument("--diamond-world-seed", type=int, default=None)
    parser.add_argument(
        "--diamond-max-episode-length", type=int, default=None,
        help="Override episode length. None = 1024 on curriculum runs, else "
             "the DiamondEnvConfig default (36000).",
    )

    parser.add_argument("--load-checkpoint", type=str, default=None)
    parser.add_argument("--save-checkpoint", type=str, default=None)
    parser.add_argument("--save-best-checkpoint", type=str, default=None)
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
    }


def _resolve_max_env_steps(args: argparse.Namespace) -> float:
    if args.max_iterations is not None:
        # PPO-shaped iteration count → DreamerV3 step budget. 256 is the
        # tuned-config per-env rollout length used by the curriculum
        # script's level 5+ stages, and matches level 1-4 rollouts after
        # accounting for the 4× higher num_envs there.
        return float(args.max_iterations) * float(args.num_envs) * 256.0
    return float(args.max_env_steps)


def _save_state(agent, path: pathlib.Path, *, metadata: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "agent_state_dict": agent.state_dict(),
        "optims_state_dict": _vendored.tools.recursively_collect_optim_state_dict(agent),
        # `model_kind` is the type marker the web viewer uses to pick the
        # right model class when loading a checkpoint. Without it the
        # viewer can't tell a DreamerV3 checkpoint from a PPO checkpoint
        # (both are .pt files) — see warpcraft/utils/web_viewer.py:load_viewer_policy.
        "model_kind": "dreamerv3",
        "torch_rng_state": torch.get_rng_state(),
        "scheduler_state_dict": agent._scheduler.state_dict(),
        "scaler_state_dict": agent._scaler.state_dict(),
        "slow_value_updates": agent._slow_value_updates,
    }
    if agent.device.type == 'cuda':
        payload['cuda_rng_state'] = torch.cuda.get_rng_state(agent.device)
    if agent.rep_loss == 'dreamerpro':
        payload['ema_updates'] = agent._ema_updates
    if metadata is not None:
        payload.update(metadata)
    from warpcraft.train.checkpoint_io import save_training_checkpoint
    save_training_checkpoint(payload, path)


def _restore_state(agent, payload: dict) -> None:
    agent.load_state_dict(payload['agent_state_dict'])
    _vendored.tools.recursively_load_optim_state_dict(agent,payload['optims_state_dict'])
    # Older weight/optimizer checkpoints predate these continuation fields.
    if 'scheduler_state_dict' in payload:
        agent._scheduler.load_state_dict(payload['scheduler_state_dict'])
        agent._scaler.load_state_dict(payload['scaler_state_dict'])
        agent._slow_value_updates = payload['slow_value_updates']
    if 'ema_updates' in payload:
        agent._ema_updates = payload['ema_updates']
    if 'torch_rng_state' in payload:
        torch.set_rng_state(payload['torch_rng_state'].cpu())
    if agent.device.type == 'cuda' and 'cuda_rng_state' in payload:
        torch.cuda.set_rng_state(payload['cuda_rng_state'].cpu(),agent.device)


def main() -> None:
    args = _parse_args()
    env_kwargs = _build_env_kwargs(args)
    # The simulation runs on the learner's device and is seeded with --seed;
    # it used to start on the default GPU whatever --device named.
    device = torch.device(args.device)
    env_kwargs["gpu_id"] = int(device.index or 0) if device.type == "cuda" else 0
    env_kwargs["rand_seed"] = int(args.seed)

    overrides = DreamerV3Overrides(
        device=args.device,
        seed=args.seed,
        num_envs=args.num_envs,
        eval_envs=0,
        image_size=64,  # matches FPVEnvConfig.cam_res
        steps=_resolve_max_env_steps(args),
        train_ratio=args.train_ratio,
        batch_size=args.batch_size,
        batch_length=args.batch_length,
        buffer_size=args.buffer_size,
        compile=not args.no_compile,
        logdir=args.logdir,
        model_size=args.model_size,
        save_every_steps=float(args.save_every_steps),
        prioritized_replay=args.prioritized_replay,
        prioritized_oversample=args.prioritized_oversample,
        prioritized_alpha=args.prioritized_alpha,
        prioritized_floor=args.prioritized_floor,
    )
    config = build_dreamerv3_config(overrides)

    logdir = pathlib.Path(config.logdir).expanduser()
    logdir.mkdir(parents=True, exist_ok=True)
    print("Logdir", logdir)

    _vendored.tools.set_seed_everywhere(int(config.seed))
    if bool(config.deterministic_run):
        _vendored.tools.enable_deterministic_run()

    logger = _vendored.tools.Logger(logdir)
    logger.log_hydra_config(config)

    train_envs = BatchedDiamondEnv(
        num_envs=int(config.env.env_num),
        exec_mode=int(args.exec_mode),
        env_kwargs=env_kwargs,
    )

    # The environment holds GPU buffers and streams; release them however the
    # run ends, a refused checkpoint included.
    try:
        print("Creating Dreamer agent…")
        agent = _vendored.Dreamer(
            config.model,
            train_envs.observation_space,
            train_envs.action_space,
        ).to(config.device)

        if args.load_checkpoint is not None:
            from warpcraft.train.checkpoint_io import load_training_checkpoint
            ckpt = load_training_checkpoint(pathlib.Path(args.load_checkpoint),model_kind='dreamerv3',device=config.device)
            if 'model_size' in ckpt and ckpt['model_size'] != args.model_size:
                raise ValueError('checkpoint model_size does not match the requested Dreamer model')
            _restore_state(agent,ckpt)
            start_step = int(ckpt.get('env_step', 0))
        else:
            start_step = 0

        replay_buffer = _vendored.Buffer(config.buffer)

        # OnlineTrainer's eval path expects a real eval env — pass `train_envs`
        # as a stand-in only when eval is disabled. We hard-disable eval by
        # setting eval_episode_num=0, which makes the trainer skip the eval
        # branch entirely, so the shared-env aliasing is never exercised.
        trainer = _vendored.OnlineTrainer(
            config.trainer,
            replay_buffer,
            logger,
            logdir,
            train_envs,
            train_envs,
        )

        # Metadata baked into every checkpoint. The web viewer reads these
        # back to reconstruct the agent (model_size is needed because the
        # network architecture isn't recoverable from state_dict shapes alone)
        # and to apply the same env-config knobs the policy trained under
        # (move_speed, look_delta_deg, world_seed, …) so on-screen replay
        # matches training.
        checkpoint_metadata = {
            "env_name": args.env_name,
            "model_size": args.model_size,
            "diamond_world_seed": args.diamond_world_seed,
            "diamond_move_speed": DIAMOND_MOVE_SPEED,
            "diamond_look_delta_deg": DIAMOND_LOOK_DELTA_DEG,
        }

        # Periodic checkpoint callback. Saves to the same path the final
        # `--save-checkpoint` would, so a mid-run kill leaves an interruptible
        # snapshot at the exact path the curriculum script expects to load.
        save_callback = None
        if args.save_checkpoint is not None and float(args.save_every_steps) > 0:
            save_path = pathlib.Path(args.save_checkpoint)
            def save_callback(step):  # noqa: E306
                print(f"[periodic-checkpoint] step={step} → {save_path}")
                _save_state(agent, save_path, metadata={**checkpoint_metadata, "env_step": int(step)})

        # A loaded checkpoint's env-step count carries on; this run still
        # trains --max-env-steps more (each curriculum stage is its own
        # budget). The count used to restart at 0.
        final_step = trainer.begin(agent, save_callback=save_callback, start_step=start_step)
        checkpoint_metadata["env_step"] = int(final_step)

        if args.save_checkpoint is not None:
            _save_state(agent, pathlib.Path(args.save_checkpoint), metadata=checkpoint_metadata)
        # `--save-best-checkpoint` is accepted for curriculum-script parity;
        # tracking "best" requires a per-iteration metric the upstream trainer
        # doesn't expose, so we save the final agent here as a stand-in.
        if args.save_best_checkpoint is not None:
            _save_state(agent, pathlib.Path(args.save_best_checkpoint), metadata=checkpoint_metadata)
    finally:
        train_envs.close()

    print(asdict(overrides))


if __name__ == "__main__":
    main()
