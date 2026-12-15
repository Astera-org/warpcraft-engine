from __future__ import annotations

# PPO's CLI combines common Diamond task/seed/checkpoint options with its
# own rollout and optimizer settings. Shared options retain their names
# across trainer lanes; each algorithm keeps its own defaults and tuning.
# An auxiliary reward script is trusted local Python exposing
# `compute_reward(state, memory)` and optionally `reset_done`.

import argparse
import pathlib
import sys

import torch

from ..envs import make_diamond_env
from .config import PPOOverrides, build_ppo_config
from .reward_loader import maybe_load_reward_script
from .trainer import run as run_training


from warpcraft.env.diamond.kernels import HEALTH_REWARD_SCALE
from warpcraft.train.diamond_options import (
    DIAMOND_WORKSTATION_TARGETS, DIAMOND_MOVE_SPEED, DIAMOND_LOOK_DELTA_DEG,
    MINECRAFT_TEXTURE_HELP, CAVE_LIGHT_GAMMA_HELP, seed_training_run,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast PPO on warpcraft diamond (Auto MC-Reward compatible)",
    )
    parser.add_argument("env_name", choices=["diamond"])

    # shared with sac / dreamerv3
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--max-env-steps", type=float, default=1.0e8)
    parser.add_argument("--logdir", type=str, default="./logdir/ppo")
    parser.add_argument("--exec-mode", type=int, default=1)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=32)

    # PPO knobs
    parser.add_argument("--rollout-horizon", type=int, default=16)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--update-epochs", type=int, default=2)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--target-kl", type=float, default=0.04)
    parser.add_argument("--lr-start", type=float, default=3.0e-4)
    parser.add_argument("--lr-end", type=float, default=1.5e-4)
    parser.add_argument(
        "--impala-channels", type=int, nargs=3, default=[16, 32, 32], metavar="C",
        help="Channel widths of the three IMPALA encoder stages (default 16 32 32).",
    )
    parser.add_argument("--impala-res-blocks", type=int, default=2,
                        help="Residual blocks per IMPALA encoder stage.")
    parser.add_argument("--embed-dim", type=int, default=256,
                        help="Width of the image embedding the encoder emits.")
    parser.add_argument("--hidden-dim", type=int, default=256,
                        help="Width of the actor and critic trunks.")
    parser.add_argument(
        "--count-explore",
        dest="count_explore_enabled",
        action="store_true",
        help="Enable count-based (SimHash) exploration: a novelty bonus "
             "1/sqrt(lifelong count) x 1/sqrt(episodic count) over the numeric "
             "observation plus height z, added to the advantage after GAE. The "
             "reward and the critic target are unchanged.",
    )
    parser.add_argument(
        "--count-explore-coef",
        type=float,
        default=0.5,
        help="Weight of the unit-std novelty-to-go against the unit-std "
             "extrinsic advantage (only used with --count-explore).",
    )
    parser.add_argument(
        "--count-explore-decay",
        type=float,
        default=1.0,
        help="Per-step decay of the lifelong visit table (only used with "
             "--count-explore). 1.0 keeps a plain count; below 1.0 a cell's count "
             "tracks its recent visit rate.",
    )
    parser.add_argument(
        "--count-explore-lifelong-hash-bits", type=int, default=20,
        help="SimHash code length of the lifelong table: 2^bits buckets "
             "(only used with --count-explore).",
    )
    parser.add_argument(
        "--count-explore-episodic-hash-bits", type=int, default=16,
        help="SimHash code length of the per-env episodic tables: num_envs x 2^bits "
             "counts (only used with --count-explore).",
    )
    parser.add_argument(
        "--count-explore-hash-seed", type=int, default=0,
        help="Seed of the lifelong SimHash projection; the episodic one uses seed + 1. "
             "Independent of --seed, so every run seed shares one bucket geometry.",
    )
    parser.add_argument(
        "--reward-norm",
        dest="reward_norm_enabled",
        action="store_true",
        help="Divide the training reward by the running std of the per-env "
             "discounted return, floored at --reward-norm-floor, so value targets "
             "stay near unit scale as returns grow.",
    )
    parser.add_argument(
        "--reward-norm-floor", type=float, default=1.0,
        help="Smallest divisor --reward-norm uses, which must be positive; with 1.0 "
             "the reward is unchanged until returns spread wider than 1.",
    )
    parser.add_argument(
        "--rnd",
        dest="rnd_enabled",
        action="store_true",
        help="Enable Random Network Distillation intrinsic-reward bonus for "
             "sparse-reward exploration. Adds a (normalized) novelty bonus to "
             "the env reward before GAE — NOT a pure-reward run.",
    )
    parser.add_argument(
        "--rnd-coef",
        type=float,
        default=0.5,
        help="RND intrinsic-reward coefficient (only used with --rnd).",
    )
    parser.add_argument(
        "--sil",
        dest="sil_enabled",
        action="store_true",
        help="Enable Self-Imitation Learning: replay the agent's own "
             "high-return real experiences so rare sparse successes are not "
             "averaged away. Pure-reward (adds no reward).",
    )
    parser.add_argument(
        "--sil-coef",
        type=float,
        default=0.1,
        help="SIL auxiliary-loss coefficient (only used with --sil).",
    )
    parser.add_argument(
        "--sil-updates",
        type=int,
        default=4,
        help="SIL imitation minibatch updates per iteration (only used with --sil).",
    )
    parser.add_argument(
        "--recurrent",
        action="store_true",
        help="Use an LSTM policy (memory across steps) so it can commit to long "
             "temporally-extended behaviours. Pure-reward (architecture only); "
             "forces torch.compile OFF and SIL OFF (sequence-BPTT update path).",
    )
    parser.add_argument("--lstm-hidden", type=int, default=256)
    parser.add_argument(
        "--sticky-prob",
        type=float,
        default=0.0,
        help="Temporally-correlated exploration: probability of repeating the "
             "previous action each step during rollout (committed action runs). "
             "Pure-reward (exploration only). 0 disables.",
    )
    parser.add_argument(
        "--unimix-ratio",
        type=float,
        default=0.0,
        help="Action-probability floor (unimix): mix the policy with a uniform "
             "distribution, π' = (1-ε)·softmax + ε/A, so no action can collapse "
             "below ε/A. Targets the equip wall (equip_iron_pickaxe sits ~0.001, "
             "25× below uniform). Pure-reward — same floor on every action, no "
             "hint. DreamerV3 uses ε=0.01; try 0.03-0.05 here. 0 disables.",
    )
    parser.add_argument(
        "--go-explore-pristine-restore",
        action="store_true",
        help="On Go-Explore restore, rebuild the window from PRISTINE source at "
             "the archived deep origin (intact rock) instead of the agent's dug "
             "tunnels, so a restored deep agent must MINE to move. Keeps inventory "
             "+ milestones; z clamped >=6 above bedrock. Still pure-reward.",
    )
    parser.add_argument(
        "--go-explore",
        dest="go_explore_enabled",
        action="store_true",
        help="Enable Go-Explore state-restart: archive reward-independent "
             "frontier states and restart a fraction of resetting envs from "
             "them. Pure-reward (changes only the initial-state distribution).",
    )
    parser.add_argument(
        "--go-explore-restore-frac",
        type=float,
        default=0.25,
        help="Fraction of resetting envs to restart from the archive "
             "(only used with --go-explore).",
    )
    parser.add_argument(
        "--go-explore-pos-bucket",
        type=int,
        default=16,
        help="Go-Explore cell-key XY position bucket size (blocks). Larger = "
             "coarser/fewer spatial cells, more milestone-depth focus.",
    )
    parser.add_argument(
        "--go-explore-depth-bucket",
        type=int,
        default=8,
        help="Go-Explore cell-key Z (depth) bucket size (blocks). Larger = "
             "coarser/fewer depth cells.",
    )
    parser.add_argument(
        "--go-explore-tool-tier-key",
        action="store_true",
        help="Add the equipped-tool tier (hand/wood/stone/iron) to the "
             "Go-Explore cell key, so the archive separately banks + restarts "
             "the rare 'deep AND iron-equipped' state. Goal-informed (a soft "
             "hint, unlike the domain-agnostic position/milestone key); does "
             "not touch reward or env. Off by default.",
    )
    parser.add_argument(
        "--allowed-actions", type=str, default="",
        help="Comma-separated action indices the policy may take (masked "
             "categorical; others get prob 0). Empty = all 25. For the band test: "
             "\"0,1,2,3,4,5,6,7,8,9,10\" = noop+attack+look+movement only.",
    )
    parser.add_argument(
        "--diamond-spawn-band-z", type=int, default=0,
        help="DIAGNOSTIC: on every reset, force the player's z to this value "
             "(e.g. 12, inside the diamond band). 0 disables. Relaxes the benchmark.",
    )
    parser.add_argument(
        "--diamond-start-equip-iron", action="store_true",
        help="DIAGNOSTIC: on every reset, give an iron pickaxe in inventory AND "
             "equip it (selected_block). Relaxes the benchmark.",
    )
    parser.add_argument("--save-every-steps", type=float, default=200_000.0)
    parser.add_argument("--compile-mode", type=str, default="reduce-overhead",
                        help="torch.compile mode; empty string disables")
    parser.add_argument("--no-amp", action="store_true", help="Disable bf16 autocast")

    # diamond CLI
    parser.add_argument("--diamond-target-milestone", type=int, default=None)
    parser.add_argument("--diamond-target-workstation",
                        choices=sorted(DIAMOND_WORKSTATION_TARGETS), default=None)
    parser.add_argument("--diamond-world-seed", type=int, default=None)
    parser.add_argument("--diamond-max-episode-length", type=int, default=None)
    parser.add_argument(
        "--disable-health-reward",
        action="store_true",
        help="Disable the env's per-step health-delta survival reward (sets its "
             "coefficient to 0), so the agent trains on PURE milestone reward only. "
             "Default keeps the intended survival dynamics (coef 0.01).",
    )

    parser.add_argument("--load-checkpoint", type=str, default=None)
    parser.add_argument("--save-checkpoint", type=str, default=None)

    # Auto MC-Reward
    parser.add_argument("--auxiliary-reward-script", type=str, default=None,
                        help="Path to a Designer-written reward script (Auto MC-Reward). "
                             "WARNING: the script runs as ordinary Python with your user's "
                             "full permissions, unsandboxed; review any script before passing "
                             "it, especially one an LLM wrote. See SECURITY.md.")
    parser.add_argument("--strict-reward-script", action="store_true",
                        help="Crash on reward-script errors (default: log + continue with zero bonus).")
    parser.add_argument("--use-minecraft-textures", action="store_true",
                        help=MINECRAFT_TEXTURE_HELP)
    parser.add_argument("--render-gamma", type=float, default=1.0,
                        help=CAVE_LIGHT_GAMMA_HELP)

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
        "use_minecraft_textures": bool(args.use_minecraft_textures),
        "health_reward_scale": 0.0 if args.disable_health_reward else HEALTH_REWARD_SCALE,
    }


def main() -> int:
    args = _parse_args()

    if args.exec_mode == 1 and not torch.cuda.is_available():
        print("[PPO] --exec-mode 1 requested but CUDA unavailable; using CPU", file=sys.stderr)
        args.exec_mode = 0
    # --gpu-id places both the simulation and the learner; --seed seeds them.
    device = f"cuda:{int(args.gpu_id)}" if args.exec_mode == 1 else "cpu"
    seed_training_run(int(args.seed))

    mlp_keys = (
        "inventory", "equipped", "inventory_max", "health", "hunger", "breath",
    )

    overrides = PPOOverrides(
        num_envs=int(args.num_envs),
        max_env_steps=int(args.max_env_steps),
        image_size=int(args.image_size),
        impala_channels=tuple(int(width) for width in args.impala_channels),
        impala_n_res_blocks=int(args.impala_res_blocks),
        embed_dim=int(args.embed_dim),
        hidden_dim=int(args.hidden_dim),
        rollout_horizon=int(args.rollout_horizon),
        num_minibatches=int(args.num_minibatches),
        update_epochs=int(args.update_epochs),
        clip_ratio=float(args.clip_ratio),
        vf_coef=float(args.vf_coef),
        ent_coef=float(args.ent_coef),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        target_kl=float(args.target_kl),
        rnd_enabled=bool(args.rnd_enabled),
        rnd_coef=float(args.rnd_coef),
        count_explore_enabled=bool(args.count_explore_enabled),
        count_explore_coef=float(args.count_explore_coef),
        count_explore_decay=float(args.count_explore_decay),
        count_explore_lifelong_hash_bits=int(args.count_explore_lifelong_hash_bits),
        count_explore_episodic_hash_bits=int(args.count_explore_episodic_hash_bits),
        count_explore_hash_seed=int(args.count_explore_hash_seed),
        reward_norm_enabled=bool(args.reward_norm_enabled),
        reward_norm_floor=float(args.reward_norm_floor),
        sil_enabled=bool(args.sil_enabled),
        sil_coef=float(args.sil_coef),
        sil_updates=int(args.sil_updates),
        go_explore_enabled=bool(args.go_explore_enabled),
        go_explore_restore_fraction=float(args.go_explore_restore_frac),
        go_explore_pos_bucket=int(args.go_explore_pos_bucket),
        go_explore_depth_bucket=int(args.go_explore_depth_bucket),
        go_explore_restore_blocks=not bool(args.go_explore_pristine_restore),
        go_explore_tool_tier_key=bool(args.go_explore_tool_tier_key),
        recurrent=bool(args.recurrent),
        lstm_hidden=int(args.lstm_hidden),
        sticky_prob=float(args.sticky_prob),
        unimix_ratio=float(args.unimix_ratio),
        render_gamma=float(args.render_gamma),
        allowed_actions=(
            tuple(int(a) for a in args.allowed_actions.split(",") if a.strip() != "")
            if args.allowed_actions.strip() else None
        ),
        diamond_spawn_band_z=int(args.diamond_spawn_band_z),
        diamond_start_equip_iron=bool(args.diamond_start_equip_iron),
        lr_start=float(args.lr_start),
        lr_end=float(args.lr_end),
        save_every_steps=int(args.save_every_steps),
        compile_mode=str(args.compile_mode),
        use_amp=not args.no_amp,
        seed=int(args.seed),
        gpu_id=int(args.gpu_id),
        exec_mode=int(args.exec_mode),
    )
    cfg = build_ppo_config(overrides)
    cfg.device = device

    logdir = pathlib.Path(args.logdir)
    save_checkpoint = pathlib.Path(args.save_checkpoint) if args.save_checkpoint else None
    load_checkpoint = pathlib.Path(args.load_checkpoint) if args.load_checkpoint else None

    reward_script = maybe_load_reward_script(
        pathlib.Path(args.auxiliary_reward_script) if args.auxiliary_reward_script else None,
        num_envs=int(args.num_envs),
        device=torch.device(device),
        strict=bool(args.strict_reward_script),
    )

    print(
        f"[PPO] config: num_envs={cfg.num_envs} max_env_steps={cfg.max_env_steps} "
        f"T={cfg.rollout_horizon} mb={cfg.num_minibatches} epochs={cfg.update_epochs} "
        f"clip={cfg.clip_ratio} ent={cfg.ent_coef} target_kl={cfg.target_kl} "
        f"lr={cfg.lr_start}->{cfg.lr_end} device={cfg.device}",
        flush=True,
    )

    # The environment holds GPU buffers and streams; it is built last, right
    # before the run, and released however the run ends. Built first, a bad
    # reward script or config left it open.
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
            reward_script=reward_script,
        )
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
