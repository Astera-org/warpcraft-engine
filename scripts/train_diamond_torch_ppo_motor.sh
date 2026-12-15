#!/usr/bin/env bash
# Diamond-flat DreamerV3-motor curriculum training script.
#
# Reproducible record of the 20260422 pilot that retrained levels 1-7 from
# scratch after hardcoding DreamerV3's per-action motor scale (12.951 m/s
# walk, 15°/action camera) into train/torch_ppo.py. The stage functions below
# record the rollout, exploration and shaping settings for each level.
#
# Per-level aux shaping introduced to unblock level 7 (stone_pickaxe), kept
# on for level 8+ since the setup-station / sticks / inventory signals stay
# relevant for iron_ore and beyond:
#   * setup-station      +0.5 on placing crafting_table while holding cobble
#   * sticks-with-cobble +0.5 on >=2 sticks AND >=1 cobble simultaneously
#   * inventory          +0.5 on stone_pickaxe first appearing in inventory
#
# Usage: configure the remote runtime and an assigned GPU before launching.
#   export REMOTE=user@gpu.example.org GPU=0
#   export WARPCRAFT_ROOT=/srv/warpcraft RUNS_ROOT=/srv/warpcraft-runs
#   bash scripts/train_diamond_torch_ppo_motor.sh
# Select stages with STAGES="level_6 level_7" in the launch environment.
#
# Each stage is a separately-resumable shell function, so the script can be
# re-run safely after a failure — a stage skips once its `_final.pt`
# checkpoint exists, which is written only when the stage finishes (the
# `_best.pt` checkpoint appears mid-run, so an interrupted stage used to
# count as done). Level 6 onwards typically saturates below 1.0 target
# fraction, so the next stage loads the best checkpoint (captured at the
# peak). A rerun of an unfinished stage replaces that checkpoint only with a
# better iteration, so stopping a stage at its peak loses nothing.

set -euo pipefail

: "${REMOTE:?Set REMOTE to the runtime SSH target}"
: "${GPU:?Set GPU to an assigned device index}"
: "${WARPCRAFT_ROOT:?Set WARPCRAFT_ROOT to the remote checkout path}"
: "${RUNS_ROOT:?Set RUNS_ROOT to the remote output directory}"
WORLD_SEED="${WORLD_SEED:-6}"

# Levels 1-4 rollout sizes. 2048 envs × 256 steps = 524288 SGD samples,
# identical batch size to the original 4096×128 default but half the
# in-flight rollout memory — needed because the wider 387-dim parity state
# tripled the rollout-tensor footprint and the old 4096×256 shape OOMs the
# 80 GB H100. The 256-step window (was 128) doubles the trajectory horizon
# GAE sees per update, which matters for the parity state where gradient
# signal-to-noise is lower per sample and credit needs to propagate
# further back to early actions.
DEFAULT_NUM_ENVS="${DEFAULT_NUM_ENVS:-2048}"
DEFAULT_NUM_STEPS="${DEFAULT_NUM_STEPS:-256}"

# Exploration and horizon settings apply to every level:
#   entropy_coef 0.05  — keep policy stochastic enough to sample rare actions
#                        (place_crafting_table, equip_wooden_pickaxe, …)
#   gamma 0.995        — stretch effective horizon so late-episode rewards
#                        can credit early setup actions
#   lam 0.98 (GAE)     — same; more credit propagation per rollout
#   lr 1.5e-4          — half the default 3e-4; damps first-MLP-layer
#                        instability under the wide 387-dim parity state
#                        whose ~259 near-constant noise dims caused
#                        oscillations at v1's lr=3e-4 (see v3 vs v1 diff).
TUNED_ENTROPY="${TUNED_ENTROPY:-0.05}"
TUNED_GAMMA="${TUNED_GAMMA:-0.995}"
TUNED_LAM="${TUNED_LAM:-0.98}"
TUNED_LR="${TUNED_LR:-1.5e-4}"

# Levels 5+ rollout shape — same SGD batch as default (524288 samples) but
# fewer parallel envs so per-env rollouts cover more steps.
TUNED_NUM_ENVS="${TUNED_NUM_ENVS:-2048}"
TUNED_NUM_STEPS="${TUNED_NUM_STEPS:-256}"
TUNED_EPISODE="${TUNED_EPISODE:-2048}"


# --- helpers -----------------------------------------------------------------

_launch_train() {
    local label="$1"; shift
    local run_root="${RUNS_ROOT}/${label}"
    local log="${run_root}/logs/${label}.log"

    # Local values reach the remote shell only as %q-quoted positional
    # arguments of a quoted script, so a path or flag is never re-parsed as
    # shell syntax there. `--` keeps REMOTE from being read as an ssh option.
    ssh -- "$REMOTE" "mkdir -p $(printf '%q ' "${run_root}/checkpoints" "${run_root}/logs")"
    ssh -- "$REMOTE" "bash -s -- $(printf '%q ' "$WARPCRAFT_ROOT" "$GPU" "$log" "$@")" <<'REMOTE_SCRIPT'
set -euo pipefail
root="$1"; gpu="$2"; log="$3"; shift 3
cd "$root"
CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 \
    /usr/bin/time -f "WALL_SECONDS %e" \
    .venv/bin/python -m warpcraft.train.torch_ppo "$@" \
    2>&1 | tee "$log" \
    | grep -E "^\{'iteration'|^\{'iterations_completed'|WALL_SECONDS"
REMOTE_SCRIPT
}

_skip_if_done() {
    local run_root="${RUNS_ROOT}/$1"
    if ssh -- "$REMOTE" "test -f $(printf '%q' "${run_root}/checkpoints/${2}")"; then
        echo "[skip] $1 — checkpoint already exists"
        return 0
    fi
    return 1
}


# --- stages ------------------------------------------------------------------

# Level 1 — MILESTONE_LOG. From scratch. Saturated at iter 32 (0.9951),
# peak 0.9988 at iter 36. Killed early. 50-iter cap.
stage_level_1() {
    local label=20260422_4k_flat_dreamerv3_motor_level1
    _skip_if_done "$label" level_1_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 0 \
        --diamond-max-episode-length "$TUNED_EPISODE" \
        --num_envs "$DEFAULT_NUM_ENVS" \
        --num_steps_per_env "$DEFAULT_NUM_STEPS" \
        --max_iterations 50 \
        --gamma "$TUNED_GAMMA" \
        --lam "$TUNED_LAM" \
        --entropy-coef "$TUNED_ENTROPY" \
        --lr "$TUNED_LR" \
        --exec-mode 1 \
        --log-every 1 \
        --save-best-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_1_best.pt" \
        --save-checkpoint      "${RUNS_ROOT}/${label}/checkpoints/level_1_final.pt"
}

# Level 2 — MILESTONE_PLANKS. Saturated iter 22 (0.9995), killed iter 26.
stage_level_2() {
    local label=20260422_4k_flat_dreamerv3_motor_level2
    _skip_if_done "$label" level_2_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 1 \
        --diamond-max-episode-length "$TUNED_EPISODE" \
        --num_envs "$DEFAULT_NUM_ENVS" \
        --num_steps_per_env "$DEFAULT_NUM_STEPS" \
        --max_iterations 50 \
        --gamma "$TUNED_GAMMA" \
        --lam "$TUNED_LAM" \
        --entropy-coef "$TUNED_ENTROPY" \
        --lr "$TUNED_LR" \
        --exec-mode 1 \
        --log-every 1 \
        --load-checkpoint "${RUNS_ROOT}/20260422_4k_flat_dreamerv3_motor_level1/checkpoints/level_1_best.pt" \
        --save-best-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_2_best.pt" \
        --save-checkpoint      "${RUNS_ROOT}/${label}/checkpoints/level_2_final.pt"
}

# Level 3 — MILESTONE_STICK. Saturated iter 40 (0.9958), killed iter 42.
stage_level_3() {
    local label=20260422_4k_flat_dreamerv3_motor_level3
    _skip_if_done "$label" level_3_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 2 \
        --diamond-max-episode-length "$TUNED_EPISODE" \
        --num_envs "$DEFAULT_NUM_ENVS" \
        --num_steps_per_env "$DEFAULT_NUM_STEPS" \
        --max_iterations 50 \
        --gamma "$TUNED_GAMMA" \
        --lam "$TUNED_LAM" \
        --entropy-coef "$TUNED_ENTROPY" \
        --lr "$TUNED_LR" \
        --exec-mode 1 \
        --log-every 1 \
        --load-checkpoint "${RUNS_ROOT}/20260422_4k_flat_dreamerv3_motor_level2/checkpoints/level_2_best.pt" \
        --save-best-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_3_best.pt" \
        --save-checkpoint      "${RUNS_ROOT}/${label}/checkpoints/level_3_final.pt"
}

# Level 4 — MILESTONE_CRAFTING_TABLE. Saturated iter 19 (0.9954), killed iter 20.
stage_level_4() {
    local label=20260422_4k_flat_dreamerv3_motor_level4
    _skip_if_done "$label" level_4_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 3 \
        --diamond-max-episode-length "$TUNED_EPISODE" \
        --num_envs "$DEFAULT_NUM_ENVS" \
        --num_steps_per_env "$DEFAULT_NUM_STEPS" \
        --max_iterations 50 \
        --gamma "$TUNED_GAMMA" \
        --lam "$TUNED_LAM" \
        --entropy-coef "$TUNED_ENTROPY" \
        --lr "$TUNED_LR" \
        --exec-mode 1 \
        --log-every 1 \
        --load-checkpoint "${RUNS_ROOT}/20260422_4k_flat_dreamerv3_motor_level3/checkpoints/level_3_best.pt" \
        --save-best-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_4_best.pt" \
        --save-checkpoint      "${RUNS_ROOT}/${label}/checkpoints/level_4_final.pt"
}

# Level 5 — MILESTONE_WOODEN_PICKAXE. Tuned config kicks in here because the
# inherited craft-chain depth makes exploration harder. Captured at iter 92
# (0.9941). Needed 92 iters vs the old-motor pilot's ~250 — biggest motor-
# scale win pre-level-6.
stage_level_5() {
    local label=20260422_4k_flat_dreamerv3_motor_level5
    _skip_if_done "$label" level_5_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 4 \
        --diamond-max-episode-length "$TUNED_EPISODE" \
        --num_envs "$TUNED_NUM_ENVS" \
        --num_steps_per_env "$TUNED_NUM_STEPS" \
        --max_iterations 300 \
        --gamma "$TUNED_GAMMA" \
        --lam "$TUNED_LAM" \
        --entropy-coef "$TUNED_ENTROPY" \
        --lr "$TUNED_LR" \
        --exec-mode 1 \
        --log-every 1 \
        --load-checkpoint "${RUNS_ROOT}/20260422_4k_flat_dreamerv3_motor_level4/checkpoints/level_4_best.pt" \
        --save-best-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_5_best.pt" \
        --save-checkpoint      "${RUNS_ROOT}/${label}/checkpoints/level_5_final.pt"
}

# Level 6 — MILESTONE_COBBLESTONE. Vanilla tuned config still works; new
# motor scale is enough to unblock. Peak 0.946 at iter 206 (accepted as
# good-enough after ~20 iters of plateau without progress). This is the
# bottom of the per-milestone saturation — later levels sit in the 0.7-0.9
# range even with aux shaping.
stage_level_6() {
    local label=20260422_4k_flat_dreamerv3_motor_level6
    _skip_if_done "$label" level_6_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 5 \
        --diamond-max-episode-length "$TUNED_EPISODE" \
        --num_envs "$TUNED_NUM_ENVS" \
        --num_steps_per_env "$TUNED_NUM_STEPS" \
        --max_iterations 300 \
        --gamma "$TUNED_GAMMA" \
        --lam "$TUNED_LAM" \
        --entropy-coef "$TUNED_ENTROPY" \
        --lr "$TUNED_LR" \
        --exec-mode 1 \
        --log-every 1 \
        --load-checkpoint "${RUNS_ROOT}/20260422_4k_flat_dreamerv3_motor_level5/checkpoints/level_5_best.pt" \
        --save-best-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_6_best.pt" \
        --save-checkpoint      "${RUNS_ROOT}/${label}/checkpoints/level_6_final.pt"
}

# Level 7 — MILESTONE_STONE_PICKAXE. Vanilla PPO, entropy-bump, RND, and
# 1024×512 longer-episode configs all failed to exceed 0.10 target fraction.
# Three-aux shaping unlocked the craft chain — peak 0.756 at iter 180.
#   * setup-station (+0.5, placing crafting_table w/ cobble): teaches the
#     agent to set up a craft station underground near stone instead of
#     leaving the only crafting_table on the surface.
#   * sticks-with-cobble (+0.5, >=2 sticks AND >=1 cobble simultaneously):
#     rewards having all stick-and-cobble prereqs for stone_pickaxe at the
#     same time. A plain sticks aux fires too early (before wooden_pickaxe
#     consumes them); combining with cobble pins the signal to the right
#     point in the chain.
#   * inventory stone_pickaxe (+0.5): fires once when stone_pickaxe first
#     appears in inventory = successful craft. Weakest signal on its own
#     but bumps reward once the other two have scaffolded the behavior.
# The best.pt label is level_7_sticks_v2_best.pt (v1 had a main-arg-wiring
# bug that disabled sticks-aux; kept the v2 suffix in the label).
stage_level_7() {
    local label=20260422_4k_flat_dreamerv3_motor_level7_sticks_v2
    _skip_if_done "$label" level_7_sticks_v2_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 6 \
        --diamond-max-episode-length "$TUNED_EPISODE" \
        --num_envs "$TUNED_NUM_ENVS" \
        --num_steps_per_env "$TUNED_NUM_STEPS" \
        --max_iterations 300 \
        --gamma "$TUNED_GAMMA" \
        --lam "$TUNED_LAM" \
        --entropy-coef "$TUNED_ENTROPY" \
        --lr "$TUNED_LR" \
        --exec-mode 1 \
        --log-every 1 \
        --load-checkpoint "${RUNS_ROOT}/20260422_4k_flat_dreamerv3_motor_level6/checkpoints/level_6_best.pt" \
        --save-best-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_7_sticks_v2_best.pt" \
        --save-checkpoint      "${RUNS_ROOT}/${label}/checkpoints/level_7_sticks_v2_final.pt"
}

# Level 8 — MILESTONE_IRON_ORE. Loads level-7 best, keeps the same three
# auxes because iron mining reuses the stone_pickaxe chain (same craft
# station placement, same ingredient assembly) plus adds the deeper-Z
# exploration for iron_ore. Results TBD.
stage_level_8() {
    local label=20260422_4k_flat_dreamerv3_motor_level8
    _skip_if_done "$label" level_8_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 7 \
        --diamond-max-episode-length "$TUNED_EPISODE" \
        --num_envs "$TUNED_NUM_ENVS" \
        --num_steps_per_env "$TUNED_NUM_STEPS" \
        --max_iterations 300 \
        --gamma "$TUNED_GAMMA" \
        --lam "$TUNED_LAM" \
        --entropy-coef "$TUNED_ENTROPY" \
        --lr "$TUNED_LR" \
        --exec-mode 1 \
        --log-every 1 \
        --load-checkpoint "${RUNS_ROOT}/20260422_4k_flat_dreamerv3_motor_level7_sticks_v2/checkpoints/level_7_sticks_v2_best.pt" \
        --save-best-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_8_best.pt" \
        --save-checkpoint      "${RUNS_ROOT}/${label}/checkpoints/level_8_final.pt"
}


# --- driver ------------------------------------------------------------------

STAGES="${STAGES:-level_1 level_2 level_3 level_4 level_5 level_6 level_7 level_8}"

# Split the stage list on whitespace without expanding glob characters.
set -f
for stage in $STAGES; do
    echo "[stage] ${stage}"
    stage_fn="stage_${stage}"
    if ! declare -F "$stage_fn" >/dev/null; then
        echo "[error] unknown stage: ${stage}"
        exit 1
    fi
    "$stage_fn"
done
