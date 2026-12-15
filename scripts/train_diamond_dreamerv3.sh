#!/usr/bin/env bash
# Run Diamond DreamerV3 curriculum stages as separate resumable training jobs.
# Each stage consumes the previous checkpoint and skips if its own final
# checkpoint is present. Replay batch shape and training ratio control model
# updates independently of the number of simultaneous environment rollouts.
# Choose a batch size and model that fit the assigned GPU.
#
# Usage: configure the remote runtime and an assigned GPU before launching.
#   export REMOTE=user@gpu.example.org GPU=0
#   export WARPCRAFT_ROOT=/srv/warpcraft RUNS_ROOT=/srv/warpcraft-runs
#   bash scripts/train_diamond_dreamerv3.sh
# Select stages with STAGES="level_6 level_7" in the launch environment.
#

set -euo pipefail

: "${REMOTE:?Set REMOTE to the runtime SSH target}"
: "${GPU:?Set GPU to an assigned device index}"
: "${WARPCRAFT_ROOT:?Set WARPCRAFT_ROOT to the remote checkout path}"
: "${RUNS_ROOT:?Set RUNS_ROOT to the remote output directory}"
WORLD_SEED="${WORLD_SEED:-6}"

# Default rollout, replay and model settings for the curriculum.
# Override these in the launch environment for the assigned runtime.
NUM_ENVS="${NUM_ENVS:-1024}"
TRAIN_RATIO="${TRAIN_RATIO:-512}"
BATCH_SIZE="${BATCH_SIZE:-128}"
BATCH_LENGTH="${BATCH_LENGTH:-64}"
BUFFER_SIZE="${BUFFER_SIZE:-5e5}"
EPISODE_LIMIT="${EPISODE_LIMIT:-36000}"
MODEL_SIZE="${MODEL_SIZE:-size50M}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-100000}"


EARLY_STEPS="${EARLY_STEPS:-1.0e6}"   # levels 1-4
TUNED_STEPS="${TUNED_STEPS:-3.0e6}"   # levels 5+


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
    .venv/bin/python -m warpcraft.train.dreamerv3 "$@" \
    2>&1 | tee "$log" \
    | grep -E "^\[[0-9]+\]|episode/score|train/opt/updates|train/loss|WALL_SECONDS"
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

stage_level_1() {
    local label=20260504_dreamerv3_level1
    _skip_if_done "$label" level_1_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 0 \
        --diamond-max-episode-length "$EPISODE_LIMIT" \
        --save-every-steps "$SAVE_EVERY_STEPS" \
        --num_envs "$NUM_ENVS" \
        --max-env-steps "$EARLY_STEPS" \
        --train-ratio "$TRAIN_RATIO" \
        --batch-size "$BATCH_SIZE" \
        --batch-length "$BATCH_LENGTH" \
        --model-size "$MODEL_SIZE" \
        --buffer-size "$BUFFER_SIZE" \
        --logdir "${RUNS_ROOT}/${label}/logs/tb" \
        --exec-mode 1 \
        --save-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_1_final.pt"
}

stage_level_2() {
    local label=20260504_dreamerv3_level2
    _skip_if_done "$label" level_2_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 1 \
        --diamond-max-episode-length "$EPISODE_LIMIT" \
        --save-every-steps "$SAVE_EVERY_STEPS" \
        --num_envs "$NUM_ENVS" \
        --max-env-steps "$EARLY_STEPS" \
        --train-ratio "$TRAIN_RATIO" \
        --batch-size "$BATCH_SIZE" \
        --batch-length "$BATCH_LENGTH" \
        --model-size "$MODEL_SIZE" \
        --buffer-size "$BUFFER_SIZE" \
        --logdir "${RUNS_ROOT}/${label}/logs/tb" \
        --exec-mode 1 \
        --load-checkpoint "${RUNS_ROOT}/20260504_dreamerv3_level1/checkpoints/level_1_final.pt" \
        --save-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_2_final.pt"
}

stage_level_3() {
    local label=20260504_dreamerv3_level3
    _skip_if_done "$label" level_3_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 2 \
        --diamond-max-episode-length "$EPISODE_LIMIT" \
        --save-every-steps "$SAVE_EVERY_STEPS" \
        --num_envs "$NUM_ENVS" \
        --max-env-steps "$EARLY_STEPS" \
        --train-ratio "$TRAIN_RATIO" \
        --batch-size "$BATCH_SIZE" \
        --batch-length "$BATCH_LENGTH" \
        --model-size "$MODEL_SIZE" \
        --buffer-size "$BUFFER_SIZE" \
        --logdir "${RUNS_ROOT}/${label}/logs/tb" \
        --exec-mode 1 \
        --load-checkpoint "${RUNS_ROOT}/20260504_dreamerv3_level2/checkpoints/level_2_final.pt" \
        --save-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_3_final.pt"
}

stage_level_4() {
    local label=20260504_dreamerv3_level4
    _skip_if_done "$label" level_4_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 3 \
        --diamond-max-episode-length "$EPISODE_LIMIT" \
        --save-every-steps "$SAVE_EVERY_STEPS" \
        --num_envs "$NUM_ENVS" \
        --max-env-steps "$EARLY_STEPS" \
        --train-ratio "$TRAIN_RATIO" \
        --batch-size "$BATCH_SIZE" \
        --batch-length "$BATCH_LENGTH" \
        --model-size "$MODEL_SIZE" \
        --buffer-size "$BUFFER_SIZE" \
        --logdir "${RUNS_ROOT}/${label}/logs/tb" \
        --exec-mode 1 \
        --load-checkpoint "${RUNS_ROOT}/20260504_dreamerv3_level3/checkpoints/level_3_final.pt" \
        --save-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_4_final.pt"
}

stage_level_5() {
    local label=20260504_dreamerv3_level5
    _skip_if_done "$label" level_5_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 4 \
        --diamond-max-episode-length "$EPISODE_LIMIT" \
        --save-every-steps "$SAVE_EVERY_STEPS" \
        --num_envs "$NUM_ENVS" \
        --max-env-steps "$TUNED_STEPS" \
        --train-ratio "$TRAIN_RATIO" \
        --batch-size "$BATCH_SIZE" \
        --batch-length "$BATCH_LENGTH" \
        --model-size "$MODEL_SIZE" \
        --buffer-size "$BUFFER_SIZE" \
        --logdir "${RUNS_ROOT}/${label}/logs/tb" \
        --exec-mode 1 \
        --load-checkpoint "${RUNS_ROOT}/20260504_dreamerv3_level4/checkpoints/level_4_final.pt" \
        --save-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_5_final.pt"
}

stage_level_6() {
    local label=20260504_dreamerv3_level6
    _skip_if_done "$label" level_6_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 5 \
        --diamond-max-episode-length "$EPISODE_LIMIT" \
        --save-every-steps "$SAVE_EVERY_STEPS" \
        --num_envs "$NUM_ENVS" \
        --max-env-steps "$TUNED_STEPS" \
        --train-ratio "$TRAIN_RATIO" \
        --batch-size "$BATCH_SIZE" \
        --batch-length "$BATCH_LENGTH" \
        --model-size "$MODEL_SIZE" \
        --buffer-size "$BUFFER_SIZE" \
        --logdir "${RUNS_ROOT}/${label}/logs/tb" \
        --exec-mode 1 \
        --load-checkpoint "${RUNS_ROOT}/20260504_dreamerv3_level5/checkpoints/level_5_final.pt" \
        --save-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_6_final.pt"
}

stage_level_7() {
    local label=20260504_dreamerv3_level7
    _skip_if_done "$label" level_7_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 6 \
        --diamond-max-episode-length "$EPISODE_LIMIT" \
        --save-every-steps "$SAVE_EVERY_STEPS" \
        --num_envs "$NUM_ENVS" \
        --max-env-steps "$TUNED_STEPS" \
        --train-ratio "$TRAIN_RATIO" \
        --batch-size "$BATCH_SIZE" \
        --batch-length "$BATCH_LENGTH" \
        --model-size "$MODEL_SIZE" \
        --buffer-size "$BUFFER_SIZE" \
        --logdir "${RUNS_ROOT}/${label}/logs/tb" \
        --exec-mode 1 \
        --load-checkpoint "${RUNS_ROOT}/20260504_dreamerv3_level6/checkpoints/level_6_final.pt" \
        --save-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_7_final.pt"
}

stage_level_8() {
    local label=20260504_dreamerv3_level8
    _skip_if_done "$label" level_8_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 7 \
        --diamond-max-episode-length "$EPISODE_LIMIT" \
        --save-every-steps "$SAVE_EVERY_STEPS" \
        --num_envs "$NUM_ENVS" \
        --max-env-steps "$TUNED_STEPS" \
        --train-ratio "$TRAIN_RATIO" \
        --batch-size "$BATCH_SIZE" \
        --batch-length "$BATCH_LENGTH" \
        --model-size "$MODEL_SIZE" \
        --buffer-size "$BUFFER_SIZE" \
        --logdir "${RUNS_ROOT}/${label}/logs/tb" \
        --exec-mode 1 \
        --load-checkpoint "${RUNS_ROOT}/20260504_dreamerv3_level7/checkpoints/level_7_final.pt" \
        --save-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_8_final.pt"
}

stage_level_9() {
    local label=20260504_dreamerv3_level9
    _skip_if_done "$label" level_9_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 8 \
        --diamond-max-episode-length "$EPISODE_LIMIT" \
        --save-every-steps "$SAVE_EVERY_STEPS" \
        --num_envs "$NUM_ENVS" \
        --max-env-steps "$TUNED_STEPS" \
        --train-ratio "$TRAIN_RATIO" \
        --batch-size "$BATCH_SIZE" \
        --batch-length "$BATCH_LENGTH" \
        --model-size "$MODEL_SIZE" \
        --buffer-size "$BUFFER_SIZE" \
        --logdir "${RUNS_ROOT}/${label}/logs/tb" \
        --exec-mode 1 \
        --load-checkpoint "${RUNS_ROOT}/20260504_dreamerv3_level8/checkpoints/level_8_final.pt" \
        --save-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_9_final.pt"
}

stage_level_10() {
    local label=20260504_dreamerv3_level10
    _skip_if_done "$label" level_10_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 9 \
        --diamond-max-episode-length "$EPISODE_LIMIT" \
        --save-every-steps "$SAVE_EVERY_STEPS" \
        --num_envs "$NUM_ENVS" \
        --max-env-steps "$TUNED_STEPS" \
        --train-ratio "$TRAIN_RATIO" \
        --batch-size "$BATCH_SIZE" \
        --batch-length "$BATCH_LENGTH" \
        --model-size "$MODEL_SIZE" \
        --buffer-size "$BUFFER_SIZE" \
        --logdir "${RUNS_ROOT}/${label}/logs/tb" \
        --exec-mode 1 \
        --load-checkpoint "${RUNS_ROOT}/20260504_dreamerv3_level9/checkpoints/level_9_final.pt" \
        --save-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_10_final.pt"
}

stage_level_11() {
    local label=20260504_dreamerv3_level11
    _skip_if_done "$label" level_11_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 10 \
        --diamond-max-episode-length "$EPISODE_LIMIT" \
        --save-every-steps "$SAVE_EVERY_STEPS" \
        --num_envs "$NUM_ENVS" \
        --max-env-steps "$TUNED_STEPS" \
        --train-ratio "$TRAIN_RATIO" \
        --batch-size "$BATCH_SIZE" \
        --batch-length "$BATCH_LENGTH" \
        --model-size "$MODEL_SIZE" \
        --buffer-size "$BUFFER_SIZE" \
        --logdir "${RUNS_ROOT}/${label}/logs/tb" \
        --exec-mode 1 \
        --load-checkpoint "${RUNS_ROOT}/20260504_dreamerv3_level10/checkpoints/level_10_final.pt" \
        --save-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_11_final.pt"
}

stage_level_12() {
    local label=20260504_dreamerv3_level12
    _skip_if_done "$label" level_12_final.pt && return 0
    _launch_train "$label" \
        diamond \
        --diamond-world-seed "$WORLD_SEED" \
        --diamond-target-milestone 11 \
        --diamond-max-episode-length "$EPISODE_LIMIT" \
        --save-every-steps "$SAVE_EVERY_STEPS" \
        --num_envs "$NUM_ENVS" \
        --max-env-steps "$TUNED_STEPS" \
        --train-ratio "$TRAIN_RATIO" \
        --batch-size "$BATCH_SIZE" \
        --batch-length "$BATCH_LENGTH" \
        --model-size "$MODEL_SIZE" \
        --buffer-size "$BUFFER_SIZE" \
        --logdir "${RUNS_ROOT}/${label}/logs/tb" \
        --exec-mode 1 \
        --load-checkpoint "${RUNS_ROOT}/20260504_dreamerv3_level11/checkpoints/level_11_final.pt" \
        --save-checkpoint "${RUNS_ROOT}/${label}/checkpoints/level_12_final.pt"
}


# --- driver ------------------------------------------------------------------

STAGES="${STAGES:-level_1 level_2 level_3 level_4 level_5 level_6 level_7 level_8 level_9 level_10 level_11 level_12}"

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
