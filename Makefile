HTTP_PORT ?= 8084
WS_PORT ?= 8085
env ?= many_rooms
# Target host for `run` / `benchmark` / `train` / `stop`. Must be passed explicitly
# as `host=user@ip`. No default — every target fails fast if host is missing.
host ?=
# Host and physical GPU are explicit; no personal name-to-GPU mappings.
folder ?= warpcraft
gpu ?=
# Quote every structured CLI argument before it crosses the local shell.
quote = '$(subst ','"'"',$(1))'

# PPO hyperparameters for `make train` (pilot defaults for real training runs).
# Each is overridable on the command line: `make train num_envs=64 max_iterations=10 ...`.
num_envs          ?= 128
num_steps_per_env ?= 512
max_iterations    ?= 200
seed              ?= 1
log_every         ?= 10
exec_mode         ?= 1
# gamma overrides the PPO discount factor. Empty = use PPOTrainConfig default
# (0.99, short-horizon). Long-horizon envs like globo need 0.999.
gamma              ?=

# --- Modern diamond research lane (train.ppo / train.dreamerv3) -------------
# `train` above runs the legacy CNN PPO (train.torch_ppo). The two targets
# below run the current diamond agents: `train-ppo` (IMPALA actor-critic with
# pure-reward Go-Explore state-restart + Self-Imitation Learning) and
# `train-dreamer` (the DreamerV3 world-model agent). Diamond-oriented defaults;
# override any on the command line. Pass extra raw flags via ppo_extra= /
# dreamer_extra= (e.g. ppo_extra="--go-explore-pristine-restore --rnd").
ppo_envs        ?= 4096
dreamer_envs    ?= 4
image_size      ?= 32
restore_frac    ?= 0.4
sil_coef        ?= 0.3
ent_coef        ?= 0.01
model_size      ?= size12M
batch_size      ?= 16
max_env_steps   ?= 1e9
episode_length  ?=
ppo_extra       ?=
dreamer_extra   ?=
# Optional bank .npz path for new_memory_maze; defaults to the built-in bank when omitted.
new_memory_maze_bank ?=
# Optional path to a trained PPO checkpoint for policy-driven viewer mode.
policy_checkpoint ?=
# Optional target FPS for the viewer (default: 128). Lower values slow down policy playback.
target_fps ?=
# Optional render resolution override (default: 512x512). Set to 32 when loading a policy
# checkpoint so the viewer renders at training resolution and no downsampling is needed.
render_width ?=
render_height ?=
# Optional world seed for the viewer.
world_seed ?=

.PHONY: run stop benchmark train train-ppo train-dreamer

run:
	@test -n $(call quote,$(host)) -a -n $(call quote,$(gpu)) || { echo "host and gpu are required" >&2; exit 2; }
	@uv run python scripts/run_web_viewer_server_on_h100.py \
		--remote-host $(call quote,$(host)) --remote-run-dir $(call quote,$(folder)) \
		--viewer-gpu $(call quote,$(gpu)) --env $(call quote,$(env)) \
		--http-port $(call quote,$(HTTP_PORT)) --ws-port $(call quote,$(WS_PORT)) \
		$(if $(new_memory_maze_bank),--new-memory-maze-bank $(call quote,$(new_memory_maze_bank)),) \
		$(if $(policy_checkpoint),--policy-checkpoint $(call quote,$(policy_checkpoint)),) \
		$(if $(target_fps),--target-fps $(call quote,$(target_fps)),) \
		$(if $(render_width),--render-width $(call quote,$(render_width)),) \
		$(if $(render_height),--render-height $(call quote,$(render_height)),) \
		$(if $(world_seed),--world-seed $(call quote,$(world_seed)),)

benchmark:
	@test -n $(call quote,$(host)) -a -n $(call quote,$(gpu)) || { echo "host and gpu are required" >&2; exit 2; }
	@ssh -- $(call quote,$(host)) $(call quote,cd $(call quote,$(folder)) && uv run --frozen python benchmarks/profile_many_rooms_hotpath.py --gpu-id $(call quote,$(gpu)))

train:
	@test -n $(call quote,$(host)) -a -n $(call quote,$(gpu)) || { echo "host and gpu are required" >&2; exit 2; }
	@uv run python scripts/run_remote_training.py --host $(call quote,$(host)) \
		--directory $(call quote,$(folder)) --gpu $(call quote,$(gpu)) --trainer torch_ppo -- \
		$(call quote,$(env)) --num_envs $(call quote,$(num_envs)) \
		--num_steps_per_env $(call quote,$(num_steps_per_env)) --max_iterations $(call quote,$(max_iterations)) \
		--seed $(call quote,$(seed)) --exec-mode $(call quote,$(exec_mode)) --log-every $(call quote,$(log_every)) \
		$(if $(strip $(gamma)),--gamma $(call quote,$(gamma)),)

train-ppo train-dreamer: env = diamond

train-ppo:
	@test -n $(call quote,$(host)) -a -n $(call quote,$(gpu)) || { echo "host and gpu are required" >&2; exit 2; }
	@uv run python scripts/run_remote_training.py --host $(call quote,$(host)) \
		--directory $(call quote,$(folder)) --gpu $(call quote,$(gpu)) --trainer ppo --extra-args=$(call quote,$(ppo_extra)) -- \
		$(call quote,$(env)) --num_envs $(call quote,$(ppo_envs)) --image-size $(call quote,$(image_size)) \
		--compile-mode default --go-explore --go-explore-restore-frac $(call quote,$(restore_frac)) \
		--sil --sil-coef $(call quote,$(sil_coef)) --ent-coef $(call quote,$(ent_coef)) \
		--seed $(call quote,$(seed)) --max-env-steps $(call quote,$(max_env_steps)) \
		$(if $(strip $(episode_length)),--diamond-max-episode-length $(call quote,$(episode_length)),) \
		--logdir $(call quote,./logdir/ppo_$(env)) --save-checkpoint $(call quote,./logdir/ppo_$(env)/ckpt.pt)

train-dreamer:
	@test -n $(call quote,$(host)) -a -n $(call quote,$(gpu)) || { echo "host and gpu are required" >&2; exit 2; }
	@uv run python scripts/run_remote_training.py --host $(call quote,$(host)) \
		--directory $(call quote,$(folder)) --gpu $(call quote,$(gpu)) --trainer dreamerv3 --extra-args=$(call quote,$(dreamer_extra)) -- \
		$(call quote,$(env)) --num_envs $(call quote,$(dreamer_envs)) --model-size $(call quote,$(model_size)) \
		--batch-size $(call quote,$(batch_size)) --exec-mode $(call quote,$(exec_mode)) \
		--seed $(call quote,$(seed)) --max-env-steps $(call quote,$(max_env_steps)) \
		$(if $(strip $(episode_length)),--diamond-max-episode-length $(call quote,$(episode_length)),) \
		--logdir $(call quote,./logdir/dreamer_$(env)) --save-checkpoint $(call quote,./logdir/dreamer_$(env)/ckpt.pt)

stop:
	@test -n $(call quote,$(host)) || { echo "host is required" >&2; exit 2; }
	@uv run python scripts/run_web_viewer_server_on_h100.py --stop \
		--remote-host $(call quote,$(host)) --remote-run-dir $(call quote,$(folder)) \
		--http-port $(call quote,$(HTTP_PORT)) --ws-port $(call quote,$(WS_PORT))
