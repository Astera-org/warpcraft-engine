from __future__ import annotations

# CleanRL-style single-file JAX PPO adapted to the shared WarpCraft env wrapper.
#
#     shared FPV env wrapper
#         -> flax CNN actor/critic
#         -> optax PPO update
#         -> metrics dict / CLI entry point
import argparse
from dataclasses import asdict

import numpy as np

from .configs import (
    LOG_STD_MAX,
    LOG_STD_MIN,
    PPOTrainConfig,
    make_escape_room_env,
    make_legacy_escape_room_env,
    make_many_rooms_env,
    make_memory_maze_env,
    make_new_memory_maze_env,
)


def _clip_env_action_jax(action):
    import jax.numpy as jnp

    return jnp.clip(action, -1.0, 1.0)


def _safe_probability_ratio_jax(new_log_prob, old_log_prob):
    import jax.numpy as jnp

    return jnp.exp(jnp.clip(new_log_prob - old_log_prob, min=-20.0, max=20.0))


def train_jax_ppo(
    *,
    env_name: str,
    config: PPOTrainConfig,
    exec_mode: int = 1,
    spawn_noise: float = 1.0,
    random_yaw: bool = True,
    bank_path: str | None = None,
) -> dict[str, float]:
    # Keep JAX imports local so the rest of the repo remains usable before JAX
    # is installed.
    try:
        import jax
        import jax.numpy as jnp
        import flax.linen as nn
        import optax
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"JAX PPO needs the `jax` extra ({exc.name} is not installed): pip install 'warpcraft[jax]'",
            name=exc.name,
        ) from exc

    class ActorCritic(nn.Module):
        @nn.compact
        def __call__(self, image, state):
            x = jnp.transpose(image, (0, 2, 3, 1))
            x = nn.elu(nn.Conv(16, kernel_size=(3, 3), strides=(2, 2), padding="SAME")(x))
            x = nn.elu(nn.Conv(32, kernel_size=(3, 3), strides=(2, 2), padding="SAME")(x))
            x = nn.elu(nn.Conv(32, kernel_size=(3, 3), strides=(2, 2), padding="SAME")(x))
            x = x.reshape((x.shape[0], -1))
            fused = jnp.concatenate([x, state], axis=-1)

            actor = nn.elu(nn.Dense(256)(fused))
            actor = nn.elu(nn.Dense(128)(actor))
            mean = nn.Dense(config.action_dim)(actor)
            log_std = self.param("log_std", lambda *_: jnp.full((config.action_dim,), np.log(config.init_noise_std)))
            # Bounded as in torch_ppo.gaussian_policy_std: an unbounded log
            # std drifts until the Gaussian's std is 0 or inf. train_step
            # projects the parameter back into range after each update, as
            # torch_ppo does, since past a bound the clip passes no gradient.
            log_std = jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)

            critic = nn.elu(nn.Dense(256)(fused))
            critic = nn.elu(nn.Dense(128)(critic))
            value = nn.Dense(1)(critic).squeeze(-1)
            return mean, log_std, value

    def gaussian_log_prob(mean, log_std, action):
        var = jnp.exp(2.0 * log_std)
        return -0.5 * jnp.sum(((action - mean) ** 2) / var + 2.0 * log_std + np.log(2.0 * np.pi), axis=-1)

    def gaussian_entropy(log_std):
        return jnp.sum(log_std + 0.5 * (1.0 + np.log(2.0 * np.pi)), axis=-1)

    @jax.jit
    def apply_model(params, image, state):
        return model.apply(params, image, state)

    @jax.jit
    def train_step(params, opt_state, batch):
        def loss_fn(p):
            mean, log_std, value = model.apply(p, batch["image"], batch["state"])
            new_log_prob = gaussian_log_prob(mean, log_std, batch["action"])
            ratio = _safe_probability_ratio_jax(new_log_prob, batch["log_prob"])
            unclipped = ratio * batch["advantage"]
            clipped = jnp.clip(ratio, 1.0 - config.clip_param, 1.0 + config.clip_param) * batch["advantage"]
            policy_loss = -jnp.mean(jnp.minimum(unclipped, clipped))
            value_loss = 0.5 * jnp.mean((value - batch["return"]) ** 2)
            entropy = jnp.mean(gaussian_entropy(log_std))
            return policy_loss + config.value_loss_coef * value_loss - config.entropy_coef * entropy

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        # Mapped by path, so the params keep their container type (a
        # FrozenDict on older flax) and the optimizer state still matches.
        params = jax.tree_util.tree_map_with_path(
            lambda path, leaf: jnp.clip(leaf, LOG_STD_MIN, LOG_STD_MAX)
            if getattr(path[-1], "key", None) == "log_std" else leaf, params)
        return params, opt_state, loss

    if env_name == "legacy_escape_room":
        env = make_legacy_escape_room_env(
            num_envs=config.num_envs,
            exec_mode=exec_mode,
            spawn_noise=spawn_noise,
            random_yaw=random_yaw,
        )
    elif env_name == "many_rooms":
        env = make_many_rooms_env(
            num_envs=config.num_envs,
            exec_mode=exec_mode,
        )
    elif env_name == "escape_room":
        env = make_escape_room_env(
            num_envs=config.num_envs,
            exec_mode=exec_mode,
        )
    elif env_name == "memory_maze":
        env = make_memory_maze_env(
            num_envs=config.num_envs,
            exec_mode=exec_mode,
        )
    elif env_name == "new_memory_maze":
        if bank_path is None:
            raise ValueError("bank_path is required for env_name='new_memory_maze'")
        env = make_new_memory_maze_env(
            num_envs=config.num_envs,
            exec_mode=exec_mode,
            bank_path=bank_path,
        )
    else:
        raise ValueError(
            f"unsupported env_name={env_name!r}; expected one of "
            "'legacy_escape_room', 'many_rooms', 'escape_room', 'memory_maze', 'new_memory_maze'"
        )
    obs = env.reset_jax()
    rng = jax.random.PRNGKey(config.seed)
    model = ActorCritic()
    params = model.init(
        rng,
        obs["image"],
        obs["state"],
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adam(config.learning_rate),
    )
    opt_state = optimizer.init(params)
    minibatch_rng = np.random.default_rng(config.seed)

    total_env_steps = 0
    last_loss = 0.0

    for _ in range(config.max_iterations):
        rollout, obs, rng = _collect_rollout_jax(env, params, apply_model, rng, obs, config, gaussian_log_prob)
        total_env_steps += config.num_envs * config.num_steps_per_env
        advantages, returns = _compute_gae_jax(rollout, config)
        batch = {
            "image": rollout["image"].reshape((-1, *rollout["image"].shape[2:])),
            "state": rollout["state"].reshape((-1, rollout["state"].shape[-1])),
            "action": rollout["action"].reshape((-1, rollout["action"].shape[-1])),
            "log_prob": rollout["log_prob"].reshape((-1,)),
            "advantage": advantages.reshape((-1,)),
            "return": returns.reshape((-1,)),
        }
        batch_size = batch["action"].shape[0]
        minibatch_size = batch_size // config.num_mini_batches
        for _ in range(config.num_learning_epochs):
            perm = minibatch_rng.permutation(batch_size)
            for start in range(0, batch_size, minibatch_size):
                idx = perm[start : start + minibatch_size]
                mini = {k: jnp.asarray(v[idx]) for k, v in batch.items()}
                params, opt_state, loss = train_step(params, opt_state, mini)
                last_loss = float(loss)

    env.close()
    return {
        "iterations_completed": float(config.max_iterations),
        "total_env_steps": float(total_env_steps),
        "last_loss": float(last_loss),
    }


def _collect_rollout_jax(env, params, apply_model, rng, obs, config, gaussian_log_prob):
    # Collect one rollout with JAX policy evaluation and the shared env's
    # Warp-backed JAX transport.
    import jax
    import jax.numpy as jnp

    images = []
    states = []
    actions = []
    log_probs = []
    values = []
    rewards = []
    dones = []
    timeouts = []
    timeout_bootstrap_values = []

    current_obs = obs
    for _ in range(config.num_steps_per_env):
        image_jax = current_obs["image"]
        state_jax = current_obs["state"]
        mean, log_std, value = apply_model(params, image_jax, state_jax)
        rng, sample_key = jax.random.split(rng)
        sampled = mean + jnp.exp(log_std) * jax.random.normal(sample_key, shape=mean.shape)
        env_action = _clip_env_action_jax(sampled)
        log_prob = gaussian_log_prob(mean, log_std, sampled)

        next_obs, reward, done, extras = env.step_jax(env_action)
        timeout_mask = jnp.asarray(extras["time_outs"], dtype=jnp.float32)
        timeout_bootstrap_value = jnp.zeros_like(value)
        timeout_bootstrap_obs = extras.get("timeout_bootstrap_obs")
        if timeout_bootstrap_obs is not None and bool(jax.device_get(jnp.any(timeout_mask != 0.0))):
            _, _, bootstrap_value = apply_model(
                params,
                timeout_bootstrap_obs["image"],
                timeout_bootstrap_obs["state"],
            )
            timeout_bootstrap_value = jnp.where(timeout_mask != 0.0, bootstrap_value, timeout_bootstrap_value)
        images.append(image_jax)
        states.append(state_jax)
        actions.append(sampled)
        log_probs.append(log_prob)
        values.append(value)
        rewards.append(jnp.asarray(reward))
        dones.append(jnp.asarray(done))
        timeouts.append(timeout_mask)
        timeout_bootstrap_values.append(timeout_bootstrap_value)
        current_obs = next_obs

    _, _, next_value = apply_model(params, current_obs["image"], current_obs["state"])

    rollout = {
        "image": jnp.stack(images),
        "state": jnp.stack(states),
        "action": jnp.stack(actions),
        "log_prob": jnp.stack(log_probs),
        "value": jnp.stack(values),
        "reward": jnp.stack(rewards),
        "done": jnp.stack(dones),
        "time_out": jnp.stack(timeouts),
        "timeout_bootstrap_value": jnp.stack(timeout_bootstrap_values),
        "next_value": jnp.asarray(next_value),
    }
    return rollout, current_obs, rng


def _compute_gae_jax(rollout, config: PPOTrainConfig):
    # Keep the final-state timeout bootstrap while cutting the GAE trace at
    # every boundary. All recursion remains on JAX arrays.
    import jax.numpy as jnp

    rewards = jnp.asarray(rollout["reward"])
    dones = jnp.asarray(rollout["done"])
    time_outs = jnp.asarray(rollout["time_out"])
    values = jnp.asarray(rollout["value"])
    timeout_bootstrap_values = jnp.asarray(rollout["timeout_bootstrap_value"])
    next_value = jnp.asarray(rollout["next_value"])

    stacked_advantages = []
    last_advantage = jnp.zeros_like(next_value)
    for step in reversed(range(config.num_steps_per_env)):
        if step == config.num_steps_per_env - 1:
            next_values = next_value
            next_nonterminal = 1.0 - dones[step] + time_outs[step]
        else:
            next_values = values[step + 1]
            next_nonterminal = 1.0 - dones[step] + time_outs[step]
        next_values = jnp.where(time_outs[step] != 0.0, timeout_bootstrap_values[step], next_values)
        delta = rewards[step] + config.gamma * next_values * next_nonterminal - values[step]
        trace_continues = 1.0 - jnp.maximum(dones[step], time_outs[step])
        last_advantage = delta + config.gamma * config.lam * trace_continues * last_advantage
        stacked_advantages.append(last_advantage)
    advantages = jnp.stack(list(reversed(stacked_advantages)))
    returns = advantages + values
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)
    return advantages, returns


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train JAX PPO on WarpCraft environments")
    # The JAX trainer samples continuous Gaussian actions; diamond takes one
    # discrete action index per step, so train it with torch_ppo or ppo.
    parser.add_argument("env_name", choices=["legacy_escape_room", "many_rooms", "escape_room", "memory_maze", "new_memory_maze"])
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--max_iterations", type=int, default=10)
    parser.add_argument("--num_steps_per_env", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--exec-mode", type=int, default=1)
    parser.add_argument("--bank_path", type=str, default=None,
                        help="Path to a single-variant maze bank .npz. Required for new_memory_maze.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    common = dict(
        num_envs=args.num_envs,
        max_iterations=args.max_iterations,
        num_steps_per_env=args.num_steps_per_env,
        seed=args.seed,
    )
    config = PPOTrainConfig(**common)
    metrics = train_jax_ppo(env_name=args.env_name, config=config, exec_mode=args.exec_mode, bank_path=args.bank_path)
    print(asdict(config))
    print(metrics)


if __name__ == "__main__":
    main()
