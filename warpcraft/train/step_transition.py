from __future__ import annotations

# Every RL adapter returns a completed transition before beginning the next
# episode. This packet and finalizer keep telemetry, terminal observations,
# episode accounting and reset ordering identical across action spaces.
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StepTransition:
    reward: torch.Tensor
    done: torch.Tensor
    time_outs: torch.Tensor
    extras: dict[str, object]


def finalize_step(wrapper, transition: StepTransition, reward_components, pre_step):
    for name, value in reward_components.items():
        wrapper.episode_sums[name] += value
    extras = transition.extras
    extras["time_outs"] = transition.time_outs
    # Callbacks inspect the completed simulation before any world is reset.
    extras.update(wrapper._build_step_telemetry(pre_step))
    done_idx = torch.nonzero(transition.done, as_tuple=False).flatten()
    if int(done_idx.numel()) > 0:
        wrapper.environment.render()
        final_obs = wrapper._clone_obs_packet(wrapper._build_obs())
        extras["pre_reset_obs"] = final_obs
        if bool((transition.time_outs[done_idx] != 0).any()):
            extras["timeout_bootstrap_obs"] = final_obs
        extras.update(wrapper._terminal_extras(done_idx))
        extras["episode"] = {
            f"rew_{name}": float(totals[done_idx].mean().item()) / float(wrapper.cfg.max_episode_length)
            for name, totals in wrapper.episode_sums.items()
        }
        for totals in wrapper.episode_sums.values():
            totals[done_idx] = 0.0
        wrapper._reset_worlds(done_idx)
        wrapper.actions[done_idx] = 0
        wrapper.last_actions[done_idx] = 0
        wrapper.action_history[done_idx] = 0.0
    wrapper.environment.render()
    obs = wrapper._build_obs()
    wrapper.last_actions.copy_(wrapper.actions)
    return obs, transition.reward, transition.done.to(torch.float32), extras
