from __future__ import annotations

# The MineRL evaluation script, driven end to end with a stand-in MineRL
# environment and viewer (MineRL itself needs Java and is not a test
# dependency). Dig-down mode issues scripted actions, so no policy runs.
import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_minerl_diamond.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("eval_minerl_diamond", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _StandInMineRL:
    # Each world is a list of (inventory, done) results, one per step.
    def __init__(self, worlds, fail_at_step=None):
        self.worlds = list(worlds)
        self.fail_at_step = fail_at_step
        self.closed = 0
        self.world = None
        self.steps_in_world = 0
        self.action_space = types.SimpleNamespace(noop=dict)

    def _obs(self, inventory):
        return {"pov": np.zeros((64, 64, 3), dtype=np.uint8), "inventory": inventory,
                "equipped_items": {"mainhand": {"type": "air"}},
                "life_stats": {"life": 20.0, "food": 20.0, "air": 300.0}}

    def reset(self):
        self.world = self.worlds.pop(0)
        self.steps_in_world = 0
        return self._obs({})

    def step(self, action):
        self.steps_in_world += 1
        if self.fail_at_step == self.steps_in_world:
            raise RuntimeError("MineRL connection lost")
        inventory, done = self.world[min(self.steps_in_world, len(self.world)) - 1]
        return self._obs(inventory), 0.0, done, {}

    def close(self):
        self.closed += 1


def _run(monkeypatch, capsys, env, keys):
    script = _load_script()
    agent = types.SimpleNamespace(recurrent=False)
    monkeypatch.setattr(script, "load_policy", lambda path, device: (agent, types.SimpleNamespace(image_size=64)))
    monkeypatch.setattr(script, "make_diamond_env", lambda image_size, break_speed: env)
    pressed = iter(keys)
    monkeypatch.setattr(script, "_open_viewer", lambda args: lambda *frame: next(pressed, -1))
    monkeypatch.setattr(sys, "argv", ["eval", "--checkpoint", "unused.pt", "--episodes", "1", "--max-steps", "4",
                                      "--dig-down", "--show", "--device", "cpu"])
    result = script.main()
    return result, capsys.readouterr().out


def test_a_new_world_starts_its_episode_afresh(monkeypatch, capsys):
    # The n key reset the world but kept done and got_diamond: when it was
    # pressed on the step the old world ended, the new world never played,
    # and its summary reported the old world's diamond.
    old_world = [({"diamond": 1}, False), ({"diamond": 1}, True)]
    new_world = [({}, False)] * 4
    env = _StandInMineRL([old_world, new_world])
    result, out = _run(monkeypatch, capsys, env, keys=[-1, -1, ord("n")])
    assert result == 0
    assert "episode 0: steps=4" in out
    assert "diamond=no" in out
    assert "DONE: 0/1 episodes obtained a diamond" in out
    assert env.closed == 1


def test_an_evaluation_that_fails_still_closes_minerl(monkeypatch, capsys):
    # env.close() ran only on a clean finish or q, so any error left the
    # MineRL JVM running.
    env = _StandInMineRL([[({}, False)] * 4], fail_at_step=2)
    with pytest.raises(RuntimeError, match="connection lost"):
        _run(monkeypatch, capsys, env, keys=[])
    assert env.closed == 1


def test_a_checkpoint_with_a_removed_config_field_still_loads(tmp_path):
    # diamond_fill_band_ore left PPOConfig, but checkpoints written before
    # then still carry it; PPOConfig(**saved) refused every one of them.
    import dataclasses

    import torch

    from warpcraft.train.ppo.agent import PPOAgent
    from warpcraft.train.ppo.config import PPOConfig

    cfg = PPOConfig(num_envs=2, image_size=32, impala_channels=(4, 4, 4), impala_n_res_blocks=1, embed_dim=8,
                    hidden_dim=16, n_blocks=1, compile_mode="", use_amp=False, device="cpu", mlp_obs_dim=5)
    agent = PPOAgent(cfg)
    path = tmp_path / "older.pt"
    torch.save({"config": {**dataclasses.asdict(cfg), "diamond_fill_band_ore": 0}, "agent": agent.state_dict()}, path)
    loaded, loaded_cfg = _load_script().load_policy(str(path), "cpu")
    assert loaded_cfg.image_size == 32 and loaded_cfg.mlp_obs_dim == 5
    assert all(torch.equal(value, loaded.state_dict()[name]) for name, value in agent.state_dict().items())
