#!/usr/bin/env python3
from __future__ import annotations

# Run this with the installed wheel's interpreter from outside the checkout.
# It deliberately imports no test/benchmark modules or neighboring projects.
#
# --runtime-only checks a base install (no extras): every environment and the
# Gymnasium wrappers. Without it the script also runs one iteration of each
# trainer, which needs the train and jax extras.
import argparse
from importlib import metadata
from pathlib import Path
import subprocess
import sys
import tempfile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-only", action="store_true",
                        help="check a base install: environments and Gymnasium wrappers, no trainers")
    runtime_only = parser.parse_args().runtime_only
    checkout = Path(__file__).resolve().parents[1]
    sys.path[:] = [entry for entry in sys.path
                   if not Path(entry or Path.cwd()).resolve().is_relative_to(checkout)]
    import numpy as np
    import torch
    import warpcraft
    from warpcraft.engine.constants import BLOCK_STONE
    from warpcraft.engine.runtime_api import create_world
    from warpcraft.engine.source_world import SourceWorld, SpawnPose
    from warpcraft.env.escape_room import create_escape_room
    from warpcraft.env.legacy_escape_room import create_legacy_escape_room
    from warpcraft.env.many_rooms import create_many_rooms
    from warpcraft.env.memory_maze import create_memory_maze
    from warpcraft.env.new_memory_maze import create_new_memory_maze
    from warpcraft.env.boad import create_boad
    from warpcraft.engine.worldgen_noise import WorldGenMode
    from warpcraft.env.diamond import create_diamond_env
    from warpcraft.env.globo import GloboConfig, create_globo
    from warpcraft.resources import ResourceId
    from warpcraft.train.gymnasium_wrapper import WarpCraftGymnasiumEnv, WarpCraftVectorEnv

    if Path(warpcraft.__file__).resolve().is_relative_to(checkout):
        raise RuntimeError("smoke test imported the checkout instead of an installed wheel")
    if not Path(warpcraft.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("smoke test imported warpcraft outside the selected wheel environment")
    print(f"Installed warpcraft {metadata.version('warpcraft')} at {warpcraft.__file__}")
    voxels = np.zeros((16, 16, 16), dtype=np.uint8)
    voxels[:, :, :2] = BLOCK_STONE
    source = SourceWorld(voxels, spawn=SpawnPose(8.5, 8.5, 2.0))
    common = dict(num_worlds=2, exec_mode=0, auto_reset=False, render_width=8, render_height=8)
    factories = [
        ("plain", lambda: create_world(source_world=source, world_shape=source.shape, **common)),
        ("escape_room", lambda: create_escape_room(**common)),
        ("legacy_escape_room", lambda: create_legacy_escape_room(**common)),
        ("many_rooms", lambda: create_many_rooms(**common)),
        ("memory_maze", lambda: create_memory_maze(**common)),
        ("boad", lambda: create_boad(**common)),
        ("diamond", lambda: create_diamond_env(world_seed=7, world_size=(64, 64, 64),
                                                world_shape=(32, 32, 64), **common)),
        ("diamond pregenerated", lambda: create_diamond_env(world_seed=7, world_gen_mode=WorldGenMode.PREGEN_CPU,
                                                            world_size=(64, 64, 64), world_shape=(32, 32, 64),
                                                            **common)),
        ("globo", lambda: create_globo(GloboConfig(world_seed=0, world_size=(64, 64, 64),
                                                    world_shape=(32, 32, 64), weather_dynamic=False), **common)),
    ]
    with ResourceId("warpcraft.env.new_memory_maze", "bank.npz").path() as bank:
        factories.append(("new_memory_maze", lambda: create_new_memory_maze(bank_path=bank, **common)))
        for name, factory in factories:
            env = factory()
            try:
                for _ in range(10):
                    env.episode.action.zero_()
                    env.step()
                    env.render(force=True)
                    assert env.frame.rgba.shape == (2, 8, 8, 4)
                    assert torch.isfinite(env.player.pos).all()
                    assert not torch.isnan(env.frame.depth).any()
                sibling = env.player.pos[1].clone()
                env.reset([0])
                assert torch.equal(env.player.pos[1], sibling)
                env.step()
                env.render(force=True)
            finally:
                env.close()
            print(f"{name}: step/render/partial reset passed")
    single = WarpCraftGymnasiumEnv(exec_mode=0, render_width=8, render_height=8, max_episode_steps=1)
    vector = WarpCraftVectorEnv(num_envs=2, exec_mode=0, render_width=8, render_height=8, max_episode_steps=1)
    try:
        for _ in range(10):
            single.reset()
            obs, _, terminated, truncated, _ = single.step(single.action_space.sample())
            assert terminated or truncated
            assert single.observation_space.contains(obs)
            vector.reset()
            obs, _, terminated, truncated, infos = vector.step(vector.action_space.sample())
            assert vector.observation_space.contains(obs)
            assert np.array_equal(infos["_final_obs"], terminated | truncated)
        print("Installed Gymnasium single/vector terminal contracts passed")
    finally:
        single.close()
        vector.close()
    if runtime_only:
        return
    for module in ("warpcraft.train.ppo", "warpcraft.train.torch_ppo",
                   "warpcraft.train.sac", "warpcraft.train.dreamerv3"):
        subprocess.run([sys.executable, "-m", module, "--help"], check=True, stdout=subprocess.DEVNULL)
    for trainer in ("torch_ppo", "jax_ppo"):
        subprocess.run([sys.executable, "-m", f"warpcraft.train.{trainer}", "escape_room",
                        "--num_envs", "2", "--num_steps_per_env", "8", "--max_iterations", "1",
                        "--exec-mode", "0"], check=True)
        print(f"Installed {trainer} training iteration passed")
    with tempfile.TemporaryDirectory(prefix='warpcraft-installed-dreamer-') as directory:
        checkpoint = Path(directory)/'checkpoint.pt'
        subprocess.run([sys.executable,'-m','warpcraft.train.dreamerv3','diamond',
            '--num_envs','2','--exec-mode','0','--device','cpu','--no-compile',
            '--model-size','size3M','--max-env-steps','16','--batch-size','2',
            '--batch-length','2','--buffer-size','64','--train-ratio','1',
            '--logdir',directory,'--save-checkpoint',str(checkpoint)],check=True)
        saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert saved['model_kind'] == 'dreamerv3'
        assert all(torch.isfinite(value).all() for value in saved['agent_state_dict'].values())
        assert any(state['state'] for state in saved['optims_state_dict'].values())
        print('Installed Dreamer world-model update and checkpoint passed')


if __name__ == "__main__":
    main()
