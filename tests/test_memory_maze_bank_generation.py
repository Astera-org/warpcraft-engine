from __future__ import annotations

# Run the real offline CLI in an isolated source tree, then let the normal
# resource resolver feed its default output to complete simulation episodes.
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.slow
def test_generator_default_output_is_the_runtime_bank(tmp_path):
    pytest.importorskip("labmaze")
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "warpcraft", tmp_path / "warpcraft",
                    ignore=shutil.ignore_patterns("__pycache__", "bank.npz"))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path), *sys.path]), CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable,"-m","warpcraft.utils.generate_memory_maze_bank",
                    "--layouts-per-size","2","--batch-size","4"],
                   cwd=tmp_path,env=env,check=True)
    bank = tmp_path / "warpcraft/env/memory_maze/bank.npz"
    assert bank.is_file()
    assert not (tmp_path / "warpcraft/env/memory_maze_bank.npz").exists()
    subprocess.run([sys.executable,"-c", """
import torch
from warpcraft.env.memory_maze import create_memory_maze
from warpcraft.env.memory_maze.bank import load_memory_maze_bank
variants = load_memory_maze_bank()
assert set(variants) == {9,11,13,15}
for size, variant in variants.items():
    assert variant.count == 2
    env = create_memory_maze(maze_size=size,num_worlds=2,exec_mode=0,
        auto_reset=True,render_width=16,render_height=16,max_episode_steps=3)
    try:
        initial_episode = env.env_state.episode_index.clone()
        for _ in range(4):
            env.episode.action.zero_()
            env.step()
            env.render(force=True)
        assert torch.isfinite(env.player.pos).all()
        assert torch.all(env.env_state.episode_index > initial_episode)
        assert env.frame.rgba.shape[1:3] == (16,16)
    finally:
        env.close()
"""],cwd=tmp_path,env=env,check=True)
