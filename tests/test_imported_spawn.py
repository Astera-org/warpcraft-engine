from __future__ import annotations

# Export/load/crop/create/reset is one contract: an in-crop global spawn must
# survive coordinate conversion and become the actual simulation feet pose.
import json

import numpy as np
import pytest
import torch

from warpcraft.engine.constants import BLOCK_STONE
from warpcraft.engine.contracts import ActionStep, LocomotionAction
from warpcraft.engine.player_position import read_player_pose
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.source_world import fit_source_world_to_runtime_window
from warpcraft.engine.world_converters import load_warpcraft_source_world


@pytest.mark.parametrize("coordinate_system", ["z_up", "y_up"])
def test_imported_spawn_survives_axis_conversion_crop_and_episode_reset(tmp_path, coordinate_system):
    voxels = np.zeros((64, 64, 32), dtype=np.uint8)
    voxels[:, :, :4] = BLOCK_STONE
    origin = (100, -200, 40)
    spawn = (150.5, -149.5, 44.0)
    if coordinate_system == "y_up":
        voxels = voxels.transpose(0, 2, 1)
        serialized_origin = (origin[0], origin[2], origin[1])
        serialized_spawn = (spawn[0], spawn[2], spawn[1])
    else:
        serialized_origin, serialized_spawn = origin, spawn
    prefix = tmp_path / "export"
    np.savez_compressed(prefix.with_suffix(".npz"), voxels=voxels)
    prefix.with_suffix(".json").write_text(json.dumps({"coordinate_system": coordinate_system,
        "origin_block_coords": serialized_origin, "spawn_block_coords": serialized_spawn}))
    source = load_warpcraft_source_world(prefix, fit_runtime_window=False)
    fitted = fit_source_world_to_runtime_window(source, target_shape=(16, 16, 16))
    assert fitted.spawn == source.spawn
    env = create_world(source_world=fitted, world_shape=fitted.shape, num_worlds=2,
                       auto_reset=False, exec_mode=0, render_width=8, render_height=8)
    try:
        for _ in range(10):
            env.reset()
            torch.testing.assert_close(read_player_pose(env).pos, torch.tensor([spawn, spawn]))
            env.step(ActionStep(locomotion=LocomotionAction.FORWARD))
            env.render(force=True)
            assert float(read_player_pose(env).pos[0, 1]) > spawn[1]
            assert float(read_player_pose(env).pos[1, 1]) == spawn[1]
    finally:
        env.close()
