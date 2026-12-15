from __future__ import annotations

# Import/load/stamp/step/render covers the NumPy compatibility boundary in a
# clean interpreter. Independent Globo worlds then exercise live mutable
# material ownership, reset persistence, and atomic validation of rule updates.
import struct
import subprocess
import sys
import textwrap
import zlib

import numpy as np
import pytest
import torch

from warpcraft.engine.constants import BLOCK_STONE
from warpcraft.engine.contracts import ActionStep, LocomotionAction
from warpcraft.env.globo import GloboConfig, create_globo
from warpcraft.env.globo.blocks import BLOCK_LIMESTONE


def test_schematic_import_stamp_and_simulation_preserve_numpy(tmp_path):
    source = tmp_path/"asymmetric.mts"
    names = [b"air",b"test:wood",b"test:leaves",b"test:unknown"]
    ids = np.zeros((4,3,2),dtype=">u2")  # Z, Y(vertical), X
    ids[2,1,1] = 1
    ids[3,2,0] = 2
    ids[1,1,1] = 3
    payload = ids.tobytes()+bytes([127])*ids.size+bytes(ids.size)
    source.write_bytes(struct.pack(">4s4H",b"MTSM",4,2,3,4)+bytes([127,64,127])
        +struct.pack(">H",len(names))+b"".join(struct.pack(">H",len(n))+n for n in names)
        +zlib.compress(payload))
    script = textwrap.dedent('''
        import sys
        import numpy as np
        original = np.fromstring
        from warpcraft.engine.mts_schematic import load_mts, stamp_schematic
        from warpcraft.engine.runtime_api import create_world
        from warpcraft.engine.source_world import SourceWorld, SpawnPose
        from warpcraft.engine.constants import BLOCK_STONE, BLOCK_WOOD, BLOCK_LEAVES
        from warpcraft.engine.contracts import ActionStep, LocomotionAction
        assert np.fromstring is original
        for _ in range(10):
            schematic = load_mts(sys.argv[1], name_to_block={"test:wood":BLOCK_WOOD,"test:leaves":BLOCK_LEAVES})
            assert schematic.blocks.shape == (2,4,3)
            assert schematic.y_slice_prob.tolist() == [127,64,127]
            voxels = np.zeros((16,16,16),dtype=np.uint8)
            voxels[:,:,:2] = BLOCK_STONE
            voxels[9,9,3] = BLOCK_STONE
            stamp_schematic(voxels,schematic.blocks,anchor_x=8,anchor_y=8,anchor_z=2,place_center_xy=False)
            assert voxels[9,10,3] == BLOCK_WOOD
            assert voxels[8,11,4] == BLOCK_LEAVES
            assert voxels[9,9,3] == BLOCK_STONE
            env = create_world(source_world=SourceWorld(voxels,spawn=SpawnPose(9.5,12.5,2.0,yaw=np.pi)),
                world_shape=(16,16,16),num_worlds=1,exec_mode=0,auto_reset=False,render_width=32,render_height=32)
            try:
                env.step(ActionStep(locomotion=LocomotionAction.FORWARD))
                env.render(force=True)
                assert (env.frame.hit_block[0,:,:,0] == BLOCK_WOOD).any()
            finally:
                env.close()
        assert np.fromstring is original
        np.testing.assert_array_equal(np.fromstring("1 2",sep=" "),[1,2])
        print("schematic simulation and NumPy isolation passed")
    ''')
    result = subprocess.run([sys.executable,"-c",script,str(source)],capture_output=True,text=True)
    assert result.returncode == 0,result.stdout+result.stderr


def test_globo_material_edits_are_isolated_persistent_and_validated_atomically():
    config = GloboConfig(world_seed=0,world_size=(64,64,64),world_shape=(64,64,64),
                         weather="clear",weather_dynamic=False)
    worlds = [create_globo(config,num_worlds=1,auto_reset=False,exec_mode=0,
                          render_width=16,render_height=16) for _ in range(2)]
    edited, original = worlds
    try:
        edited.update_materials([BLOCK_LIMESTONE],collision_solid=0)
        for _ in range(10):
            for env in worlds:
                env.reset()
                env.world.voxels.zero_()
                env.world.voxels[0,:,:,:4] = BLOCK_STONE
                env.world.voxels[0,27:38,37,4:10] = BLOCK_LIMESTONE
                env.player.pos[0] = env.player.pos.new_tensor([32.5,36.65,4.0])
                env.player.vel.zero_()
                env.player.yaw.zero_()
                env.player.pitch.zero_()
                for _ in range(12):
                    env.episode.action.zero_()
                    env.step(ActionStep(locomotion=LocomotionAction.FORWARD))
                env.render(force=True)
            assert float(edited.player.pos[0,1]) > float(original.player.pos[0,1])+0.2
            assert int(edited.materials.collision_solid[BLOCK_LIMESTONE]) == 0
            assert int(original.materials.collision_solid[BLOCK_LIMESTONE]) == 1
            before_cpu = edited.material_tables.collision_solid.copy()
            before_device = edited.materials.collision_solid.clone()
            with pytest.raises(ValueError):
                edited.update_materials([BLOCK_LIMESTONE],collision_solid=1,light_emission=[1,2])
            np.testing.assert_array_equal(edited.material_tables.collision_solid,before_cpu)
            assert torch.equal(edited.materials.collision_solid,before_device)
    finally:
        for env in worlds:
            env.close()
