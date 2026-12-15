from __future__ import annotations

# A live WAL-backed world must import without touching its database, then step
# and render with the expected collision geometry. The same import boundary
# rejects executable view/virtual-table schemas and missing input files.
import hashlib
import sqlite3

import pytest
import torch

from tests.test_luanti_import import ilu as importer, write_block
from warpcraft.engine.contracts import ActionStep, LocomotionAction
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.runtime_policy import LightingMode
from warpcraft.engine.source_world import SourceWorld, SpawnPose
from warpcraft.engine.world_converters import load_warpcraft_source_world


@pytest.mark.parametrize("invalid_schema", ["view", "virtual"])
def test_read_only_wal_import_steps_renders_and_rejects_executable_schema(execution_mode, invalid_schema, tmp_path):
    database = tmp_path / "world ? # map.sqlite"
    writer = sqlite3.connect(database)
    environment = None
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE blocks (x INTEGER, y INTEGER, z INTEGER, data BLOB, PRIMARY KEY (x,y,z))")
        floor = [(x, 0, z, 1) for x in range(16) for z in range(16)]
        pillar = [(8, height, 12, 1) for height in range(1, 5)]
        write_block(writer, 0, 0, 0, {0: "air", 1: "main:stone"}, floor + pillar)
        writer.commit()
        assert database.with_name(database.name + "-wal").is_file()
        before = hashlib.sha256(database.read_bytes()).hexdigest()
        output = tmp_path / "imported"
        importer.export_world(database, output)
        prepared = load_warpcraft_source_world(output, fit_runtime_window=False)
        source = SourceWorld(prepared.voxels, spawn=SpawnPose(8.5, 8.5, 1.0))
        environment = create_world(
            name="luanti_import", source_world=source, world_shape=source.shape,
            num_worlds=1, exec_mode=execution_mode, auto_reset=False,
            render_width=24, render_height=24, lighting_mode=LightingMode.UNLIT,
        )
        first_pixels = first_position = None
        for _ in range(10):
            environment.reset()
            for _ in range(20):
                environment.step(ActionStep(locomotion=LocomotionAction.FORWARD))
            environment.render(force=True)
            assert 8.5 < float(environment.player.pos[0, 1]) < 12.0
            assert torch.equal(environment.world.voxels[0], torch.as_tensor(prepared.voxels, device=environment.torch_device))
            assert bool(torch.isfinite(environment.frame.depth).any())
            if first_pixels is None:
                first_pixels = environment.frame.rgba.clone()
                first_position = environment.player.pos.clone()
            else:
                assert torch.equal(environment.frame.rgba, first_pixels)
                assert torch.equal(environment.player.pos, first_position)
        assert hashlib.sha256(database.read_bytes()).hexdigest() == before
        writer.execute("ALTER TABLE blocks RENAME TO saved_blocks")
        if invalid_schema == "view":
            writer.execute("CREATE VIEW blocks AS SELECT * FROM saved_blocks")
        else:
            writer.execute("CREATE VIRTUAL TABLE blocks USING fts5(x,y,z,data)")
        writer.commit()
        with pytest.raises(ValueError, match="ordinary blocks table"):
            importer.load_world(database)
        missing = tmp_path / "missing.sqlite"
        with pytest.raises(sqlite3.OperationalError):
            importer.load_world(missing)
        assert not missing.exists()
    finally:
        if environment is not None:
            environment.close()
        writer.close()
