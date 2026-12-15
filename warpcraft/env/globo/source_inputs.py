from __future__ import annotations

# Authored metadata is read once, before engine storage exists. Globo's
# terrain, submerged flora included, is generated; the source world only
# sizes the world and holds the empty terrain the constructor's warm-up runs
# on (see `after_window_refill` in terrain_runtime.py).
from warpcraft.engine.constants import MAX_MOBS


def prepare_source_inputs(self, source_world) -> None:
    self.spawn_z_offset = int(source_world.voxels.shape[2])
    # Top-down spawn search finds the terrain surface, avoiding caves and
    # tree canopies. Like spawn_z_offset it is read while the runtime is
    # allocated, so it is set before Environment.__init__.
    self.spawn_search_from_top = 1
    self._sea_level_z = int(
        source_world.metadata.get("water_level", source_world.voxels.shape[2] // 4)
    )
    mob_positions = source_world.metadata.get("mob_positions", [])
    self._mob_home_count = min(len(mob_positions), MAX_MOBS)

    # The per-species breakdown is logged by the device hatch in the
    # generator; here just record the pool size the runtime will seed.
    # (The old spawn-node registry + per-type spawn-center diagnostic
    # logging is gone with the CPU node placement — mobs are a flat pool.)
    print(f"[globo] mob pool: {len(mob_positions)} hatched "
          f"(seeding up to MAX_MOBS={MAX_MOBS})")

    # Build CPU arrays from metadata — these are the immutable spawn
    # positions that get copied into GPU tensors after super().__init__.
    self._mob_initial_sx_cpu = [m["sx"] for m in mob_positions[:MAX_MOBS]]
    self._mob_initial_sy_cpu = [m["sy"] for m in mob_positions[:MAX_MOBS]]
    self._mob_initial_sz_cpu = [m.get("sz", 30) for m in mob_positions[:MAX_MOBS]]
    self._mob_initial_species_cpu = [int(m["species_id"]) for m in mob_positions[:MAX_MOBS]]
