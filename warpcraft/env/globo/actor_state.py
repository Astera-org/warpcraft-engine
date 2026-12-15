from __future__ import annotations

# Globo actor allocation owns species, rendering indices and mutable source
# homes. Device maintenance and step kernels consume these stable addresses.
import torch
import warp as wp
from warpcraft.engine.constants import MAX_MOBS


def initialize_actor_state(self) -> None:
    # Allocate mob state.
    from warpcraft.engine.runtime_state import MobState

    self.mobs = MobState.allocate(
        num_worlds=self.num_worlds,
        max_mobs=MAX_MOBS,
        device=self.torch_device,
    )
    self._mob_warp_views = self.mobs.to_warp()

    # Device maintenance updates activity from source-space homes, then
    # compacts active slot IDs in stable order for AI and neighbor scans.
    # Storage has MAX_MOBS capacity; population and active counts remain
    # on device as births append slots during an episode.
    self._mob_in_window_indices = torch.zeros(
        (self.num_worlds, MAX_MOBS),
        dtype=torch.int32, device=self.torch_device,
    )
    self._mob_in_window_count = torch.zeros(
        (self.num_worlds,), dtype=torch.int32, device=self.torch_device,
    )
    self._mob_in_window_indices_wp = wp.from_torch(
        self._mob_in_window_indices, dtype=wp.int32,
    )
    self._mob_in_window_count_wp = wp.from_torch(
        self._mob_in_window_count, dtype=wp.int32,
    )

    # Screen-tile lists for the mob overlay. Births can raise the render count
    # up to MAX_MOBS, so the bins cover every storage slot.
    from warpcraft.engine.mobs.render_kernels import MobTileBins
    self._tile_bins = MobTileBins.allocate(
        num_worlds=self.num_worlds, render_width=self.render_width, render_height=self.render_height,
        max_mobs=MAX_MOBS, device=self.device,
    )

    from warpcraft.engine.mob_specs import build_mob_mesh_bank
    from .mob_catalog import (
        COW_FEMALE, COW_MALE,
        DARKASTHAAN,
        FIREPUFFIN,
        GAZELLE_FEMALE, GAZELLE_MALE,
        GLOBO_MOB_CATALOG,
        IMPETHU,
        KUBWAKUBWA,
        LAVAOX_FEMALE, LAVAOX_MALE,
        MONGOOSE,
        PEGASUN_FEMALE, PEGASUN_MALE,
        PUMA,
        SKIPFUNGUS,
        SNEACHAN,
        WOLF_FEMALE, WOLF_MALE,
    )

    self._mob_mesh = build_mob_mesh_bank(
        [
            (COW_FEMALE, COW_MALE),
            (PEGASUN_FEMALE, PEGASUN_MALE),
            (WOLF_FEMALE, WOLF_MALE),
            (GAZELLE_FEMALE, GAZELLE_MALE),
            (SNEACHAN,),
            (IMPETHU,),
            (LAVAOX_FEMALE, LAVAOX_MALE),
            (PUMA,),
            (DARKASTHAAN,),
            (KUBWAKUBWA,),
            (MONGOOSE,),
            (SKIPFUNGUS,),
            (FIREPUFFIN,),
        ],
        num_catalog_species=len(GLOBO_MOB_CATALOG),
        device=self.device,
        torch_device=self.torch_device,
    )

    species_row_cpu = self._mob_mesh.get("species_row_cpu")
    if species_row_cpu is not None:
        self._suppress_unrendered_mesh_species(species_row_cpu)

    from warpcraft.engine.mob_specs import build_species_table
    from .mob_catalog import GLOBO_MOB_CATALOG
    self._species_catalog = GLOBO_MOB_CATALOG
    self._species_table = build_species_table(
        GLOBO_MOB_CATALOG, device=self.device,
    )
    from .food_table import GLOBO_FOOD_TABLE, build_food_rules_table
    self._food_rules_table = build_food_rules_table(
        GLOBO_FOOD_TABLE, device=self.device,
    )
    self._mob_species_max_hp_cpu = torch.tensor(
        [s.max_hp for s in GLOBO_MOB_CATALOG],
        dtype=torch.float32, device=self.torch_device,
    )
    self._mob_species_hover_height_cpu = torch.tensor(
        [float(s.hover_height) for s in GLOBO_MOB_CATALOG],
        dtype=torch.float32, device=self.torch_device,
    )
    self._mob_species_energy_max_cpu = torch.tensor(
        [float(s.energy_max) for s in GLOBO_MOB_CATALOG],
        dtype=torch.float32, device=self.torch_device,
    )

    self._mob_render_count = int(self._mob_home_count)

    self._mob_active_count = torch.full(
        (self.num_worlds,),
        int(self._mob_home_count),
        dtype=torch.int32,
        device=self.torch_device,
    )
    self._mob_active_count_wp = wp.from_torch(
        self._mob_active_count, dtype=wp.int32,
    )


def initialize_actor_homes(self) -> None:
    # Previous window origin — used to detect sliding-window shifts and
    # adjust mob positions by the same delta (see shift_mobs_for_window_slide_kernel).
    self._prev_window_origin_x = torch.zeros(self.num_worlds, dtype=torch.int32, device=self.torch_device)
    self._prev_window_origin_y = torch.zeros(self.num_worlds, dtype=torch.int32, device=self.torch_device)
    self._prev_window_origin_x_wp = wp.from_torch(self._prev_window_origin_x, dtype=wp.int32)
    self._prev_window_origin_y_wp = wp.from_torch(self._prev_window_origin_y, dtype=wp.int32)

    # Actor homes use source-space coordinates so window slides do not
    # lose off-window actors. Device generation writes spawn templates for
    # the selected worlds; maintenance advances mutable homes as mobs walk.
    # Species rows include sex where the catalog distinguishes it. Births
    # append population slots, so these records are not immutable CPU metadata.
    n = self._mob_home_count
    pad = MAX_MOBS  # tensor is always MAX_MOBS wide for kernel indexing

    self._mob_initial_sx = torch.zeros(self.num_worlds, pad, dtype=torch.int32, device=self.torch_device)
    self._mob_initial_sy = torch.zeros(self.num_worlds, pad, dtype=torch.int32, device=self.torch_device)
    self._mob_initial_sz = torch.zeros(self.num_worlds, pad, dtype=torch.int32, device=self.torch_device)
    self._mob_home_species = torch.zeros(self.num_worlds, pad, dtype=torch.int32, device=self.torch_device)
    for i in range(n):
        self._mob_initial_sx[:, i] = self._mob_initial_sx_cpu[i]
        self._mob_initial_sy[:, i] = self._mob_initial_sy_cpu[i]
        self._mob_initial_sz[:, i] = self._mob_initial_sz_cpu[i]
        self._mob_home_species[:, i] = self._mob_initial_species_cpu[i]

    # Mutable home — starts as a copy of initial.  Updated every step
    # as mobs walk around so they reappear at their last known position.
    self._mob_home_sx = self._mob_initial_sx.clone()
    self._mob_home_sy = self._mob_initial_sy.clone()
    self._mob_home_sz = self._mob_initial_sz.clone()

    self._mob_home_species_wp = wp.from_torch(self._mob_home_species, dtype=wp.int32)
    self._mob_home_sx_wp = wp.from_torch(self._mob_home_sx, dtype=wp.int32)
    self._mob_home_sy_wp = wp.from_torch(self._mob_home_sy, dtype=wp.int32)
    self._mob_home_sz_wp = wp.from_torch(self._mob_home_sz, dtype=wp.int32)
