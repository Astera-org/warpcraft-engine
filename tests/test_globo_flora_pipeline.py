from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import warp as wp


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from warpcraft.engine.constants import BLOCK_AIR
from warpcraft.env.globo.blocks import (
    BLOCK_DUNELAND_SOIL,
    BLOCK_GRASSLAND_SOIL,
    BLOCK_LIMESTONE,
    BLOCK_MARSHLAND_SOIL,
    BLOCK_WOODLAND_SOIL,
)
from warpcraft.engine.material_tables import DRAWTYPE_XCROSS, build_default_material_tables
from warpcraft.env.globo.flora import (
    BLOCK_SARI,
    BLOCK_TANAI,
    FLORA_BLOCK_BASE_ID,
    GLOBO_FLORA,
    SARI,
    TANAI,
    register_flora,
)
from warpcraft.env.globo.world_gen_batched import (
    derive_heightmaps_batched_kernel,
    pack_flora_group,
    scatter_submerged_fused_kernel,
    scatter_surface_fused_kernel,
)


def _run_surface_scatter(voxels: np.ndarray, specs, *, water_level: int, world_seed: int = 0) -> None:
    X, Y, Z = voxels.shape
    with wp.ScopedDevice("cpu"):
        n, block, fill, poff, colh, zmin, zmax, seed, soil = pack_flora_group(
            list(enumerate(specs)), world_seed=world_seed, water_level=water_level)
        region = wp.array(np.ascontiguousarray(voxels[None]), dtype=wp.uint8)
        hm = wp.zeros((1, X, Y), dtype=wp.int32)
        sb = wp.zeros((1, X, Y), dtype=wp.int32)
        st = wp.zeros((1, X, Y), dtype=wp.int32)
        wp.launch(derive_heightmaps_batched_kernel, dim=(1, X, Y), inputs=[wp.zeros(1,dtype=wp.int32,device=region.device),region, Z, hm, sb, st])
        zero = wp.zeros(1, dtype=int)
        wp.launch(scatter_surface_fused_kernel, dim=(1, X, Y), inputs=[wp.zeros(1,dtype=wp.int32,device=region.device),
            region, Z, hm, n, block, fill, poff, colh, zmin, zmax, seed, soil,
            zero, zero, zero, 0, 0, X, Y])
        voxels[:] = region.numpy()[0]


def _run_submerged_scatter(voxels: np.ndarray, specs, *, water_level: int, world_seed: int = 0) -> None:
    X, Y, Z = voxels.shape
    with wp.ScopedDevice("cpu"):
        n, block, fill, poff, colh, zmin, zmax, seed, soil = pack_flora_group(
            list(enumerate(specs)), world_seed=world_seed, water_level=water_level)
        region = wp.array(np.ascontiguousarray(voxels[None]), dtype=wp.uint8)
        hm = wp.zeros((1, X, Y), dtype=wp.int32)
        seabed = wp.zeros((1, X, Y), dtype=wp.int32)
        st = wp.zeros((1, X, Y), dtype=wp.int32)
        wp.launch(derive_heightmaps_batched_kernel, dim=(1, X, Y), inputs=[wp.zeros(1,dtype=wp.int32,device=region.device),region, Z, hm, seabed, st])
        zero = wp.zeros(1, dtype=int)
        wp.launch(scatter_submerged_fused_kernel, dim=(1, X, Y), inputs=[wp.zeros(1,dtype=wp.int32,device=region.device),
            region, Z, seabed, int(water_level), n, block, fill, poff, colh, zmin, zmax, seed,
            soil, zero, zero, zero, 0, 0, X, Y])
        voxels[:] = region.numpy()[0]


def _forced(spec):
    """Same spec but fill_ratio=1.0 — every eligible column places, so
    placement-rule tests assert on WHERE blocks land, not on the RNG."""
    return replace(spec, fill_ratio=1.0)


def test_engine_default_tables_have_no_sari_knowledge() -> None:
    """The slot used to be hardcoded in engine/material_tables.py.

    Now it has to be vacant — sari belongs to the env."""
    tables = build_default_material_tables()
    # Drawtype defaults to 0 (CUBE) on every untouched slot.
    assert int(tables.drawtype[BLOCK_SARI]) == 0
    # Collision defaults to 1 (solid).
    assert int(tables.collision_solid[BLOCK_SARI]) == 1
    # Replaceable defaults to 0 (cannot be overwritten by placement).
    assert int(tables.replaceable[BLOCK_SARI]) == 0
    # New tables: climbable and damage_per_second exist and zero out.
    assert tables.climbable.shape == (256,)
    assert tables.damage_per_second.shape == (256,)
    assert int(tables.climbable[BLOCK_SARI]) == 0
    assert int(tables.damage_per_second[BLOCK_SARI]) == 0


def test_register_flora_populates_per_block_tables() -> None:
    """register_flora is the only path the env writes flora rows."""
    tables = build_default_material_tables()
    register_flora(tables, GLOBO_FLORA)

    # Every spec in the catalogue ends up with its requested values.
    for spec in GLOBO_FLORA:
        b = int(spec.block_id)
        assert int(tables.drawtype[b])          == spec.drawtype
        assert int(tables.collision_solid[b])   == spec.collision_solid
        assert int(tables.climbable[b])         == spec.climbable
        assert int(tables.light_emission[b])    == spec.light_source
        assert int(tables.damage_per_second[b]) == spec.damage_per_second
        # Plants are buildable_to / floodable in Luanti; solid cubes
        # (glow stone) are not.
        plant = int(spec.collision_solid == 0)
        assert int(tables.replaceable[b])       == plant
        assert int(tables.floor_attached[b])    == plant


def test_sari_spec_matches_luanti_decoration_record() -> None:
    assert SARI.block_id == BLOCK_SARI == FLORA_BLOCK_BASE_ID
    assert SARI.name == "sari"
    assert SARI.fill_ratio == 0.20
    assert BLOCK_GRASSLAND_SOIL in SARI.place_on_soils
    # Plain xcross sprite — no glow, no damage, not climbable.
    assert SARI.drawtype == int(DRAWTYPE_XCROSS)
    assert SARI.collision_solid == 0
    assert SARI.climbable == 0
    assert SARI.light_source == 0
    assert SARI.damage_per_second == 0


def test_tanai_spec_matches_luanti_decoration_record() -> None:
    assert TANAI.block_id == BLOCK_TANAI == FLORA_BLOCK_BASE_ID + 1
    assert TANAI.name == "tanai"
    assert TANAI.fill_ratio == 0.30
    assert BLOCK_MARSHLAND_SOIL in TANAI.place_on_soils
    # Same flora-no-behaviour profile as sari.
    assert TANAI.drawtype == int(DRAWTYPE_XCROSS)
    assert TANAI.collision_solid == 0
    assert TANAI.climbable == 0
    assert TANAI.light_source == 0
    assert TANAI.damage_per_second == 0
    # Distinct block id from sari.
    assert TANAI.block_id != SARI.block_id


def test_globo_flora_catalogue_holds_both_species() -> None:
    names = {spec.name for spec in GLOBO_FLORA}
    # Original two stay in the catalogue.
    assert {"sari", "tanai"}.issubset(names)
    # Spec names must be unique — that is what world-gen uses to key
    # the per-spec placement-count log.
    spec_names = [spec.name for spec in GLOBO_FLORA]
    assert len(spec_names) == len(set(spec_names))
    from warpcraft.env.globo.flora import BLOCK_SEA_BEANS
    block_ids = [spec.block_id for spec in GLOBO_FLORA]
    duplicates = [b for b in set(block_ids) if block_ids.count(b) > 1]
    assert duplicates == [BLOCK_SEA_BEANS], (
        f"unexpected duplicate block ids: {duplicates}"
    )


def test_full_simple_flora_set_is_present_and_distinct() -> None:
    expected = {
        # nodes_nature plantlike (Lua fill_ratio)
        "sari", "tanai", "alaf", "damo", "vansano", "thoka",
        "momo", "tashvish",
        # nodes_nature plantlike (Lua noise — approximated)
        "gitiri", "bronach", "wiha", "hakimi", "tikusati",
        "nebiyi", "zufani", "galanta", "marbhan", "anperla",
        # main mod plain plantlike
        "barley", "coffee", "dawn_cactus", "descor", "goldcap",
        "grib_weed", "gumboline", "papaya", "potatoes", "sumac",
        # Glowing
        "merki", "moon_berry", "sun_berry",
        "pulse_blossom", "pulse_blossom_on",
        # Damaging
        "brambles", "thorns", "thorns_fruit",
        # Cube glow
        "glow_stone",
        # Vertical canes (climbable)
        "gemedi", "cana", "tiken", "chalin",
        # Underwater rooted (nodes_nature)
        "kelp", "seagrass", "sea_lettuce",
        # Aquatic main-mod (beach + 3 sea-bean depth bands)
        "balloo_hyce_plant",
        "sea_beans_shallow", "sea_beans_deep", "sea_beans_deeper",
    }
    names = {spec.name for spec in GLOBO_FLORA}
    assert names == expected, f"missing or extra species: {names ^ expected}"


def test_every_simple_flora_spec_is_xcross_or_cube_pass_through() -> None:
    """Every spec is plantlike (xcross) or a Luanti `normal` cube.

    Cube specs (currently glow_stone) are walkable rocks that share the
    decoration pipeline with flora.  Plantlike specs are pass-through
    sprites; canes, leaves, and other special shapes are not in this set.
    """
    from warpcraft.engine.material_tables import DRAWTYPE_CUBE
    for spec in GLOBO_FLORA:
        assert spec.drawtype in (int(DRAWTYPE_XCROSS), int(DRAWTYPE_CUBE)), spec.name
        if spec.drawtype == int(DRAWTYPE_XCROSS):
            assert spec.collision_solid == 0, spec.name
        else:
            assert spec.collision_solid == 1, spec.name
        if spec.name in ("tiken", "chalin"):
            assert spec.climbable == 1, spec.name
        else:
            assert spec.climbable == 0, spec.name
        assert 0 <= spec.light_source      <= 15, spec.name
        assert 0 <= spec.damage_per_second <= 255, spec.name
        # fill_ratio in [0, 0.5] — pulse_blossom_on intentionally has 0
        # because Lua never auto-scatters its "on" state; player-spawned
        # only.  Other species must have a positive density.
        assert 0.0 <= spec.fill_ratio <= 0.5, spec.name
        # Altitude band must be a valid range.
        assert spec.y_min_luanti <= spec.y_max_luanti, spec.name
        # At least one soil to land on (glow_stone has highland here).
        assert len(spec.place_on_soils) >= 1, spec.name


def test_glow_species_land_in_light_emission_table() -> None:
    """Every glowing spec writes its `light_source` to MaterialTables.

    Covers merki (light=2, dim halo), moon_berry (light=4),
    sun_berry (light=13, bright torch).  After register_flora runs
    the lighting kernel will flood-fill light from these blocks.
    """
    from warpcraft.env.globo.flora import (
        MERKI, MOON_BERRY, SUN_BERRY,
        BLOCK_MERKI, BLOCK_MOON_BERRY, BLOCK_SUN_BERRY,
    )

    assert MERKI.light_source      == 2
    assert MOON_BERRY.light_source == 4
    assert SUN_BERRY.light_source  == 13

    tables = build_default_material_tables()
    register_flora(tables, GLOBO_FLORA)
    assert int(tables.light_emission[BLOCK_MERKI])      == 2
    assert int(tables.light_emission[BLOCK_MOON_BERRY]) == 4
    assert int(tables.light_emission[BLOCK_SUN_BERRY])  == 13


def test_damage_species_land_in_damage_per_second_table() -> None:
    from warpcraft.env.globo.flora import (
        BRAMBLES, THORNS,
        BLOCK_BRAMBLES, BLOCK_THORNS,
    )

    assert BRAMBLES.damage_per_second == 50
    assert THORNS.damage_per_second   == 50
    # No glow on damage species.
    assert BRAMBLES.light_source == 0
    assert THORNS.light_source   == 0

    tables = build_default_material_tables()
    register_flora(tables, GLOBO_FLORA)
    assert int(tables.damage_per_second[BLOCK_BRAMBLES]) == 50
    assert int(tables.damage_per_second[BLOCK_THORNS])   == 50
    # And no glow leaked into the table for damage species.
    assert int(tables.light_emission[BLOCK_BRAMBLES]) == 0
    assert int(tables.light_emission[BLOCK_THORNS])   == 0


def test_pulse_blossom_on_is_the_only_glow_and_damage_species() -> None:
    # pulse_blossom_on has NO contact `damage_per_second` (damage comes
    # solely from its periodic AoE pulse).
    combos = [
        spec.name for spec in GLOBO_FLORA
        if spec.light_source > 0 and spec.damage_per_second > 0
    ]
    assert combos == [], (
        f"unexpected glow+damage species in simple-flora set: {combos}"
    )

    from warpcraft.env.globo.flora import BLOCK_PULSE_BLOSSOM_ON, PULSE_BLOSSOM_ON
    assert PULSE_BLOSSOM_ON.light_source == 10
    assert PULSE_BLOSSOM_ON.damage_per_second == 0
    tables = build_default_material_tables()
    register_flora(tables, GLOBO_FLORA)
    assert int(tables.light_emission[BLOCK_PULSE_BLOSSOM_ON]) == 10
    assert int(tables.damage_per_second[BLOCK_PULSE_BLOSSOM_ON]) == 0


def test_canes_match_lua_faithful_climbable_and_stack_seven_blocks_tall() -> None:
    from warpcraft.env.globo.flora import (
        CANA, CHALIN, GEMEDI, TIKEN,
        BLOCK_CANA, BLOCK_CHALIN, BLOCK_GEMEDI, BLOCK_TIKEN,
    )

    for spec in (GEMEDI, CANA, TIKEN, CHALIN):
        assert spec.drawtype        == int(DRAWTYPE_XCROSS), spec.name
        assert spec.collision_solid == 0, spec.name
        assert spec.column_height   == 7, spec.name

    # Climbable per Lua — only tiken and chalin.
    assert GEMEDI.climbable == 0
    assert CANA.climbable   == 0
    assert TIKEN.climbable  == 1
    assert CHALIN.climbable == 1

    assert GEMEDI.damage_per_second == 0
    assert CANA.damage_per_second   == 0
    assert TIKEN.damage_per_second  == 50
    assert CHALIN.damage_per_second == 0

    assert BLOCK_GRASSLAND_SOIL in GEMEDI.place_on_soils
    assert BLOCK_MARSHLAND_SOIL in CANA.place_on_soils
    assert BLOCK_DUNELAND_SOIL  in TIKEN.place_on_soils
    assert BLOCK_WOODLAND_SOIL  in CHALIN.place_on_soils

    tables = build_default_material_tables()
    register_flora(tables, GLOBO_FLORA)
    assert int(tables.climbable[BLOCK_GEMEDI]) == 0
    assert int(tables.climbable[BLOCK_CANA])   == 0
    assert int(tables.climbable[BLOCK_TIKEN])  == 1
    assert int(tables.climbable[BLOCK_CHALIN]) == 1
    assert int(tables.damage_per_second[BLOCK_TIKEN]) == 50


def test_underwater_rooted_specs_carry_submerged_flag() -> None:
    from warpcraft.engine.constants import BLOCK_GRAVEL, BLOCK_SAND
    from warpcraft.env.globo.blocks import BLOCK_SILT
    from warpcraft.env.globo.flora import (
        KELP, SEAGRASS, SEA_LETTUCE,
        BLOCK_KELP, BLOCK_SEAGRASS, BLOCK_SEA_LETTUCE,
    )

    for spec in (KELP, SEAGRASS, SEA_LETTUCE):
        assert spec.submerged is True, spec.name
        assert spec.drawtype == int(DRAWTYPE_XCROSS), spec.name
        assert spec.collision_solid == 0, spec.name
        assert spec.climbable       == 0, spec.name
        assert spec.light_source    == 0, spec.name

    assert KELP.column_height        == 5
    assert SEAGRASS.column_height    == 1
    assert SEA_LETTUCE.column_height == 1

    assert BLOCK_GRAVEL in KELP.place_on_soils
    assert BLOCK_SAND   in SEAGRASS.place_on_soils
    assert BLOCK_SILT   in SEA_LETTUCE.place_on_soils

    # Submerged specs still register block ids.
    tables = build_default_material_tables()
    register_flora(tables, GLOBO_FLORA)
    for block_id in (BLOCK_KELP, BLOCK_SEAGRASS, BLOCK_SEA_LETTUCE):
        assert int(tables.drawtype[block_id])        == int(DRAWTYPE_XCROSS)
        assert int(tables.collision_solid[block_id]) == 0


def test_scatter_on_soil_stacks_climbable_canes_seven_blocks_tall() -> None:
    """A cane spec with `column_height=7` writes 7 consecutive blocks
    above each chosen surface column — enough for the engine's
    climbable check to see a continuous ladder.
    """
    from warpcraft.env.globo.flora import GEMEDI, BLOCK_GEMEDI

    voxels = np.zeros((24, 24, 12), dtype=np.uint8)
    voxels[:, :, 0] = 4   # bedrock backing
    voxels[:, :, 1] = 4
    voxels[:, :, 2] = BLOCK_GRASSLAND_SOIL
    voxels[:, :, 3:] = BLOCK_AIR

    # Force every grassland column so the test pins the 7-tall stack, not
    # gemedi's sparse fill_ratio.  water_level=0 keeps the surface (z=2) inside
    # gemedi's altitude band (y_min=1 -> zmin=0).
    _run_surface_scatter(voxels, [_forced(GEMEDI)], water_level=0)

    # Base block lands one above the surface (z=3); every grassland column
    # is eligible, so all 24*24 columns get a cane.
    placements = (voxels[:, :, 3] == BLOCK_GEMEDI)
    base_count = int(placements.sum())
    assert base_count == 24 * 24
    # Tiers 1..6 above the base must also be GEMEDI for every chosen
    # column — we have 12 z slots so 7-tall fits without clipping.
    for offset in range(1, 7):
        assert (voxels[:, :, 3 + offset] == BLOCK_GEMEDI).sum() == base_count, (
            f"cane column tier {offset} did not get filled"
        )
    # Above the cane, the world stays air (we don't run past column_height).
    assert (voxels[:, :, 10:] == BLOCK_GEMEDI).sum() == 0


def test_scatter_submerged_places_kelp_only_on_underwater_gravel() -> None:
    """scatter_submerged drops sea-rooted plants onto seabed substrate
    cells whose column above is BLOCK_WATER and whose seabed sits at or
    below water level.  Mirror layout of `searooted_list` placement:
    the seafloor is gravel, water sits above, kelp roots in gravel and
    grows up through the water column.
    """
    from warpcraft.engine.constants import BLOCK_GRAVEL, BLOCK_WATER
    from warpcraft.env.globo.flora import KELP, BLOCK_KELP

    # Layout: 16x16x12, water_level=8.  z=0..1 bedrock backing,
    # z=2 gravel seabed, z=3..7 water (all submerged), z=8.. air.
    voxels = np.zeros((16, 16, 12), dtype=np.uint8)
    voxels[:, :, 0] = 4
    voxels[:, :, 1] = 4
    voxels[:, :, 2] = BLOCK_GRAVEL
    voxels[:, :, 3:8] = BLOCK_WATER
    voxels[:, :, 8:] = BLOCK_AIR

    # Force placement so the test pins the underwater stacking, not the roll.
    _run_submerged_scatter(voxels, [_forced(KELP)], water_level=8)

    # Every placement starts at z=3 (seabed_z+1) where the kelp's bottom
    # block replaces the water cell — all 16*16 gravel columns are eligible.
    base_count = int((voxels[:, :, 3] == BLOCK_KELP).sum())
    assert base_count == 16 * 16

    # Kelp stacks `column_height=5` blocks up through the water column.
    for offset in range(1, 5):
        upper = (voxels[:, :, 3 + offset] == BLOCK_KELP).sum()
        # All 5 tiers fit inside the water column (z=3..7) so each tier
        # should equal the base count exactly.
        assert int(upper) == base_count, (
            f"kelp tier {offset} missing — wanted {base_count}, got {int(upper)}"
        )

    # Nothing above water level.
    assert (voxels[:, :, 8:] == BLOCK_KELP).sum() == 0


def test_aquatic_main_mod_flora_specs() -> None:
    from warpcraft.engine.constants import BLOCK_GRAVEL, BLOCK_SAND
    from warpcraft.env.globo.blocks import BLOCK_SILT
    from warpcraft.env.globo.flora import (
        BALLOO_HYCE_PLANT, BLOCK_BALLOO_HYCE_PLANT, BLOCK_SEA_BEANS,
        SEA_BEANS_DEEP, SEA_BEANS_DEEPER, SEA_BEANS_SHALLOW,
    )

    # balloo_hyce_plant: dry beach line, surface at sea level.
    assert BALLOO_HYCE_PLANT.block_id    == BLOCK_BALLOO_HYCE_PLANT
    assert BALLOO_HYCE_PLANT.submerged   is False
    assert BALLOO_HYCE_PLANT.y_min_luanti == 1
    assert BALLOO_HYCE_PLANT.y_max_luanti == 1
    assert BALLOO_HYCE_PLANT.place_offset_y == 1
    assert BALLOO_HYCE_PLANT.fill_ratio == 0.0006
    for sid in (BLOCK_SAND, BLOCK_SILT, BLOCK_GRAVEL):
        assert sid in BALLOO_HYCE_PLANT.place_on_soils

    # sea_beans: three depth-band variants share the same block id.
    for spec, depth in (
        (SEA_BEANS_SHALLOW, -2),
        (SEA_BEANS_DEEP,    -3),
        (SEA_BEANS_DEEPER,  -4),
    ):
        assert spec.block_id        == BLOCK_SEA_BEANS, spec.name
        assert spec.submerged       is True, spec.name
        assert spec.y_min_luanti    == depth, spec.name
        assert spec.y_max_luanti    == depth, spec.name
        assert spec.place_offset_y  == 1 - depth, spec.name  # block lands at water_level
        assert spec.fill_ratio      == 0.0015, spec.name


def test_scatter_submerged_places_sea_beans_at_water_level() -> None:
    from warpcraft.engine.constants import BLOCK_SAND, BLOCK_WATER
    from warpcraft.env.globo.flora import (
        BLOCK_SEA_BEANS, SEA_BEANS_SHALLOW, SEA_BEANS_DEEP, SEA_BEANS_DEEPER,
    )

    water_level = 8
    voxels = np.zeros((16, 16, 16), dtype=np.uint8)
    # Bedrock backing on z=0,1.  Sand seabed at three different depths in three
    # quadrants — all underwater.  Water fills from seabed+1 up to AND INCLUDING
    # z=water_level (matching runtime `fz <= water_level -> WATER`), so the
    # place-at-water-level cell is genuinely a water cell.
    voxels[:, :, 0] = 4
    voxels[:, :, 1] = 4
    # Quadrant A (x=0..7, y=0..7): seabed at z=5 → Luanti y=-2 (shallow)
    # Quadrant B (x=8.., y=0..7): seabed at z=4 → Luanti y=-3 (deep)
    # Quadrant C (x=8.., y=8..):  seabed at z=3 → Luanti y=-4 (deeper)
    voxels[:8,  :8,  2:5] = 4   # filler stone under quadrant A seabed
    voxels[:8,  :8,  5]   = BLOCK_SAND
    voxels[:8,  :8,  6:9] = BLOCK_WATER   # z=6,7,8
    voxels[8:,  :8,  2:4] = 4
    voxels[8:,  :8,  4]   = BLOCK_SAND
    voxels[8:,  :8,  5:9] = BLOCK_WATER   # z=5..8
    voxels[8:,  8:,  2:3] = 4
    voxels[8:,  8:,  3]   = BLOCK_SAND
    voxels[8:,  8:,  4:9] = BLOCK_WATER   # z=4..8
    # Quadrant D (x=0..7, y=8..): dry land at z=2 (no water above) — must skip.
    voxels[:8,  8:,  2]   = BLOCK_SAND
    voxels[:8,  8:,  3:]  = BLOCK_AIR
    voxels[:, :, 9:] = BLOCK_AIR

    # Force placement so the depth→water-level mapping is actually exercised;
    # each variant only matches its own seabed depth band.
    _run_submerged_scatter(
        voxels,
        [_forced(SEA_BEANS_SHALLOW), _forced(SEA_BEANS_DEEP), _forced(SEA_BEANS_DEEPER)],
        water_level=water_level,
    )

    placed = np.where(voxels == BLOCK_SEA_BEANS)
    # The three underwater quadrants (A/B/C) all place; D is dry.
    assert len(placed[2]) > 0

    # Every placement must land at z=water_level regardless of seabed depth —
    # that is the contract of place_offset_y for sea-bean stalks.
    for z in placed[2]:
        assert int(z) == water_level, (
            f"sea_beans landed at z={int(z)}, expected {water_level}"
        )

    # No placements in the dry quadrant.
    assert (voxels[:8, 8:, :] == BLOCK_SEA_BEANS).sum() == 0


def test_scatter_submerged_skips_dry_columns() -> None:
    """Same gravel surface, no water above — kelp must not place
    (the column above seabed is air, not water).
    """
    from warpcraft.engine.constants import BLOCK_GRAVEL
    from warpcraft.env.globo.flora import KELP, BLOCK_KELP

    voxels = np.zeros((8, 8, 8), dtype=np.uint8)
    voxels[:, :, 0] = 4
    voxels[:, :, 1] = 4
    voxels[:, :, 2] = BLOCK_GRAVEL
    voxels[:, :, 3:] = BLOCK_AIR

    # fill_ratio forced to 1.0 — so a zero result proves the water rule, not a
    # cold roll.  The cell above the gravel seabed is air, never water.
    _run_submerged_scatter(voxels, [_forced(KELP)], water_level=8)
    assert (voxels == BLOCK_KELP).sum() == 0


def test_register_flora_writes_every_species_into_tables() -> None:
    """Every species ends up addressable by its block id."""
    tables = build_default_material_tables()
    register_flora(tables, GLOBO_FLORA)
    for spec in GLOBO_FLORA:
        b = int(spec.block_id)
        assert int(tables.drawtype[b])        == spec.drawtype
        assert int(tables.collision_solid[b]) == spec.collision_solid
        assert int(tables.replaceable[b])     == int(spec.collision_solid == 0)


def test_scatter_separates_sari_grassland_from_tanai_marshland() -> None:
    """Two strips, two species — each ends up only on its own soil."""
    voxels = np.zeros((24, 24, 6), dtype=np.uint8)
    # Bedrock floor at z=0,1 so the surface is backed (scatter rejects
    # 1-block-thick floating shelves over caves).
    voxels[:, :, 0] = 4   # BLOCK_BEDROCK
    voxels[:, :, 1] = 4
    voxels[:12,  :, 2] = BLOCK_GRASSLAND_SOIL    # left half: sari country
    voxels[12:,  :, 2] = BLOCK_MARSHLAND_SOIL    # right half: tanai country
    voxels[:, :, 3:] = BLOCK_AIR

    # Both surface species in one pass (the kernel loops over species per
    # column); forced fill so every column on the matching soil places.
    _run_surface_scatter(voxels, [_forced(SARI), _forced(TANAI)], water_level=0)

    # sari only on grassland strip, tanai only on marshland strip.
    sari_columns  = (voxels == BLOCK_SARI ).sum(axis=2)
    tanai_columns = (voxels == BLOCK_TANAI).sum(axis=2)
    assert sari_columns[:12, :].sum()  == 12 * 24
    assert sari_columns[12:, :].sum()  == 0
    assert tanai_columns[:12, :].sum() == 0
    assert tanai_columns[12:, :].sum() == 12 * 24

    # Every spec sits on its z=3 row (cell directly above its soil),
    # never on top of the other species.
    assert (voxels[:12, :, 3] == BLOCK_SARI).sum()  == 12 * 24
    assert (voxels[12:, :, 3] == BLOCK_TANAI).sum() == 12 * 24


def test_scatter_on_soil_places_only_above_listed_soils() -> None:
    """Eligible cell = air sitting on top of a soil in spec.place_on_soils."""
    voxels = np.zeros((24, 24, 6), dtype=np.uint8)
    voxels[:, :, 0] = 4   # bedrock backing
    voxels[:, :, 1] = 4
    # z=2 holds a three-strip soil pattern: grassland | woodland | duneland.
    voxels[:8,   :, 2] = BLOCK_GRASSLAND_SOIL
    voxels[8:16, :, 2] = BLOCK_WOODLAND_SOIL
    voxels[16:,  :, 2] = BLOCK_DUNELAND_SOIL
    voxels[:, :, 3:] = BLOCK_AIR

    # Forced fill — sari is grassland-only, so a clean split proves the soil
    # filter, not the roll.
    _run_surface_scatter(voxels, [_forced(SARI)], water_level=0)

    sari_count_per_column = (voxels == BLOCK_SARI).sum(axis=2)
    # Every placement is in the grassland strip, never on woodland/duneland.
    assert sari_count_per_column[:8, :].sum()  == 8 * 24
    assert sari_count_per_column[8:, :].sum()  == 0

    # Each sari sits exactly one cell above its soil, at z=3.
    assert (voxels[:8, :, 3] == BLOCK_SARI).sum() == 8 * 24
    assert (voxels[:, :, :3] == BLOCK_SARI).sum() == 0
    assert (voxels[:, :, 4:] == BLOCK_SARI).sum() == 0


def test_scatter_on_soil_respects_air_only_rule() -> None:
    """A solid cell above the soil blocks placement entirely."""
    voxels = np.zeros((8, 8, 4), dtype=np.uint8)
    voxels[:, :, 0] = 4   # bedrock backing
    voxels[:, :, 1] = BLOCK_GRASSLAND_SOIL
    voxels[:, :, 2] = BLOCK_LIMESTONE  # not air — sari can't land here
    voxels[:, :, 3] = BLOCK_AIR

    # Forced fill — the surface column tops out at limestone (z=2), not the
    # buried grassland, so sari finds no eligible soil and places nothing.
    _run_surface_scatter(voxels, [_forced(SARI)], water_level=0)
    assert (voxels == BLOCK_SARI).sum() == 0


def test_scatter_on_soil_rejects_floating_one_block_shelves() -> None:
    """Caves under top stone leave 1-block soil shelves after biome
    paint.  Scattering grass on those visually puts it 'in the air'
    when seen from below.  scatter_on_soil must skip columns where the
    cell directly under the soil is air.
    """
    voxels = np.zeros((16, 16, 6), dtype=np.uint8)
    # Bedrock at z=0 — solid backing for the LEFT half.
    voxels[:8, :, 0] = 4
    voxels[:8, :, 1] = 4
    voxels[:8, :, 2] = BLOCK_GRASSLAND_SOIL
    # RIGHT half: floating soil shelf — z=0 bedrock, z=1 AIR (cave),
    # z=2 grassland_soil.  This is the post-paint cave-roof scenario.
    voxels[8:, :, 0] = 4
    voxels[8:, :, 1] = BLOCK_AIR
    voxels[8:, :, 2] = BLOCK_GRASSLAND_SOIL
    voxels[:, :, 3:] = BLOCK_AIR

    # Forced fill — every backed grassland column should place, so a clean
    # left/right split proves the backing check rejects the floating shelf.
    _run_surface_scatter(voxels, [_forced(SARI)], water_level=0)

    sari_per_column = (voxels == BLOCK_SARI).sum(axis=2)
    # All placements land on the LEFT half (real backed soil).
    assert sari_per_column[:8, :].sum() == 8 * 16
    assert sari_per_column[8:, :].sum() == 0


def test_scatter_on_soil_density_is_in_expected_band() -> None:
    """fill_ratio=0.2 over a fully-eligible flat surface should produce
    placements within ~3 sigma of the expected count."""
    voxels = np.zeros((128, 128, 4), dtype=np.uint8)
    voxels[:, :, 0] = 4   # bedrock backing
    voxels[:, :, 1] = BLOCK_GRASSLAND_SOIL
    voxels[:, :, 2:] = BLOCK_AIR

    # Real fill_ratio=0.2 — the per-cell hash RNG decides each column.
    _run_surface_scatter(voxels, [SARI], water_level=0)
    n = int((voxels[:, :, 2] == BLOCK_SARI).sum())

    # Bernoulli(p=0.2) over 16384 cells: mean=3277, sigma≈51.
    # ~5-sigma window keeps the hash-RNG count comfortably inside.
    assert 3000 <= n <= 3550, f"density way off: {n} placements"


def test_globo_texture_tables_build_with_full_flora_catalogue() -> None:
    """Smoke-test the env-side texture builders.

    Earlier this module hardcoded `BLOCK_SARI` in the cube-face atlas
    list; removing the import after the engine/env split landed a
    NameError that only surfaced at viewer startup on the H100.  Every
    species in GLOBO_FLORA must end up with both a cube face entry
    (fallback / icon use) and an xcross slot (the real render path).
    """
    from warpcraft.env.globo.textures import (
        build_globo_texture_tables,
        build_globo_xcross_tables,
    )

    cube_atlas, face_idx = build_globo_texture_tables()
    xcross_atlas, xcross_idx = build_globo_xcross_tables()

    assert cube_atlas.ndim == 3
    assert xcross_atlas.ndim == 3

    for spec in GLOBO_FLORA:
        cube_slot = int(face_idx[spec.block_id, 0])
        xcross_slot = int(xcross_idx[spec.block_id])
        assert cube_slot   >= 0, f"{spec.name}: missing cube atlas slot"
        assert xcross_slot >= 0, f"{spec.name}: missing xcross atlas slot"


def test_fused_flora_runs_full_catalogue_on_production_world_size() -> None:
    """Real worlds are 1024×1024×256.  Run the actual runtime fused surface
    table (`build_fused_flora_table` — every species at once) over a 1/16-area
    chunk (256×256×128 ≈ 8 M cells) so a regression that mis-sizes a per-cell
    launch or table crashes here, long before it reaches the H100 launcher.
    """
    from warpcraft.env.globo.world_gen_batched import build_fused_flora_table

    X, Y, Z = 256, 256, 128
    voxels = np.zeros((X, Y, Z), dtype=np.uint8)
    voxels[:, :, 0] = 4   # BLOCK_BEDROCK — just to be non-air
    voxels[:, :, 1] = 4
    # Stripe the soils so every surface biome is represented somewhere.
    soils = [
        BLOCK_GRASSLAND_SOIL, BLOCK_MARSHLAND_SOIL, BLOCK_WOODLAND_SOIL,
        BLOCK_DUNELAND_SOIL,
    ]
    for i, sid in enumerate(soils):
        voxels[i :: len(soils), :, 2] = np.uint8(sid)
    voxels[:, :, 3:] = BLOCK_AIR

    # water_level=2 puts the surface (z=2) inside the common species' altitude
    # bands (y_min=1 -> zmin=2).
    water_level = 2
    with wp.ScopedDevice("cpu"):
        ft = build_fused_flora_table(world_seed=0, water_level=water_level)
        region = wp.array(np.ascontiguousarray(voxels[None]), dtype=wp.uint8)
        hm = wp.zeros((1, X, Y), dtype=wp.int32)
        sb = wp.zeros((1, X, Y), dtype=wp.int32)
        st = wp.zeros((1, X, Y), dtype=wp.int32)
        wp.launch(derive_heightmaps_batched_kernel, dim=(1, X, Y), inputs=[wp.zeros(1,dtype=wp.int32,device=region.device),region, Z, hm, sb, st])
        zero = wp.zeros(1, dtype=int)
        wp.launch(scatter_surface_fused_kernel, dim=(1, X, Y), inputs=[wp.zeros(1,dtype=wp.int32,device=region.device),
            region, Z, hm, ft.s_num, ft.s_block, ft.s_fill, ft.s_poff, ft.s_colh,
            ft.s_zmin, ft.s_zmax, ft.s_seed, ft.s_soil,
            zero, zero, zero, 0, 0, X, Y])
        out = region.numpy()[0]

    # Surface flora lands at z>=3 (one above the z=2 surface); the whole slab
    # above the surface started as air, so any non-air there is a placement.
    placed = int((out[:, :, 3:] != BLOCK_AIR).sum())
    assert placed > 0


def test_scatter_places_balloo_hyce_on_the_dry_beach_line_only() -> None:
    # Water fills z <= water_level, so the shore's dry ground is the sand at
    # z = water_level with air above. The plant used to target the row below,
    # which always has water above it, so it never spawned.
    from dataclasses import replace

    from warpcraft.engine.constants import BLOCK_SAND, BLOCK_WATER
    from warpcraft.env.globo.flora import BALLOO_HYCE_PLANT, BLOCK_BALLOO_HYCE_PLANT

    water_level = 8
    voxels = np.zeros((16, 16, 16), dtype=np.uint8)
    voxels[:, :, :2] = 4
    voxels[:8, :, 2:water_level] = BLOCK_SAND                  # sea floor, sand top at z=7
    voxels[:8, :, water_level] = BLOCK_WATER                   # water up to z=water_level
    voxels[8:, :, 2:water_level + 1] = BLOCK_SAND              # dry beach, sand top at z=water_level
    _run_surface_scatter(voxels, [replace(BALLOO_HYCE_PLANT, fill_ratio=1.0)], water_level=water_level)

    assert (voxels[8:, :, water_level + 1] == BLOCK_BALLOO_HYCE_PLANT).all()
    assert (voxels == BLOCK_BALLOO_HYCE_PLANT).sum() == 8 * 16
