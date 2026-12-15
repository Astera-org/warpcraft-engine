from __future__ import annotations

# Sample Globo's ambient temperature before metabolism or mob tolerance.
# The ordered calculation is weather/altitude, water/geothermal/shelter,
# indexed block sources, live flames/embers, then neighboring mob auras.
# All reads use existing device views; this module owns no simulation storage.
import warp as wp
from .runtime_rules import GloboComponent
from warpcraft.engine.grid_access import get_block_by_window_coords
from warpcraft.engine.grid_types import (
    GridShape,
    WindowVoxelView,
    grid_coord,
    grid_shape,
    window_voxel_view,
)
from warpcraft.engine.kernel_components import (
    MobStorage,
    MovementParams,
    PlayerState,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from .noon_light import globo_noon_light
from .temperature_state import GloboTemperatureInputs, GloboFireState


@wp.func
def _compute_globo_ambient_temp(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    player: PlayerState,
    mobs: MobStorage,
    max_mobs: int,
    globo: GloboComponent,
    movement: MovementParams,
    world: int,
    temperature: GloboTemperatureInputs,
    fire: GloboFireState,
) -> float:
    px = player.pos[world, 0]
    py = player.pos[world, 1]
    pz = player.pos[world, 2]
    eye_z = pz + movement.eye_height
    return _compute_globo_ambient_at_pos(
        storage, sliding, geometry,
        mobs, max_mobs, globo, world,
        px, py, pz, eye_z,
        -1,
        temperature, fire,
    )


@wp.func
def _compute_globo_ambient_at_pos(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    mobs: MobStorage,
    max_mobs: int,
    globo: GloboComponent,
    world: int,
    px: float,
    py: float,
    pz: float,
    eye_z: float,
    self_mob_index: int,
    temperature: GloboTemperatureInputs,
    fire: GloboFireState,
) -> float:
    base_ambient = globo.weather.temperature[0]
    altitude_offset = float(0.0)
    if pz > globo.climate.body_altitude_threshold_z:
        # Cool by -0.0067 * altitude once above threshold (y > 50).
        altitude_offset = -globo.climate.body_altitude_temp_drop_per_block * (
            pz - globo.climate.body_sea_level_z
        )
    ambient = base_ambient + altitude_offset

    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)

    head_x = int(wp.floor(px))
    head_y = int(wp.floor(py))
    head_z = int(wp.floor(eye_z))

    head_block = get_block_by_window_coords(
        window, world, grid_coord(head_x, head_y, head_z), shape,
    )
    in_water = int(0)
    if (
        head_block == globo.thermal_blocks.body_water_block_id
        or head_block == globo.thermal_blocks.body_freshwater_block_id
    ):
        in_water = 1

    handled_underground = int(0)
    if globo.climate.body_geothermal_enabled != 0:
        if in_water != 0 and pz < globo.climate.body_deep_ocean_z:
            ambient = globo.climate.body_deep_ocean_temp
            handled_underground = 1
        elif pz < globo.climate.body_av_temp_depth_z:
            denom = globo.climate.body_geothermal_floor_z - globo.climate.body_av_temp_depth_z
            if denom != 0.0:
                factor = (
                    globo.climate.body_geothermal_floor_temp - globo.climate.body_av_temp_celsius
                ) / denom
                ambient = factor * (pz - globo.climate.body_av_temp_depth_z) + globo.climate.body_av_temp_celsius
            else:
                ambient = globo.climate.body_av_temp_celsius
            handled_underground = 1
        elif pz < globo.climate.body_sea_level_z and in_water == 0:
            span = globo.climate.body_sea_level_z - globo.climate.body_av_temp_depth_z
            if span > 0.0:
                x = (pz - globo.climate.body_av_temp_depth_z) / span
                if x < 0.0:
                    x = 0.0
                elif x > 1.0:
                    x = 1.0
                ambient = ambient * x + globo.climate.body_av_temp_celsius * (1.0 - x)

    if in_water != 0 and handled_underground == 0:
        sea = globo.weather.sea_temperature[0]
        if sea > 100.0:
            sea = 100.0
        elif sea < 0.0:
            sea = 0.0
        ambient = sea

    if in_water == 0 and handled_underground == 0:
        sky_light = globo_noon_light(
            temperature.light_level, temperature.collision_solid, window, world, head_x, head_y, head_z + 1, shape,
        )
        if sky_light <= globo.shelter.body_shelter_high_light_threshold:
            av = globo.shelter.body_shelter_av_temp
            fraction = globo.shelter.body_shelter_high_fraction
            if sky_light <= globo.shelter.body_shelter_low_light_threshold:
                fraction = globo.shelter.body_shelter_low_fraction
            elif sky_light <= globo.shelter.body_shelter_mid_light_threshold:
                fraction = globo.shelter.body_shelter_mid_fraction
            ambient = ambient * (1.0 - fraction) + av * fraction

    foot_z = int(wp.floor(pz))
    r = globo.thermal_blocks.body_heat_source_radius
    if r > 0 and in_water == 0:
        r_f = float(r)
        n = temperature.heat_source_count[world]
        for i in range(n):
            bx = temperature.heat_source_local_x[world, i]
            by = temperature.heat_source_local_y[world, i]
            bz = temperature.heat_source_local_z[world, i]
            fx = float(bx - head_x)
            fy = float(by - head_y)
            fz = float(bz - foot_z)
            if wp.abs(fx) > r_f or wp.abs(fy) > r_f or wp.abs(fz) > r_f:
                continue
            dist_sq = fx * fx + fy * fy + fz * fz
            temp_eff = temperature.heat_source_temp_effect[world, i]
            temp_max = temperature.heat_source_temp_max[world, i]
            contribution = float(0.0)
            if dist_sq == 0.0:
                if temp_eff > 0.0:
                    contribution = temp_max / 3.0
                else:
                    contribution = temp_eff
            elif dist_sq <= 1.0:
                # Multiply by 6 only when standing directly above the heat
                # source (source at z - 1).
                if fz < -0.5:
                    contribution = temp_eff * 6.0
                else:
                    contribution = temp_eff
            else:
                if _has_clear_temp_path(
                    window, world, shape, temperature.collision_solid,
                    head_x, head_y, foot_z, bx, by, bz,
                ) != 0:
                    contribution = temp_eff / wp.sqrt(dist_sq)
            ambient = _apply_heat_cap(ambient, contribution, temp_max)

        flame_eff = globo.thermal_blocks.body_flame_temp_effect
        if flame_eff != 0.0:
            flame_max = globo.thermal_blocks.body_flame_temp_effect_max
            # The counter keeps counting spawns past capacity (the append is
            # skipped, not the increment), so bound the walk by the arrays.
            fn = wp.min(fire.flame_count[world], fire.flame_local_x.shape[1])
            for i in range(fn):
                if fire.flame_ttl[world, i] <= 0.0:
                    continue
                bx = fire.flame_local_x[world, i]
                by = fire.flame_local_y[world, i]
                bz = fire.flame_local_z[world, i]
                ffx = float(bx - head_x)
                ffy = float(by - head_y)
                ffz = float(bz - foot_z)
                if wp.abs(ffx) > r_f or wp.abs(ffy) > r_f or wp.abs(ffz) > r_f:
                    continue
                dist_sq = ffx * ffx + ffy * ffy + ffz * ffz
                contribution = float(0.0)
                if dist_sq == 0.0:
                    if flame_eff > 0.0:
                        contribution = flame_max / 3.0
                    else:
                        contribution = flame_eff
                elif dist_sq <= 1.0:
                    if ffz < -0.5:
                        contribution = flame_eff * 6.0
                    else:
                        contribution = flame_eff
                else:
                    if _has_clear_temp_path(
                        window, world, shape, temperature.collision_solid,
                        head_x, head_y, foot_z, bx, by, bz,
                    ) != 0:
                        contribution = flame_eff / wp.sqrt(dist_sq)
                ambient = _apply_heat_cap(ambient, contribution, flame_max)
        ember_eff = globo.thermal_blocks.body_ember_temp_effect
        if ember_eff != 0.0:
            ember_max = globo.thermal_blocks.body_ember_temp_effect_max
            en = wp.min(fire.ember_count[world], fire.ember_local_x.shape[1])
            for i in range(en):
                if fire.ember_ttl[world, i] <= 0.0:
                    continue
                bx = fire.ember_local_x[world, i]
                by = fire.ember_local_y[world, i]
                bz = fire.ember_local_z[world, i]
                efx = float(bx - head_x)
                efy = float(by - head_y)
                efz = float(bz - foot_z)
                if wp.abs(efx) > r_f or wp.abs(efy) > r_f or wp.abs(efz) > r_f:
                    continue
                dist_sq = efx * efx + efy * efy + efz * efz
                contribution = float(0.0)
                if dist_sq == 0.0:
                    if ember_eff > 0.0:
                        contribution = ember_max / 3.0
                    else:
                        contribution = ember_eff
                elif dist_sq <= 1.0:
                    if efz < -0.5:
                        contribution = ember_eff * 6.0
                    else:
                        contribution = ember_eff
                else:
                    if _has_clear_temp_path(
                        window, world, shape, temperature.collision_solid,
                        head_x, head_y, foot_z, bx, by, bz,
                    ) != 0:
                        contribution = ember_eff / wp.sqrt(dist_sq)
                ambient = _apply_heat_cap(ambient, contribution, ember_max)

    mob_radius = globo.thermal_mobs.body_mob_heat_radius
    if mob_radius > 0.0 and max_mobs > 0:
        for mob in range(max_mobs):
            if mob == self_mob_index:
                continue
            if mobs.alive[world, mob] == 0:
                continue
            sp_id = mobs.species_id[world, mob]
            gain = float(0.0)
            cap = float(0.0)
            if sp_id == globo.thermal_mobs.body_lavaox_female_species_id and sp_id >= 0:
                gain = globo.thermal_mobs.body_lavaox_female_thermal_gain
                cap = globo.thermal_mobs.body_lavaox_max_temp
            elif sp_id == globo.thermal_mobs.body_lavaox_male_species_id and sp_id >= 0:
                gain = globo.thermal_mobs.body_lavaox_male_thermal_gain
                cap = globo.thermal_mobs.body_lavaox_max_temp
            elif sp_id == globo.thermal_mobs.body_firepuffin_species_id and sp_id >= 0:
                gain = globo.thermal_mobs.body_firepuffin_thermal_gain
                cap = globo.thermal_mobs.body_firepuffin_max_temp
            if gain <= 0.0:
                continue
            mx = mobs.pos[world, mob, 0]
            my = mobs.pos[world, mob, 1]
            mz = mobs.pos[world, mob, 2]
            fx = mx - px
            fy = my - py
            fz = mz - eye_z
            dist_sq = fx * fx + fy * fy + fz * fz
            if dist_sq >= mob_radius * mob_radius:
                continue
            contribution = float(0.0)
            if dist_sq <= 1.0:
                contribution = gain
            else:
                contribution = gain / wp.sqrt(dist_sq)
            ambient = _apply_heat_cap(ambient, contribution, cap)

    return ambient


@wp.func
def _has_clear_temp_path(
    window: WindowVoxelView,
    world: int,
    shape: GridShape,
    collision_solid: wp.array(dtype=wp.uint8),
    x0: int,
    y0: int,
    z0: int,
    x1: int,
    y1: int,
    z1: int,
) -> int:
    # Block heat radiation when a solid wall sits between the actor and a
    # distant source (dist > 1).
    dx = x1 - x0
    dy = y1 - y0
    dz = z1 - z0
    steps = wp.max(wp.abs(dx), wp.max(wp.abs(dy), wp.abs(dz)))
    if steps <= 1:
        return 1
    inv_steps = 1.0 / float(steps)
    for s in range(1, steps):
        t = float(s) * inv_steps
        cx = int(wp.floor(float(x0) + 0.5 + float(dx) * t))
        cy = int(wp.floor(float(y0) + 0.5 + float(dy) * t))
        cz = int(wp.floor(float(z0) + 0.5 + float(dz) * t))
        blk = get_block_by_window_coords(window, world, grid_coord(cx, cy, cz), shape)
        if collision_solid[blk] != wp.uint8(0):
            return 0
    return 1


@wp.func
def _apply_heat_cap(
    ambient: float,
    contribution: float,
    temp_max: float,
) -> float:
    new_ambient = ambient + contribution
    if contribution > 0.0:
        if new_ambient < temp_max:
            return new_ambient
        elif ambient < temp_max:
            return temp_max
        return ambient
    if contribution < 0.0:
        if new_ambient > temp_max:
            return new_ambient
        elif ambient > temp_max:
            return temp_max
        return ambient
    return ambient

