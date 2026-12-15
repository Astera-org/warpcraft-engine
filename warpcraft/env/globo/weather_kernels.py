from __future__ import annotations

import math

import warp as wp
from .climate_state import WeatherView, current_weather

TWO_PI = 2.0 * math.pi

from warpcraft.engine.constants import BLOCK_AIR, MOB_AI_DEAD
from warpcraft.engine.grid_access import get_block_by_window_coords
from warpcraft.engine.grid_types import grid_coord, grid_shape, window_voxel_view
from warpcraft.engine.kernel_components import (
    CameraBasis,
    FrameTargets,
    MobStorage,
    PlayerState,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from warpcraft.engine.raycast_dda import normalize3
from warpcraft.engine.render_kernels import (
    DayNightLighting,
    write_sky_color,
)


# The engine's `compute_day_night_sky_color` with a weather's own palette and
# sunset strength. It stays a separate function: it scales the sunset term
# in a different multiplication order, and sharing the engine's order moves
# Globo's sky by one sRGB step at some times of day.
@wp.func
def _weather_sky_blend(
    tod: float,
    day_r: float, day_g: float, day_b: float,
    dawn_r: float, dawn_g: float, dawn_b: float,
    night_r: float, night_g: float, night_b: float,
    sunset_strength: float,
) -> wp.vec3:
    if tod > 0.82 or tod < 0.19:
        return wp.vec3(night_r, night_g, night_b)
    phase = wp.cos(float(TWO_PI) * tod)
    day_factor = 0.5 - 0.5 * phase
    sin_phase = wp.sin(float(TWO_PI) * tod)
    sunset_factor = sin_phase * sin_phase * (1.0 - wp.abs(2.0 * day_factor - 1.0))
    sunset_w = sunset_factor * sunset_strength

    r = night_r + day_factor * (day_r - night_r)
    g = night_g + day_factor * (day_g - night_g)
    b = night_b + day_factor * (day_b - night_b)
    r = r + sunset_w * (dawn_r - r)
    g = g + sunset_w * (dawn_g - g)
    b = b + sunset_w * (dawn_b - b)
    return wp.vec3(r, g, b)


@wp.kernel
def apply_weather_sky_for_worlds_kernel(world_indices: wp.array(dtype=wp.int32),
        time_of_day: wp.array(dtype=wp.float32),lighting: DayNightLighting,weather: WeatherView):
    world = world_indices[wp.tid()]
    if world < 0:
        return
    tod = time_of_day[world]
    if tod > 0.82 or tod < 0.19:
        # Force full darkness during deep night.
        lighting.brightness[world] = 0.0
        lighting.ambient[world] = 0.0
    params = current_weather(weather)
    if params.custom_palette == 0:
        return
    sky = _weather_sky_blend(tod,params.day[0],params.day[1],params.day[2],
        params.dawn[0],params.dawn[1],params.dawn[2],params.night[0],params.night[1],params.night[2],params.sunset_strength)
    write_sky_color(lighting,world,sky)


_CLOUD_OVERLAY_MISS_DEPTH = 1.0e9
_CLOUD_BLOB_SCALE = 3


@wp.func
def _cloud_cell_hash(cx: int, cy: int) -> float:
    mixed = wp.int32(cx) * wp.int32(73856093) ^ wp.int32(cy) * wp.int32(19349663)
    rng = wp.rand_init(mixed)
    return wp.randf(rng)


@wp.func
def _smooth_cloud_noise(cx: int, cy: int) -> float:
    scale_f = float(_CLOUD_BLOB_SCALE)
    fx_total = float(cx) / scale_f
    fy_total = float(cy) / scale_f
    bx = int(wp.floor(fx_total))
    by = int(wp.floor(fy_total))
    fx = fx_total - float(bx)
    fy = fy_total - float(by)
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    n00 = _cloud_cell_hash(bx,     by)
    n10 = _cloud_cell_hash(bx + 1, by)
    n01 = _cloud_cell_hash(bx,     by + 1)
    n11 = _cloud_cell_hash(bx + 1, by + 1)
    nx0 = n00 + sx * (n10 - n00)
    nx1 = n01 + sx * (n11 - n01)
    return nx0 + sy * (nx1 - nx0)


@wp.func
def _cell_has_cloud(cx: int, cy: int, density: float) -> int:
    if _smooth_cloud_noise(cx, cy) >= (1.0 - density):
        return 1
    return 0


@wp.kernel
def update_camera_submerged_mask_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    player_pos: wp.array2d(dtype=wp.float32),
    eye_height: float,
    is_drownable: wp.array(dtype=wp.uint8),
    submerged_mask: wp.array(dtype=wp.int32),
) -> None:
    world = wp.tid()
    lx = int(wp.floor(player_pos[world, 0]))
    ly = int(wp.floor(player_pos[world, 1]))
    lz = int(wp.floor(player_pos[world, 2] + eye_height))
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    if lx < 0 or lx >= shape.x or ly < 0 or ly >= shape.y or lz < 0 or lz >= shape.z:
        submerged_mask[world] = 0
        return
    window = window_voxel_view(
        storage.voxels,
        sliding.sliding_enabled,
        sliding.ring_base_px,
        sliding.ring_base_py,
    )
    head_block = get_block_by_window_coords(window, world, grid_coord(lx, ly, lz), shape)
    submerged_mask[world] = int(is_drownable[head_block] != wp.uint8(0))


@wp.kernel
def apply_cloud_overlay_kernel(
    camera: CameraBasis,
    frame: FrameTargets,
    lighting: DayNightLighting,
    submerged_mask: wp.array(dtype=wp.int32),
    sliding: SlidingWindowState,
    render_width: int,
    render_height: int,
    camera_plane_w: float,
    camera_plane_h: float,
    weather: WeatherView,
) -> None:
    world, py, px = wp.tid()
    params = current_weather(weather)
    cloud_density = params.cloud_density
    if cloud_density <= 0.0:
        return
    cloud_shadow_r,cloud_shadow_g,cloud_shadow_b = params.cloud_shadow[0],params.cloud_shadow[1],params.cloud_shadow[2]
    cloud_height,cloud_cell_size = params.cloud_height,params.cloud_cell_size

    if submerged_mask[world] != wp.int32(0):
        return

    depth = frame.depth[world, py, px, 0]
    if depth < _CLOUD_OVERLAY_MISS_DEPTH:
        return

    ndc_x = ((wp.float(px) + 0.5) / wp.float(render_width)) * 2.0 - 1.0
    ndc_y = ((wp.float(py) + 0.5) / wp.float(render_height)) * 2.0 - 1.0
    direction = normalize3(
        ndc_x * camera_plane_w * wp.vec3(camera.right[world, 0], camera.right[world, 1], camera.right[world, 2])
        + ndc_y * camera_plane_h * wp.vec3(camera.up[world, 0], camera.up[world, 1], camera.up[world, 2])
        + wp.vec3(camera.forward[world, 0], camera.forward[world, 1], camera.forward[world, 2])
    )

    if direction[2] < 0.05:
        return

    eye_x = camera.eye[world, 0]
    eye_y = camera.eye[world, 1]
    eye_z = camera.eye[world, 2]
    if eye_z >= cloud_height:
        return

    origin_x = wp.float(sliding.window_origin_x[world])
    origin_y = wp.float(sliding.window_origin_y[world])
    eye_wx = eye_x + origin_x
    eye_wy = eye_y + origin_y

    t = (cloud_height - eye_z) / direction[2]
    hit_x = eye_wx + t * direction[0]
    hit_y = eye_wy + t * direction[1]

    cx = int(wp.floor(hit_x / cloud_cell_size))
    cy = int(wp.floor(hit_y / cloud_cell_size))

    if _cell_has_cloud(cx, cy, cloud_density) == 0:
        return

    bri = lighting.brightness[world]
    out_r = cloud_shadow_r * 255.0 * bri
    out_g = cloud_shadow_g * 255.0 * bri
    out_b = cloud_shadow_b * 255.0 * bri
    frame.rgba[world, py, px, 0] = wp.uint8(wp.min(out_r, 255.0))
    frame.rgba[world, py, px, 1] = wp.uint8(wp.min(out_g, 255.0))
    frame.rgba[world, py, px, 2] = wp.uint8(wp.min(out_b, 255.0))


@wp.kernel
def apply_weather_fog_kernel(
    frame: FrameTargets,
    lighting: DayNightLighting,
    weather: WeatherView,
) -> None:
    world, py, px = wp.tid()
    params = current_weather(weather)
    fog_color_r,fog_color_g,fog_color_b = params.fog_color[0],params.fog_color[1],params.fog_color[2]
    fog_distance = params.fog_distance
    if fog_distance <= 0.0:
        return


    depth = frame.depth[world, py, px, 0]
    fog_amount = wp.min(depth / fog_distance, 1.0)

    bri = lighting.brightness[world]
    target_r = fog_color_r * 255.0 * bri
    target_g = fog_color_g * 255.0 * bri
    target_b = fog_color_b * 255.0 * bri

    current_r = wp.float(frame.rgba[world, py, px, 0])
    current_g = wp.float(frame.rgba[world, py, px, 1])
    current_b = wp.float(frame.rgba[world, py, px, 2])
    out_r = current_r + fog_amount * (target_r - current_r)
    out_g = current_g + fog_amount * (target_g - current_g)
    out_b = current_b + fog_amount * (target_b - current_b)

    frame.rgba[world, py, px, 0] = wp.uint8(wp.min(wp.max(out_r, 0.0), 255.0))
    frame.rgba[world, py, px, 1] = wp.uint8(wp.min(wp.max(out_g, 0.0), 255.0))
    frame.rgba[world, py, px, 2] = wp.uint8(wp.min(wp.max(out_b, 0.0), 255.0))


# Where the current strike landed: its column and the ground block it hit,
# ground_z -1 when it missed. The damage strike writes it; ignition reads it,
# so a bolt burns the ground it struck.
@wp.struct
class LightningStrike:
    column_x: wp.array(dtype=wp.int32)
    column_y: wp.array(dtype=wp.int32)
    ground_z: wp.array(dtype=wp.int32)


_LIGHTNING_TIME_QUANTUM = 1_000_000.0
_LIGHTNING_FLASH_STRENGTH = 0.7
_LIGHTNING_BURST_START = 8
_LIGHTNING_BURST_FLASH_AT_A = 8
_LIGHTNING_BURST_FLASH_AT_B = 5
_LIGHTNING_BURST_FLASH_AT_C = 1


@wp.kernel
def update_lightning_state_kernel(
    time_of_day: wp.array(dtype=wp.float32),
    burst_counter: wp.array(dtype=wp.int32),
    flash_active: wp.array(dtype=wp.int32),
    weather: WeatherView,
) -> None:
    world = wp.tid()
    lightning_intensity = current_weather(weather).lightning_intensity
    if lightning_intensity <= 0.0:
        burst_counter[world] = 0
        flash_active[world] = 0
        return

    counter = burst_counter[world]
    flash = wp.int32(0)
    if counter > 0:
        if counter == _LIGHTNING_BURST_FLASH_AT_A:
            flash = wp.int32(1)
        elif counter == _LIGHTNING_BURST_FLASH_AT_B:
            flash = wp.int32(1)
        elif counter == _LIGHTNING_BURST_FLASH_AT_C:
            flash = wp.int32(1)
        burst_counter[world] = counter - wp.int32(1)
    else:
        frame_idx = wp.int32(time_of_day[world] * _LIGHTNING_TIME_QUANTUM)
        seed = wp.int32(world) * wp.int32(2654435761) ^ frame_idx
        rng = wp.rand_init(seed)
        if wp.randf(rng) < lightning_intensity:
            burst_counter[world] = wp.int32(_LIGHTNING_BURST_START)
    flash_active[world] = flash


# A strike picks a random column within range_h of the player, starts
# range_v_half above the player and falls until it meets the first non-air
# block within range_v. It damages everything within strike_radius of that
# ground point and misses entirely when the column is empty or outside the
# window, so a player on open ground can be hit but one underground cannot.
@wp.kernel
def tick_globo_lightning_damage_kernel(
    storage: WorldStorage,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    player: PlayerState,
    mobs: MobStorage,
    max_mobs: int,
    burst_counter: wp.array(dtype=wp.int32),
    strike_damage: float,
    strike_radius: float,
    range_h: float,
    range_v_half: float,
    sea_level_z: float,
    skip_below_depth: float,
    step_count_arr: wp.array(dtype=wp.int32),
    corpse_duration_seconds: float,
    strike: LightningStrike,
) -> None:
    world = wp.tid()
    if burst_counter[world] != _LIGHTNING_BURST_FLASH_AT_A:
        return
    strike.ground_z[world] = -1
    pz = player.pos[world, 2]
    if pz < sea_level_z - skip_below_depth:
        return
    step_count = step_count_arr[world]
    seed = (
        wp.uint32(world) * wp.uint32(2654435761)
        + wp.uint32(step_count) * wp.uint32(19349663)
        + wp.uint32(2166136261)
    )
    rng = wp.rand_init(int(seed))
    half_h = range_h * 0.5
    column_x = int(wp.floor(player.pos[world, 0] - half_h + wp.randf(rng) * range_h))
    column_y = int(wp.floor(player.pos[world, 1] - half_h + wp.randf(rng) * range_h))
    if column_x < 0 or column_x >= geometry.window_x or column_y < 0 or column_y >= geometry.window_y:
        return
    window = window_voxel_view(storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py)
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    top_z = wp.min(int(wp.floor(pz + range_v_half)), geometry.window_z - 1)
    bottom_z = wp.max(int(wp.floor(pz - range_v_half)), 0)
    ground_z = int(-1)
    z = top_z
    while z >= bottom_z and ground_z < 0:
        if get_block_by_window_coords(window, world, grid_coord(column_x, column_y, z), shape) != BLOCK_AIR:
            ground_z = z
        z -= 1
    if ground_z < 0:
        return
    strike.column_x[world] = column_x
    strike.column_y[world] = column_y
    strike.ground_z[world] = ground_z
    sx = float(column_x) + 0.5
    sy = float(column_y) + 0.5
    sz = float(ground_z + 1)
    r_sq = strike_radius * strike_radius
    dxp = sx - player.pos[world, 0]
    dyp = sy - player.pos[world, 1]
    dzp = sz - player.pos[world, 2]
    if dxp * dxp + dyp * dyp + dzp * dzp <= r_sq:
        new_hp = player.health[world] - strike_damage
        if new_hp < 0.0:
            new_hp = 0.0
        player.health[world] = new_hp
    for m in range(max_mobs):
        if mobs.alive[world, m] == 0:
            continue
        if mobs.ai_state[world, m] == MOB_AI_DEAD:
            continue
        mdx = sx - mobs.pos[world, m, 0]
        mdy = sy - mobs.pos[world, m, 1]
        mdz = sz - mobs.pos[world, m, 2]
        if mdx * mdx + mdy * mdy + mdz * mdz <= r_sq:
            new_mob_hp = mobs.hp[world, m] - strike_damage
            if new_mob_hp <= 0.0:
                mobs.hp[world, m] = 0.0
                mobs.ai_state[world, m] = MOB_AI_DEAD
                mobs.ai_timer[world, m] = corpse_duration_seconds
            else:
                mobs.hp[world, m] = new_mob_hp


@wp.kernel
def apply_weather_lightning_kernel(
    frame: FrameTargets,
    flash_active: wp.array(dtype=wp.int32),
) -> None:
    world, py, px = wp.tid()
    if flash_active[world] == wp.int32(0):
        return

    cur_r = wp.float(frame.rgba[world, py, px, 0])
    cur_g = wp.float(frame.rgba[world, py, px, 1])
    cur_b = wp.float(frame.rgba[world, py, px, 2])
    out_r = cur_r + _LIGHTNING_FLASH_STRENGTH * (255.0 - cur_r)
    out_g = cur_g + _LIGHTNING_FLASH_STRENGTH * (255.0 - cur_g)
    out_b = cur_b + _LIGHTNING_FLASH_STRENGTH * (255.0 - cur_b)
    frame.rgba[world, py, px, 0] = wp.uint8(wp.min(wp.max(out_r, 0.0), 255.0))
    frame.rgba[world, py, px, 1] = wp.uint8(wp.min(wp.max(out_g, 0.0), 255.0))
    frame.rgba[world, py, px, 2] = wp.uint8(wp.min(wp.max(out_b, 0.0), 255.0))


MAX_WEATHER_PARTICLES = 256
PARTICLE_TEX_SIZE = 16
_PARTICLE_HALF = PARTICLE_TEX_SIZE // 2
_PARTICLE_VOLUME_HALF_XY = 16.0
_PARTICLE_VOLUME_HEIGHT = 24.0


@wp.kernel
def apply_weather_particles_kernel(
    camera: CameraBasis,
    frame: FrameTargets,
    lighting: DayNightLighting,
    time_of_day: wp.array(dtype=wp.float32),
    particle_atlas: wp.array4d(dtype=wp.uint8),
    num_atlas_frames: int,
    render_width: int,
    render_height: int,
    camera_plane_w: float,
    camera_plane_h: float,
    day_length_seconds: float,
    weather: WeatherView,
    particle_kind: int,
    fall_speed: float,
    hash_salt: int,
) -> None:
    world, slot = wp.tid()
    params = current_weather(weather)
    particle_density = params.snow_density
    if particle_kind == 1:
        particle_density = params.rain_density
    elif particle_kind == 2:
        particle_density = params.dust_density


    active_slots = int(particle_density * float(MAX_WEATHER_PARTICLES) + 0.5)
    if slot >= active_slots:
        return

    t = time_of_day[world] * day_length_seconds

    seed = wp.int32(world) * wp.int32(73856093) ^ wp.int32(slot) * wp.int32(19349663) ^ wp.int32(hash_salt)
    rng = wp.rand_init(seed)
    x_off = (wp.randf(rng) - 0.5) * 2.0 * _PARTICLE_VOLUME_HALF_XY
    y_off = (wp.randf(rng) - 0.5) * 2.0 * _PARTICLE_VOLUME_HALF_XY
    z_seed = wp.randf(rng) * _PARTICLE_VOLUME_HEIGHT
    tex_idx = int(wp.randf(rng) * float(num_atlas_frames))
    if tex_idx >= num_atlas_frames:
        tex_idx = num_atlas_frames - 1

    z_raw = z_seed - t * fall_speed
    z_wrapped = z_raw - _PARTICLE_VOLUME_HEIGHT * wp.floor(z_raw / _PARTICLE_VOLUME_HEIGHT)
    z_off = z_wrapped - (_PARTICLE_VOLUME_HEIGHT * 0.5)

    right = wp.vec3(camera.right[world, 0], camera.right[world, 1], camera.right[world, 2])
    up = wp.vec3(camera.up[world, 0], camera.up[world, 1], camera.up[world, 2])
    fwd = wp.vec3(camera.forward[world, 0], camera.forward[world, 1], camera.forward[world, 2])
    to_p = wp.vec3(x_off, y_off, z_off)

    depth = wp.dot(to_p, fwd)
    if depth < 0.5:
        return

    x_view = wp.dot(to_p, right)
    y_view = wp.dot(to_p, up)

    ndc_x = x_view / (depth * camera_plane_w)
    ndc_y = y_view / (depth * camera_plane_h)
    margin = float(_PARTICLE_HALF) / float(render_width) * 2.0
    if ndc_x < -1.0 - margin or ndc_x > 1.0 + margin:
        return
    if ndc_y < -1.0 - margin or ndc_y > 1.0 + margin:
        return

    sx_center = int((ndc_x * 0.5 + 0.5) * float(render_width))
    sy_center = int((ndc_y * 0.5 + 0.5) * float(render_height))

    bri = lighting.brightness[world]
    for v in range(PARTICLE_TEX_SIZE):
        py = sy_center + v - _PARTICLE_HALF
        if py < 0 or py >= render_height:
            continue
        for u in range(PARTICLE_TEX_SIZE):
            px = sx_center + u - _PARTICLE_HALF
            if px < 0 or px >= render_width:
                continue
            # Check small L1-cached sprite alpha before touching global depth.
            alpha = particle_atlas[tex_idx, v, u, 3]
            if int(alpha) < 128:
                continue
            if frame.depth[world, py, px, 0] < depth:
                continue
            tex_r = float(particle_atlas[tex_idx, v, u, 0]) * bri
            tex_g = float(particle_atlas[tex_idx, v, u, 1]) * bri
            tex_b = float(particle_atlas[tex_idx, v, u, 2]) * bri
            frame.rgba[world, py, px, 0] = wp.uint8(wp.min(tex_r, 255.0))
            frame.rgba[world, py, px, 1] = wp.uint8(wp.min(tex_g, 255.0))
            frame.rgba[world, py, px, 2] = wp.uint8(wp.min(tex_b, 255.0))


__all__ = [
    "MAX_WEATHER_PARTICLES",
    "PARTICLE_TEX_SIZE",
    "apply_cloud_overlay_kernel",
    "apply_weather_fog_kernel",
    "apply_weather_lightning_kernel",
    "apply_weather_particles_kernel",
    "apply_weather_sky_for_worlds_kernel",
    "tick_globo_lightning_damage_kernel",
    "update_camera_submerged_mask_kernel",
    "update_lightning_state_kernel",
]
