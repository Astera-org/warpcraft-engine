from __future__ import annotations

import warp as wp

from warpcraft.engine.kernel_components import CameraBasis, FrameTargets
from warpcraft.engine.render_kernels import (
    MISS_DEPTH,
    SKY_DAY_R, SKY_DAY_G, SKY_DAY_B,
    SKY_NIGHT_R, SKY_NIGHT_G, SKY_NIGHT_B,
    SKY_SUNSET_R, SKY_SUNSET_G, SKY_SUNSET_B,
    compute_camera_ray_direction,
    linear_to_srgb_channel,
)

_TWO_PI = 6.283185307179586

_HAZE_TOP = 0.34
_HAZE_LIGHTEN = 0.50
_HAZE_SUNSET = 0.80

_SUN_CORE_COS = 0.99756   # cos(4.0deg)
_SUN_GLOW_COS = 0.98480   # cos(10.0deg)


@wp.func
def _smoothstep01(edge0: float, edge1: float, x: float) -> float:
    t = wp.clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@wp.kernel
def apply_diamond_sky_kernel(
    world_indices: wp.array(dtype=wp.int32),
    camera: CameraBasis,
    frame: FrameTargets,
    time_of_day: wp.array(dtype=wp.float32),
    render_width: int,
    render_height: int,
    camera_plane_w: float,
    camera_plane_h: float,
) -> None:
    world_slot, py, px = wp.tid()
    world = int(world_indices[world_slot])
    if world < 0:
        return

    if frame.depth[world, py, px, 0] != wp.float32(MISS_DEPTH):
        return

    direction = compute_camera_ray_direction(
        camera, world, py, px, render_width, render_height, camera_plane_w, camera_plane_h
    )
    elevation = direction[2]  # Z-up: vertical component of the ray
    tod = time_of_day[world]

    phase = wp.cos(_TWO_PI * tod)
    day_factor = 0.5 - 0.5 * phase
    sin_phase = wp.sin(_TWO_PI * tod)
    sunset_factor = sin_phase * sin_phase * (1.0 - wp.abs(2.0 * day_factor - 1.0))

    upper_r = SKY_NIGHT_R + day_factor * (SKY_DAY_R - SKY_NIGHT_R)
    upper_g = SKY_NIGHT_G + day_factor * (SKY_DAY_G - SKY_NIGHT_G)
    upper_b = SKY_NIGHT_B + day_factor * (SKY_DAY_B - SKY_NIGHT_B)

    lighten = _HAZE_LIGHTEN * day_factor
    haze_r = upper_r + (1.0 - upper_r) * lighten
    haze_g = upper_g + (1.0 - upper_g) * lighten
    haze_b = upper_b + (1.0 - upper_b) * lighten
    haze_r = haze_r + sunset_factor * (SKY_SUNSET_R - haze_r) * _HAZE_SUNSET
    haze_g = haze_g + sunset_factor * (SKY_SUNSET_G - haze_g) * _HAZE_SUNSET
    haze_b = haze_b + sunset_factor * (SKY_SUNSET_B - haze_b) * _HAZE_SUNSET

    haze_t = 1.0 - _smoothstep01(0.0, _HAZE_TOP, wp.max(elevation, 0.0))
    r = upper_r + haze_t * (haze_r - upper_r)
    g = upper_g + haze_t * (haze_g - upper_g)
    b = upper_b + haze_t * (haze_b - upper_b)

    phi = _TWO_PI * (tod - 0.25)
    sun_z = wp.sin(phi)
    if sun_z > 0.0:
        sun_dir = wp.vec3(wp.cos(phi), 0.0, sun_z)
        cos_ang = wp.dot(direction, sun_dir)
        if cos_ang > _SUN_GLOW_COS:
            glow = _smoothstep01(_SUN_GLOW_COS, _SUN_CORE_COS, cos_ang)
            r = r + glow * (1.0 - r)
            g = g + glow * (1.0 - g)
            b = b + glow * (1.0 - b)
            if cos_ang > _SUN_CORE_COS:
                r = 1.0
                g = 1.0
                b = 1.0

    frame.rgba[world, py, px, 0] = wp.uint8(wp.clamp(linear_to_srgb_channel(r), 0.0, 1.0) * 255.0)
    frame.rgba[world, py, px, 1] = wp.uint8(wp.clamp(linear_to_srgb_channel(g), 0.0, 1.0) * 255.0)
    frame.rgba[world, py, px, 2] = wp.uint8(wp.clamp(linear_to_srgb_channel(b), 0.0, 1.0) * 255.0)
