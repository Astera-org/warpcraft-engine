from __future__ import annotations

# Shared dropped-item spawning, motion and presentation. Item storage belongs
# to the environment; simulation advances lifetime/gravity, while rendering
# projects shadows and icon billboards without advancing that state.

import warp as wp

from .kernel_components import (CameraBasis, FrameTargets, WorldStorage, BlockRules,
                                SlidingWindowState, WorldLayout, PlayerState)
from .render_kernels import (
    DayNightLighting,
    LIGHTING_MODE_UNLIT,
    compute_camera_ray_direction,
    write_opaque_pixel,
)
from .item_storage import DroppedItemWarpView
from .window_page_ring import page_ring_local_xy_to_physical_xy_wp, WINDOW_PAGE_SIZE_XY


_EPS = float(1.0e-7)

# Visual geometry of the rendered item — baked into kernels at compile time.
_ITEM_HOVER_HEIGHT:        float = 0.30   # gap between block surface and item bottom
_ITEM_BILLBOARD_HALF_SIZE: float = 0.225  # half side-length of the billboard quad
_ITEM_SHADOW_RADIUS:       float = 0.40   # horizontal radius of the blob shadow
_ITEM_SHADOW_DARKNESS:     float = 0.45   # max darkening factor (0..1)

# Item gravity — baked in at compile time; same constant for all worlds.
_PHYSICS_DT:          float = 1.0 / 60.0  # seconds per simulation tick
_ITEM_GRAVITY:        float = 20.0         # blocks/s² downward acceleration
_ITEM_MAX_FALL_SPEED: float = 20.0         # terminal velocity blocks/s

# Arc simulation constants — baked into the kernel at compile time.
_MERGE_RADIUS_SQ = float(1.5)   # horizontal merge radius squared (~1.2 blocks)
_MERGE_DZ_MAX    = float(1.0)   # max vertical distance to still merge

_ARC_THROW_SPEED  = float(7.0)   # horizontal blocks/s
_ARC_UPKICK       = float(2.0)   # initial upward blocks/s
_ARC_GRAVITY      = float(14.0)  # downward acceleration blocks/s²
_ARC_DT           = float(0.05)  # Euler step size in seconds
_ARC_STEPS        = int(60)      # max steps
_ARC_START_OFFSET = float(1.1)   # launch height above foot level — must exceed max slab height (1.0)
_ARC_SCAN_DEPTH   = int(32)      # max blocks to scan downward when finding surface


@wp.func
def _sample_voxel(
    voxels:       wp.array4d(dtype=wp.uint8),
    world:        int,
    local_x:      int,
    local_y:      int,
    local_z:      int,
    ring_base_px: int,
    ring_base_py: int,
    window_nx:    int,
    window_ny:    int,
    window_nz:    int,
) -> int:
    if local_x < 0 or local_x >= window_nx:
        return 0
    if local_y < 0 or local_y >= window_ny:
        return 0
    if local_z < 0 or local_z >= window_nz:
        return 0
    phys = page_ring_local_xy_to_physical_xy_wp(
        local_x, local_y,
        ring_base_px, ring_base_py,
        voxels.shape[1], voxels.shape[2],
        WINDOW_PAGE_SIZE_XY,
    )
    return int(voxels[world, phys[0], phys[1], local_z])


@wp.func
def spawn_item(
    world:      int,
    block_id:   int,
    stack_size: int,
    pos_x:      float,
    pos_y:      float,
    pos_z:      float,       # top surface Z of the block; hover offset added internally
    items:      DroppedItemWarpView,
    step_count: wp.array(dtype=wp.int32),
) -> None:
    iz    = pos_z + _ITEM_HOVER_HEIGHT
    count = items.count[world]
    live  = wp.min(count, items.max_count)

    slot = count % items.max_count
    items.block_id[world, slot]    = block_id
    items.pos_x[world, slot]       = pos_x
    items.pos_y[world, slot]       = pos_y
    items.pos_z[world, slot]       = iz
    items.vel_z[world, slot]       = 0.0
    items.stack_count[world, slot] = stack_size
    items.spawn_step[world, slot]  = step_count[world]
    items.count[world]             = count + 1

    # Merge every earlier same-block item within reach into the new one. Its
    # own slot is skipped, not the end of the scan: once the ring has wrapped,
    # the new item can sit in slot 0, and stopping there merged nothing.
    for i in range(live):
        if i == slot:
            continue
        if items.block_id[world, i] != block_id:
            continue
        dx = pos_x - items.pos_x[world, i]
        dy = pos_y - items.pos_y[world, i]
        dz = iz    - items.pos_z[world, i]
        if dx * dx + dy * dy < _MERGE_RADIUS_SQ and wp.abs(dz) < _MERGE_DZ_MAX:
            items.stack_count[world, slot] = items.stack_count[world, slot] + items.stack_count[world, i]
            items.block_id[world, i]       = 0


@wp.kernel
def step_item_physics_kernel(
    items:           DroppedItemWarpView,
    window_origin_x: wp.array(dtype=wp.int32),
    window_origin_y: wp.array(dtype=wp.int32),
    window_origin_z: int,
    voxels:          wp.array4d(dtype=wp.uint8),
    ring_base_px:    wp.array(dtype=wp.int32),
    ring_base_py:    wp.array(dtype=wp.int32),
    window_nx:       int,
    window_ny:       int,
    window_nz:       int,
    aabb_max:        wp.array2d(dtype=wp.float32),
    collision_solid: wp.array(dtype=wp.uint8),
) -> None:
    world, i = wp.tid()
    if items.block_id[world, i] == 0:
        return

    ox  = wp.float(window_origin_x[world])
    oy  = wp.float(window_origin_y[world])
    oz  = wp.float(window_origin_z)
    rbx = ring_base_px[world]
    rby = ring_base_py[world]

    local_x      = int(wp.floor(items.pos_x[world, i] - ox))
    local_y      = int(wp.floor(items.pos_y[world, i] - oy))
    foot_z_local = items.pos_z[world, i] - _ITEM_HOVER_HEIGHT - oz
    # An item the window has slid away from has no terrain to read: reads there
    # return air, so it used to fall out of the window and be deleted. It keeps
    # its place until the window returns.
    if local_x < 0 or local_x >= window_nx or local_y < 0 or local_y >= window_ny:
        return

    new_vel  = items.vel_z[world, i] - _ITEM_GRAVITY * _PHYSICS_DT
    new_vel  = wp.max(new_vel, -_ITEM_MAX_FALL_SPEED)
    new_foot = foot_z_local + new_vel * _PHYSICS_DT

    if new_foot < 0.0:
        items.block_id[world, i] = 0
        items.vel_z[world, i]    = 0.0
        return

    floor_z = int(wp.floor(new_foot - 0.01))
    blk     = _sample_voxel(voxels, world, local_x, local_y, floor_z,
                            rbx, rby, window_nx, window_ny, window_nz)

    if blk != 0 and collision_solid[blk] != wp.uint8(0):
        surface_top          = wp.float(floor_z) + aabb_max[blk, 2]
        items.pos_z[world, i] = surface_top + oz + _ITEM_HOVER_HEIGHT
        items.vel_z[world, i] = 0.0
    else:
        items.pos_z[world, i] = new_foot + oz + _ITEM_HOVER_HEIGHT
        items.vel_z[world, i] = new_vel


@wp.func
def throw_and_land_item(
    world: int, block_id: int, items: DroppedItemWarpView,
    storage: WorldStorage, materials: BlockRules, sliding: SlidingWindowState,
    geometry: WorldLayout, player: PlayerState,
) -> None:
    # Derive the throw from live pose, never from a render-populated camera.
    ox = wp.float(sliding.window_origin_x[world])
    oy = wp.float(sliding.window_origin_y[world])
    oz = wp.float(geometry.window_origin_z)
    rbx = sliding.ring_base_px[world]
    rby = sliding.ring_base_py[world]
    yaw = player.yaw[world]
    pitch = player.pitch[world]
    dir_x = wp.sin(yaw) * wp.cos(pitch)
    dir_y = wp.cos(yaw) * wp.cos(pitch)
    dir_z = wp.sin(pitch)
    foot_x = player.pos[world, 0]
    foot_y = player.pos[world, 1]
    foot_z = player.pos[world, 2]

    px    = foot_x
    py    = foot_y
    pz    = foot_z + _ARC_START_OFFSET
    vel_z = dir_z * _ARC_THROW_SPEED + _ARC_UPKICK

    found  = int(0)
    land_x = float(0.0)
    land_y = float(0.0)
    land_z = float(0.0)

    for i in range(_ARC_STEPS):
        if found != 0:
            break

        prev_px = px
        prev_py = py
        prev_pz = pz

        px    = px + dir_x * _ARC_THROW_SPEED * _ARC_DT
        py    = py + dir_y * _ARC_THROW_SPEED * _ARC_DT
        pz    = pz + vel_z * _ARC_DT
        vel_z = vel_z - _ARC_GRAVITY * _ARC_DT

        ix = int(wp.floor(px))
        iy = int(wp.floor(py))

        blk = _sample_voxel(storage.voxels, world, ix, iy, int(wp.floor(pz)),
                            rbx, rby, geometry.window_x, geometry.window_y, geometry.window_z)
        hit = (blk != 0 and materials.collision_solid[blk] != wp.uint8(0)) or pz < float(0.0)

        if hit:
            ix_s  = int(wp.floor(prev_px))
            iy_s  = int(wp.floor(prev_py))
            iz_s  = int(wp.floor(prev_pz))

            for k in range(_ARC_SCAN_DEPTH):
                k_iz = iz_s - k
                if k_iz < 0:
                    break
                blk_k = _sample_voxel(storage.voxels, world, ix_s, iy_s, k_iz,
                                      rbx, rby, geometry.window_x, geometry.window_y, geometry.window_z)
                if blk_k != 0 and materials.collision_solid[blk_k] != wp.uint8(0):
                    land_x = prev_px + ox
                    land_y = prev_py + oy
                    land_z = wp.float(k_iz) + oz + materials.aabb_max[blk_k, 2]
                    found  = int(1)
                    break

            if found == 0:
                found = int(2)

    if found != 1:
        return

    spawn_item(
        world, block_id, 1, land_x, land_y, land_z,
        items, player.step_count,
    )




@wp.kernel
def render_item_shadows_kernel(
    items:           DroppedItemWarpView,
    window_origin_x: wp.array(dtype=wp.int32),
    window_origin_y: wp.array(dtype=wp.int32),
    window_origin_z: int,
    camera:          CameraBasis,
    frame:           FrameTargets,
    render_width:    int,
    render_height:   int,
    camera_plane_w:  float,
    camera_plane_h:  float,
) -> None:
    world, py, px = wp.tid()

    count = items.count[world]
    if count == 0:
        return
    live = wp.min(count, items.max_count)

    depth = wp.float(frame.depth[world, py, px, 0])
    if depth > 1.0e9:
        return  # sky pixel

    eye = wp.vec3(camera.eye[world, 0], camera.eye[world, 1], camera.eye[world, 2])
    direction = compute_camera_ray_direction(
        camera, world, py, px,
        render_width, render_height,
        camera_plane_w, camera_plane_h,
    )
    hit = eye + direction * depth

    ox = wp.float(window_origin_x[world])
    oy = wp.float(window_origin_y[world])
    oz = wp.float(window_origin_z)

    world_hx = hit[0] + ox
    world_hy = hit[1] + oy
    world_hz = hit[2] + oz

    total_shadow = float(0.0)
    r_sq = float(_ITEM_SHADOW_RADIUS) * float(_ITEM_SHADOW_RADIUS)

    for i in range(items.max_count):
        if i >= live:
            break
        if items.block_id[world, i] == 0:
            continue
        ix = items.pos_x[world, i]
        iy = items.pos_y[world, i]
        iz = items.pos_z[world, i]

        # Floor under this item in world-space Z (bottom of item AABB).
        floor_z = iz - _ITEM_HOVER_HEIGHT

        # Accept only pixels at approximately floor level.
        dz = world_hz - floor_z
        if dz < -0.15 or dz > 0.15:
            continue

        # Horizontal distance to item center.
        dx = world_hx - ix
        dy = world_hy - iy
        dist_sq = dx * dx + dy * dy
        if dist_sq >= r_sq:
            continue

        # Smooth quadratic falloff: 1 at center, 0 at _ITEM_SHADOW_RADIUS.
        t = 1.0 - dist_sq / r_sq
        total_shadow = total_shadow + t * t

    if total_shadow <= 0.0:
        return

    darkness = wp.min(total_shadow, 1.0) * float(_ITEM_SHADOW_DARKNESS)
    scale = 1.0 - darkness
    r = wp.float(frame.rgba[world, py, px, 0]) * scale
    g = wp.float(frame.rgba[world, py, px, 1]) * scale
    b = wp.float(frame.rgba[world, py, px, 2]) * scale
    frame.rgba[world, py, px, 0] = wp.uint8(wp.max(r, 0.0))
    frame.rgba[world, py, px, 1] = wp.uint8(wp.max(g, 0.0))
    frame.rgba[world, py, px, 2] = wp.uint8(wp.max(b, 0.0))


@wp.kernel
def render_dropped_items_kernel(
    items:               DroppedItemWarpView,
    window_origin_x:     wp.array(dtype=wp.int32),          # [num_worlds]
    window_origin_y:     wp.array(dtype=wp.int32),
    window_origin_z:     int,
    camera:              CameraBasis,
    frame:               FrameTargets,
    item_icon_atlas:     wp.Texture2D,                      # [256*icon_size, icon_size, 4]
    num_icon_entries:    int,                               # = 256 (FACE_COLOR_TABLE_SIZE)
    render_width:        int,
    render_height:       int,
    camera_plane_w:      float,
    camera_plane_h:      float,
    lighting:     DayNightLighting,
    step_count:   wp.array(dtype=wp.int32),   # [num_worlds] ticks this episode
    bob_amplitude: float,                     # 0.06 normally; 0.0 disables bobbing
    lighting_mode: int,
) -> None:
    # Billboard rendering: each dropped item is a camera-facing square quad
    # textured with its pre-baked isometric icon.  The billboard plane's normal
    # is camera.forward, so the quad always faces the viewer exactly.
    world, py, px = wp.tid()

    count = items.count[world]
    if count == 0:
        return
    live = wp.min(count, items.max_count)

    eye = wp.vec3(
        camera.eye[world, 0],
        camera.eye[world, 1],
        camera.eye[world, 2],
    )
    direction = compute_camera_ray_direction(
        camera, world, py, px,
        render_width, render_height,
        camera_plane_w, camera_plane_h,
    )

    # Camera frame vectors for projecting hit points onto the billboard.
    nx = camera.forward[world, 0]
    ny = camera.forward[world, 1]
    nz = camera.forward[world, 2]
    rx = camera.right[world, 0]
    ry = camera.right[world, 1]
    rz = camera.right[world, 2]
    ux = camera.up[world, 0]
    uy = camera.up[world, 1]
    uz = camera.up[world, 2]

    # Offset: world-space → window-local.
    ox = wp.float(window_origin_x[world])
    oy = wp.float(window_origin_y[world])
    oz = wp.float(window_origin_z)

    best_dist    = wp.float(frame.depth[world, py, px, 0])
    best_color_r = float(0.0)
    best_color_g = float(0.0)
    best_color_b = float(0.0)
    did_hit      = int(0)

    for i in range(items.max_count):
        if i >= live:
            break
        if items.block_id[world, i] == 0:
            continue

        # Billboard center in window-local space.  item_pos_z is the bottom of
        # the item (hover height); _ITEM_BILLBOARD_HALF_SIZE shifts up to mid-height.
        # Each slot gets a different phase so items don't all bob in sync.
        bob_z = wp.sin(wp.float(step_count[world]) * 0.05 + wp.float(i) * 1.3) * bob_amplitude
        cx = items.pos_x[world, i] - ox
        cy = items.pos_y[world, i] - oy
        cz = items.pos_z[world, i] - oz + _ITEM_BILLBOARD_HALF_SIZE + bob_z

        # Ray–plane intersection: plane normal = camera forward.
        denom = direction[0] * nx + direction[1] * ny + direction[2] * nz
        if wp.abs(denom) < _EPS:
            continue

        t = ((cx - eye[0]) * nx + (cy - eye[1]) * ny + (cz - eye[2]) * nz) / denom
        if t <= 0.0 or t >= best_dist:
            continue

        # Hit point relative to billboard center.
        hx = eye[0] + direction[0] * t - cx
        hy = eye[1] + direction[1] * t - cy
        hz = eye[2] + direction[2] * t - cz

        # Project onto the camera right/up axes to get billboard-local coords.
        local_r = hx * rx + hy * ry + hz * rz
        local_u = hx * ux + hy * uy + hz * uz

        if wp.abs(local_r) > _ITEM_BILLBOARD_HALF_SIZE or wp.abs(local_u) > _ITEM_BILLBOARD_HALF_SIZE:
            continue

        # UV coords in [0, 1].  camera.up points screen-downward (–Z in world),
        # so local_u < 0 means above-center → top of icon → uv_v = 0.
        uv_u = (local_r / _ITEM_BILLBOARD_HALF_SIZE + 1.0) * 0.5
        uv_v = (1.0 + local_u / _ITEM_BILLBOARD_HALF_SIZE) * 0.5

        # Sample the isometric icon atlas.  Atlas layout: block_id selects the
        # vertical band, exactly like the main texture atlas.
        block_id  = wp.min(items.block_id[world, i], num_icon_entries - 1)
        atlas_v   = (wp.float(block_id) + uv_v) / wp.float(num_icon_entries)
        color4    = wp.texture_sample(item_icon_atlas, wp.vec2f(uv_u, atlas_v), dtype=wp.vec4f)

        # Alpha test: skip transparent regions outside the cube outline.
        if color4[3] < 0.5:
            continue

        best_dist    = t
        best_color_r = color4[0]
        best_color_g = color4[1]
        best_color_b = color4[2]
        did_hit      = int(1)

    if did_hit == 0:
        return

    frame.depth[world, py, px, 0] = wp.float32(best_dist)

    # Unlit items keep the icon albedo. Lit items use the same day/night
    # formula as a top-facing voxel surface.
    if lighting_mode == LIGHTING_MODE_UNLIT:
        write_opaque_pixel(frame.rgba, world, py, px, wp.vec3(best_color_r, best_color_g, best_color_b))
    else:
        brt = lighting.brightness[world]
        amb = lighting.ambient[world]
        tr  = lighting.tint_r[world]
        tg  = lighting.tint_g[world]
        tb  = lighting.tint_b[world]
        scale = brt + amb
        lit_r = wp.min(best_color_r * scale * tr, 1.0)
        lit_g = wp.min(best_color_g * scale * tg, 1.0)
        lit_b = wp.min(best_color_b * scale * tb, 1.0)
        write_opaque_pixel(frame.rgba, world, py, px, wp.vec3(lit_r, lit_g, lit_b))


# Globo's pickup collision and loot-slot rules live in
# warpcraft/env/globo/item_pickup_kernels.py. This module supplies shared item
# spawning, motion and rendering over that same dropped-item storage.


# `step_count` is the env's [N] int32 step counter and `materials` its
# BlockRules packet; the env passes the packets it already holds.
def step_dropped_items(env, step_count, materials) -> None:
    # Item age and gravity are simulation state, independent of rendering.
    import warp as wp
    from .item_storage import despawn_items_kernel

    items    = env._dropped_items
    items_wp = env._dropped_items.wp
    origin_x = env.bindings.sliding.window_origin_x
    origin_y = env.bindings.sliding.window_origin_y

    wp.launch(
        despawn_items_kernel,
        dim=(env.num_worlds, items.max_count),
        inputs=[items_wp, step_count, items.despawn_steps],
        device=env.device,
    )

    wp.launch(
        step_item_physics_kernel,
        dim=(env.num_worlds, items.max_count),
        inputs=[
            items_wp, origin_x, origin_y, int(env.window_origin_z),
            env.bindings.world.voxels,
            env.bindings.sliding.ring_base_px,
            env.bindings.sliding.ring_base_py,
            env.window_x, env.window_y, env.window_z,
            materials.aabb_max,
            materials.collision_solid,
        ],
        device=env.device,
    )



# `camera` and `frame` are the env's CameraBasis and FrameTargets packets;
# `step_count` drives the bobbing animation.
def apply_dropped_items_overlay(env, camera, frame, step_count) -> None:
    # Presentation reads the item state advanced by step_dropped_items.
    from .render_pipeline import get_day_night_lighting
    items = env._dropped_items
    items_wp = items.wp
    origin_x = env.bindings.sliding.window_origin_x
    origin_y = env.bindings.sliding.window_origin_y

    visual = items.visual_effects

    # Shadow pass before items so they don't shadow themselves.
    if visual:
        wp.launch(
            render_item_shadows_kernel,
            dim=(env.num_worlds, env.render_height, env.render_width),
            inputs=[
                items_wp, origin_x, origin_y, int(env.window_origin_z),
                camera, frame,
                env.render_width, env.render_height,
                env.camera_plane_w, env.camera_plane_h,
            ],
            device=env.device,
            block_dim=256,
        )

    wp.launch(
        render_dropped_items_kernel,
        dim=(env.num_worlds, env.render_height, env.render_width),
        inputs=[
            items_wp, origin_x, origin_y, int(env.window_origin_z),
            camera, frame,
            items.icon_atlas, items.icon_num_entries,
            env.render_width, env.render_height,
            env.camera_plane_w, env.camera_plane_h,
            get_day_night_lighting(env),
            step_count,
            0.06 if visual else 0.0,
            int(env.lighting_mode),
        ],
        device=env.device,
        block_dim=256,
    )


__all__ = [
    "spawn_item",
    "step_item_physics_kernel",
    "apply_dropped_items_overlay",
    "render_dropped_items_kernel",
    "render_item_shadows_kernel",
    "throw_and_land_item",
]
