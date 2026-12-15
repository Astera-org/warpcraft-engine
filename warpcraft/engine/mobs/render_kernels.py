from __future__ import annotations

# GPU mob render kernels for WarpCraft environments.
#
# Mobs are dynamic entities stored in `MobStorage` rather than in the voxel
# grid.  Rendering uses a tile cull pass followed by a dense per-pixel mesh
# overlay pass on top of the regular voxel raycaster output.
#
# Tile lists must not depend on GPU thread order. The cull pass therefore
# records, per world, one visible bit per mob slot (plus one summary bit per
# non-empty 32-slot word) and each visible mob's tile rectangle; the bits come
# out the same in any order. A compaction pass then walks every tile's world's
# visible mobs in ascending slot order and lists those whose rectangle covers
# the tile, keeping the lowest slots when a tile overflows. The overlay keeps
# the first strictly nearer hit, so two mobs at exactly the same distance
# resolve to the lower slot on every run. Memory grows with the mob slots and
# the tiles separately, not with their product.
from dataclasses import dataclass

import warp as wp

from .constants import (
    CULL_MAX_DISTANCE_SQ,
    MAX_MOBS_PER_TILE,
    MOB_SCREEN_RADIUS,
    MOB_TILT_REST_HEIGHT,
    TILE_SIZE,
    VIGNETTE_MAX_ALPHA,
    VIGNETTE_RADIUS_START,
)
from ..constants import MOB_AI_DEAD
from ..kernel_components import CameraBasis, FrameTargets, MobStorage, ProjectileStorage
from ..window_page_ring import WINDOW_PAGE_SIZE_XY, page_ring_local_xy_to_physical_xy_wp
from ..render_kernels import (
    DayNightLighting,
    FILL_LIGHT_DIR_X,
    FILL_LIGHT_DIR_Y,
    FILL_LIGHT_DIR_Z,
    FILL_LIGHT_INTENSITY,
    FILL_LIGHT_RGB_LINEAR_B,
    FILL_LIGHT_RGB_LINEAR_G,
    FILL_LIGHT_RGB_LINEAR_R,
    KEY_LIGHT_DIR_X,
    KEY_LIGHT_DIR_Y,
    KEY_LIGHT_DIR_Z,
    KEY_LIGHT_INTENSITY,
    KEY_LIGHT_RGB_LINEAR_B,
    KEY_LIGHT_RGB_LINEAR_G,
    KEY_LIGHT_RGB_LINEAR_R,
    MAX_LIGHT_LEVEL,
    OPAQUE_ALPHA,
    POINT_LIGHT_ADD_SCALE,
    POINT_LIGHT_TINT_B,
    POINT_LIGHT_TINT_G,
    POINT_LIGHT_TINT_R,
    LIGHTING_MODE_LIT,
    LIGHTING_MODE_UNLIT,
    SRGB_8BIT_SCALE,
    compute_camera_ray_direction,
    clamp01,
    linear_to_srgb_vec,
    sample_texture_atlas,
    srgb_to_linear_vec,
)


# A visible mob's tile rectangle, one byte per bound: x_min, x_max, y_min,
# y_max. Tile counts per axis therefore stay below 256.
@wp.func
def _pack_tile_rect(x_min: int, x_max: int, y_min: int, y_max: int) -> int:
    return x_min | (x_max << 8) | (y_min << 16) | (y_max << 24)


@wp.func
def _tile_rect_covers(rect: int, tile_x: int, tile_y: int) -> bool:
    return (tile_x >= (rect & 255) and tile_x <= ((rect >> 8) & 255)
            and tile_y >= ((rect >> 16) & 255) and tile_y <= ((rect >> 24) & 255))


# Record every live mob that may cover the screen. One thread per (world, mob
# slot) writes its own rectangle and sets its slot's bits; the bitsets are
# order-independent, so the result is the same however threads are scheduled.
@wp.kernel
def cull_mobs_to_tiles_kernel(
    mobs: MobStorage,
    camera: CameraBasis,
    visible_bits: wp.array2d(dtype=wp.uint32),
    visible_word_bits: wp.array2d(dtype=wp.uint32),
    tile_rect: wp.array2d(dtype=wp.int32),
    max_mobs: int,
    render_width: int,
    render_height: int,
    camera_plane_w: float,
    camera_plane_h: float,
    num_tiles_x: int,
    num_tiles_y: int,
) -> None:
    world, mob_idx = wp.tid()

    if mob_idx >= max_mobs:
        return
    if mobs.alive[world, mob_idx] == 0:
        return

    eye_x = camera.eye[world, 0]
    eye_y = camera.eye[world, 1]
    eye_z = camera.eye[world, 2]
    fwd_x = camera.forward[world, 0]
    fwd_y = camera.forward[world, 1]
    fwd_z = camera.forward[world, 2]
    right_x = camera.right[world, 0]
    right_y = camera.right[world, 1]
    right_z = camera.right[world, 2]
    up_x = camera.up[world, 0]
    up_y = camera.up[world, 1]
    up_z = camera.up[world, 2]

    w_f = wp.float(render_width)
    h_f = wp.float(render_height)

    mx = mobs.pos[world, mob_idx, 0]
    my = mobs.pos[world, mob_idx, 1]
    mz = mobs.pos[world, mob_idx, 2]

    dx = mx - eye_x
    dy = my - eye_y
    dz = mz - eye_z
    dist_sq = dx * dx + dy * dy + dz * dz

    if dist_sq > CULL_MAX_DISTANCE_SQ:
        return

    z_cam = dx * fwd_x + dy * fwd_y + dz * fwd_z
    if z_cam < 0.1:
        if dist_sq > 9.0:
            return
        z_cam = 0.1

    x_cam = dx * right_x + dy * right_y + dz * right_z
    y_cam = dx * up_x + dy * up_y + dz * up_z

    ndc_cx = x_cam / (z_cam * camera_plane_w)
    ndc_cy = y_cam / (z_cam * camera_plane_h)

    ndc_rx = MOB_SCREEN_RADIUS / (z_cam * camera_plane_w)
    ndc_ry = MOB_SCREEN_RADIUS / (z_cam * camera_plane_h)

    scr_cx = (ndc_cx + 1.0) * 0.5 * w_f
    scr_cy = (ndc_cy + 1.0) * 0.5 * h_f
    scr_rx = ndc_rx * 0.5 * w_f
    scr_ry = ndc_ry * 0.5 * h_f

    px_min = int(wp.floor(scr_cx - scr_rx))
    px_max = int(wp.ceil(scr_cx + scr_rx))
    py_min = int(wp.floor(scr_cy - scr_ry))
    py_max = int(wp.ceil(scr_cy + scr_ry))

    if px_min < 0:
        px_min = 0
    if py_min < 0:
        py_min = 0
    if px_max > render_width:
        px_max = render_width
    if py_max > render_height:
        py_max = render_height

    if px_min >= render_width or py_min >= render_height or px_max <= 0 or py_max <= 0:
        return

    tile_x_min = px_min / TILE_SIZE
    tile_x_max = (px_max - 1) / TILE_SIZE
    tile_y_min = py_min / TILE_SIZE
    tile_y_max = (py_max - 1) / TILE_SIZE

    if tile_x_min < 0:
        tile_x_min = 0
    if tile_y_min < 0:
        tile_y_min = 0
    if tile_x_max >= num_tiles_x:
        tile_x_max = num_tiles_x - 1
    if tile_y_max >= num_tiles_y:
        tile_y_max = num_tiles_y - 1

    tile_rect[world, mob_idx] = _pack_tile_rect(tile_x_min, tile_x_max, tile_y_min, tile_y_max)
    word = mob_idx / 32
    wp.atomic_or(visible_bits, world, word, wp.uint32(1) << wp.uint32(mob_idx % 32))
    wp.atomic_or(visible_word_bits, world, word / 32, wp.uint32(1) << wp.uint32(word % 32))


# Turn each tile into the list the overlay reads: ascending mob slots whose
# rectangle covers the tile, at most `max_per_tile` of them (the lowest slots
# win an overflow), and a count that never exceeds the list. The summary bits
# lead straight to the non-empty visible words, so a world with a few visible
# mobs costs a few loads per tile even when thousands of slots are
# renderable. Every tile of a world reads the same bitsets; the caller clears
# them once all tiles are done.
@wp.kernel
def compact_tile_mobs_kernel(
    visible_bits: wp.array2d(dtype=wp.uint32),
    visible_word_bits: wp.array2d(dtype=wp.uint32),
    tile_rect: wp.array2d(dtype=wp.int32),
    summary_words: int,
    num_tiles_x: int,
    tile_mob_indices: wp.array2d(dtype=wp.int32),
    tile_mob_count: wp.array2d(dtype=wp.int32),
    max_per_tile: int,
) -> None:
    world, tile_idx = wp.tid()
    tile_x = tile_idx % num_tiles_x
    tile_y = tile_idx / num_tiles_x
    base = tile_idx * max_per_tile
    count = int(0)
    for summary_word in range(summary_words):
        words = visible_word_bits[world, summary_word]
        if words != wp.uint32(0):
            for word_bit in range(32):
                if ((words >> wp.uint32(word_bit)) & wp.uint32(1)) != wp.uint32(0):
                    word = summary_word * 32 + word_bit
                    bits = visible_bits[world, word]
                    for bit in range(32):
                        if count < max_per_tile and ((bits >> wp.uint32(bit)) & wp.uint32(1)) != wp.uint32(0):
                            slot = word * 32 + bit
                            if _tile_rect_covers(tile_rect[world, slot], tile_x, tile_y):
                                tile_mob_indices[world, base + count] = slot
                                count += 1
    tile_mob_count[world, tile_idx] = count


@wp.func
def _rotate_point_2d(x: float, y: float, sin_a: float, cos_a: float) -> wp.vec2:
    return wp.vec2(x * cos_a - y * sin_a, x * sin_a + y * cos_a)


@wp.func
def _shade_mob_textured(
    atlas: wp.Texture2D,
    num_tiles: int,
    tex_id: int,
    u: float,
    v: float,
    normal: wp.vec3,
    brightness: float,
    ambient: float,
    tint_r: float,
    tint_g: float,
    tint_b: float,
    lighting_mode: int,
) -> wp.vec4:
    sampled = sample_texture_atlas(atlas, num_tiles, tex_id, u, v)
    if lighting_mode == LIGHTING_MODE_UNLIT:
        return sampled
    base = srgb_to_linear_vec(wp.vec3(sampled[0], sampled[1], sampled[2]))

    key_dir = wp.vec3(KEY_LIGHT_DIR_X, KEY_LIGHT_DIR_Y, KEY_LIGHT_DIR_Z)
    fill_dir = wp.vec3(FILL_LIGHT_DIR_X, FILL_LIGHT_DIR_Y, FILL_LIGHT_DIR_Z)
    key_rgb = wp.vec3(KEY_LIGHT_RGB_LINEAR_R, KEY_LIGHT_RGB_LINEAR_G, KEY_LIGHT_RGB_LINEAR_B)
    fill_rgb = wp.vec3(FILL_LIGHT_RGB_LINEAR_R, FILL_LIGHT_RGB_LINEAR_G, FILL_LIGHT_RGB_LINEAR_B)
    key_ndotl = wp.max(0.0, wp.dot(normal, -key_dir))
    fill_ndotl = wp.max(0.0, wp.dot(normal, -fill_dir))
    total_light = wp.vec3(
        key_rgb[0] * KEY_LIGHT_INTENSITY * key_ndotl + fill_rgb[0] * FILL_LIGHT_INTENSITY * fill_ndotl,
        key_rgb[1] * KEY_LIGHT_INTENSITY * key_ndotl + fill_rgb[1] * FILL_LIGHT_INTENSITY * fill_ndotl,
        key_rgb[2] * KEY_LIGHT_INTENSITY * key_ndotl + fill_rgb[2] * FILL_LIGHT_INTENSITY * fill_ndotl,
    )
    lit = wp.vec3(
        base[0] * (total_light[0] * brightness + ambient) * tint_r,
        base[1] * (total_light[1] * brightness + ambient) * tint_g,
        base[2] * (total_light[2] * brightness + ambient) * tint_b,
    )
    lit = linear_to_srgb_vec(lit)
    return wp.vec4(
        clamp01(lit[0]), clamp01(lit[1]), clamp01(lit[2]),
        sampled[3],
    )


@wp.func
def _test_mob_mesh_hit(
    eye_x: float, eye_y: float, eye_z: float,
    dir_x: float, dir_y: float, dir_z: float,
    mob_x: float, mob_y: float, mob_z: float,
    mob_yaw: float,
    current_depth: float,
    num_tris: int,
    bounding_radius_sq: float,
    bounding_center_z: float,
    tri_verts: wp.array3d(dtype=wp.float32),
    tri_offset: int,
    tilt: int,
) -> wp.vec4:
    rel_x = eye_x - mob_x
    rel_y = eye_y - mob_y
    rel_z = eye_z - mob_z
    crel_z = rel_z - bounding_center_z
    dot_rd = rel_x * dir_x + rel_y * dir_y + crel_z * dir_z
    perp_sq = (rel_x * rel_x + rel_y * rel_y + crel_z * crel_z) - dot_rd * dot_rd
    if perp_sq > bounding_radius_sq:
        return wp.vec4(current_depth, 0.0, 0.0, 0.0)
    radius = wp.sqrt(bounding_radius_sq)
    center_t = -dot_rd
    if center_t - radius >= current_depth:
        return wp.vec4(current_depth, 0.0, 0.0, 0.0)
    if center_t + radius <= 0.0:
        return wp.vec4(current_depth, 0.0, 0.0, 0.0)

    sin_yaw = wp.sin(-mob_yaw)
    cos_yaw = wp.cos(-mob_yaw)
    local_eye_xy = _rotate_point_2d(rel_x, rel_y, sin_yaw, cos_yaw)
    local_dir_xy = _rotate_point_2d(dir_x, dir_y, sin_yaw, cos_yaw)
    local_eye_x = local_eye_xy[0]
    local_eye_y = local_eye_xy[1]
    local_eye_z = rel_z
    local_dir_x = local_dir_xy[0]
    local_dir_y = local_dir_xy[1]
    local_dir_z = dir_z

    if tilt != 0:
        saved_eye_x = local_eye_x
        saved_dir_x = local_dir_x
        local_eye_x = MOB_TILT_REST_HEIGHT - local_eye_z
        local_eye_z = saved_eye_x
        local_dir_x = -local_dir_z
        local_dir_z = saved_dir_x

    ro = wp.vec3(local_eye_x, local_eye_y, local_eye_z)
    rd = wp.vec3(local_dir_x, local_dir_y, local_dir_z)

    best_t = current_depth
    best_idx = int(-1)
    best_u = float(0.0)
    best_v = float(0.0)

    epsilon = float(1.0e-7)
    for i in range(num_tris):
        idx = tri_offset + i
        v0 = wp.vec3(tri_verts[idx, 0, 0], tri_verts[idx, 0, 1], tri_verts[idx, 0, 2])
        v1 = wp.vec3(tri_verts[idx, 1, 0], tri_verts[idx, 1, 1], tri_verts[idx, 1, 2])
        v2 = wp.vec3(tri_verts[idx, 2, 0], tri_verts[idx, 2, 1], tri_verts[idx, 2, 2])

        e1 = v1 - v0
        e2 = v2 - v0
        h = wp.cross(rd, e2)
        a = wp.dot(e1, h)
        if wp.abs(a) < epsilon:
            continue
        f = 1.0 / a
        s = ro - v0
        u = f * wp.dot(s, h)
        if u < 0.0 or u > 1.0:
            continue
        q = wp.cross(s, e1)
        v = f * wp.dot(rd, q)
        if v < 0.0 or (u + v) > 1.0:
            continue
        t = f * wp.dot(e2, q)
        if t > epsilon and t < best_t:
            best_t = t
            best_idx = idx
            best_u = u
            best_v = v

    if best_idx < 0:
        return wp.vec4(current_depth, 0.0, 0.0, 0.0)
    return wp.vec4(best_t, wp.float(best_idx + 1), best_u, best_v)


@wp.func
def _mob_mesh_uv(
    tri_idx: int,
    tri_uvs: wp.array3d(dtype=wp.float32),
    bary_u: float,
    bary_v: float,
) -> wp.vec2:
    w0 = 1.0 - bary_u - bary_v
    return wp.vec2(
        w0 * tri_uvs[tri_idx, 0, 0] + bary_u * tri_uvs[tri_idx, 1, 0] + bary_v * tri_uvs[tri_idx, 2, 0],
        w0 * tri_uvs[tri_idx, 0, 1] + bary_u * tri_uvs[tri_idx, 1, 1] + bary_v * tri_uvs[tri_idx, 2, 1],
    )


@wp.func
def _compute_mob_mesh_color(
    atlas: wp.Texture2D,
    num_variants: int,
    variant_idx: int,
    tri_idx: int,
    tri_verts: wp.array3d(dtype=wp.float32),
    tri_uvs: wp.array3d(dtype=wp.float32),
    bary_u: float,
    bary_v: float,
    mob_yaw: float,
    tilt: int,
    brightness: float,
    ambient: float,
    tint_r: float,
    tint_g: float,
    tint_b: float,
    lighting_mode: int,
) -> wp.vec4:
    uv = _mob_mesh_uv(tri_idx, tri_uvs, bary_u, bary_v)
    uv_u = uv[0]
    uv_v = uv[1]

    v0 = wp.vec3(tri_verts[tri_idx, 0, 0], tri_verts[tri_idx, 0, 1], tri_verts[tri_idx, 0, 2])
    v1 = wp.vec3(tri_verts[tri_idx, 1, 0], tri_verts[tri_idx, 1, 1], tri_verts[tri_idx, 1, 2])
    v2 = wp.vec3(tri_verts[tri_idx, 2, 0], tri_verts[tri_idx, 2, 1], tri_verts[tri_idx, 2, 2])
    n_local = wp.cross(v1 - v0, v2 - v0)
    n_len = wp.length(n_local)
    if n_len > 1.0e-9:
        n_local = n_local / n_len

    if tilt != 0:
        saved_nx = n_local[0]
        saved_nz = n_local[2]
        n_local = wp.vec3(saved_nz, n_local[1], -saved_nx)
    sin_yaw_back = wp.sin(mob_yaw)
    cos_yaw_back = wp.cos(mob_yaw)
    n_world_xy = _rotate_point_2d(n_local[0], n_local[1], sin_yaw_back, cos_yaw_back)
    normal = wp.vec3(n_world_xy[0], n_world_xy[1], n_local[2])

    return _shade_mob_textured(
        atlas, num_variants,
        variant_idx, uv_u, uv_v,
        normal,
        brightness, ambient, tint_r, tint_g, tint_b, lighting_mode,
    )


# Task-specific views group state by ownership at the step boundary.
@wp.struct
class MobRasterConfig:
    world_mask: wp.array(dtype=wp.bool)
    render_width: int
    render_height: int
    camera_plane_w: float
    camera_plane_h: float


@wp.struct
class MobTileView:
    tile_mob_indices: wp.array2d(dtype=wp.int32)
    tile_mob_count: wp.array2d(dtype=wp.int32)
    num_tiles_x: int
    max_per_tile: int


# Point light at the cell a mob pixel hits. The light array is stored like the
# voxels, through the window's page ring, so a window cell is mapped to its
# storage cell before it is read; reading it by window cell lit mobs from the
# wrong cell after any slide.
@wp.struct
class MobVoxelLightView:
    light_level: wp.array4d(dtype=wp.uint8)
    has_light: int
    light_dim_x: int
    light_dim_y: int
    light_dim_z: int
    sliding_enabled: wp.array(dtype=wp.int32)
    ring_base_px: wp.array(dtype=wp.int32)
    ring_base_py: wp.array(dtype=wp.int32)


@wp.struct
class MobMeshRenderView:
    mesh_atlas: wp.Texture2D
    mesh_total_tiles: int
    mesh_tri_verts: wp.array3d(dtype=wp.float32)
    mesh_tri_uvs: wp.array3d(dtype=wp.float32)
    mesh_species_row: wp.array(dtype=wp.int32)
    mesh_species_tile: wp.array(dtype=wp.int32)
    mesh_tri_offset: wp.array(dtype=wp.int32)
    mesh_num_tris: wp.array(dtype=wp.int32)
    mesh_bounding_radius_sq: wp.array(dtype=wp.float32)
    mesh_bounding_center_z: wp.array(dtype=wp.float32)
    mesh_species_billboard: wp.array(dtype=wp.int32)



@wp.kernel
def render_mobs_overlay_dense_kernel(
    mobs: MobStorage,
    camera: CameraBasis,
    frame: FrameTargets,
    raster: MobRasterConfig,
    tiles: MobTileView,
    voxel_light: MobVoxelLightView,
    lighting: DayNightLighting,
    mesh: MobMeshRenderView,
    lighting_mode: int,
) -> None:
    world, pixel_y, pixel_x = wp.tid()

    if not raster.world_mask[world]:
        return

    tile_x = pixel_x / TILE_SIZE
    tile_y = pixel_y / TILE_SIZE
    tile_idx = tile_y * tiles.num_tiles_x + tile_x
    vis_count = tiles.tile_mob_count[world, tile_idx]
    if vis_count == 0:
        return

    direction = compute_camera_ray_direction(
        camera, world, pixel_y, pixel_x,
        raster.render_width, raster.render_height,
        raster.camera_plane_w, raster.camera_plane_h,
    )
    eye_x = camera.eye[world, 0]
    eye_y = camera.eye[world, 1]
    eye_z = camera.eye[world, 2]
    dir_x = direction[0]
    dir_y = direction[1]
    dir_z = direction[2]

    current_depth = frame.depth[world, pixel_y, pixel_x, 0]

    best_t = float(current_depth)
    best_part = int(0)
    best_mob_yaw = float(0.0)
    best_mob_species = int(0)
    best_mob_tilt = int(0)
    best_bary_u = float(0.0)
    best_bary_v = float(0.0)

    base = tile_idx * tiles.max_per_tile
    for i in range(vis_count):
        mob_idx = tiles.tile_mob_indices[world, base + i]

        mob_x = mobs.pos[world, mob_idx, 0]
        mob_y = mobs.pos[world, mob_idx, 1]
        mob_z = mobs.pos[world, mob_idx, 2]

        mob_species = mobs.species_id[world, mob_idx]
        mob_tilt = int(0)
        if mobs.ai_state[world, mob_idx] == MOB_AI_DEAD:
            mob_tilt = 1
        mesh_bary_u = float(0.0)
        mesh_bary_v = float(0.0)
        mesh_row = mesh.mesh_species_row[mob_species]
        if mesh_row < 0 or mesh.mesh_num_tris[mesh_row] <= 0:
            continue
        mob_stored_yaw = mobs.yaw[world, mob_idx]
        if mesh.mesh_species_billboard[mob_species] != 0:
            mob_yaw_used = wp.atan2(mob_x - eye_x, eye_y - mob_y)
        else:
            mob_yaw_used = mob_stored_yaw
        mesh_result = _test_mob_mesh_hit(
            eye_x, eye_y, eye_z,
            dir_x, dir_y, dir_z,
            mob_x, mob_y, mob_z,
            mob_yaw_used,
            best_t,
            mesh.mesh_num_tris[mesh_row],
            mesh.mesh_bounding_radius_sq[mesh_row],
            mesh.mesh_bounding_center_z[mesh_row],
            mesh.mesh_tri_verts,
            mesh.mesh_tri_offset[mesh_row],
            mob_tilt,
        )
        result = wp.vec3(mesh_result[0], mesh_result[1], 0.0)
        mesh_bary_u = mesh_result[2]
        mesh_bary_v = mesh_result[3]
        if result[1] > 0.0 and result[0] < best_t:
            # A billboard's fully transparent texels are not part of the
            # mob: a mob behind them stays visible. Testing only the nearest
            # hit after the loop blanked such a pixel instead.
            if mesh.mesh_species_billboard[mob_species] != 0:
                uv = _mob_mesh_uv(int(result[1]) - 1, mesh.mesh_tri_uvs, mesh_bary_u, mesh_bary_v)
                texel = sample_texture_atlas(
                    mesh.mesh_atlas, mesh.mesh_total_tiles, mesh.mesh_species_tile[mob_species], uv[0], uv[1])
                if texel[3] < (1.0 / 255.0):
                    continue
            best_t = result[0]
            best_part = int(result[1])
            best_mob_yaw = mob_yaw_used
            best_mob_species = mob_species
            best_mob_tilt = mob_tilt
            best_bary_u = mesh_bary_u
            best_bary_v = mesh_bary_v

    if best_part == 0:
        return

    color_mesh_row = mesh.mesh_species_row[best_mob_species]
    if color_mesh_row < 0 or mesh.mesh_num_tris[color_mesh_row] <= 0:
        return
    color = _compute_mob_mesh_color(
        mesh.mesh_atlas, mesh.mesh_total_tiles,
        mesh.mesh_species_tile[best_mob_species],
        best_part - 1,
        mesh.mesh_tri_verts,
        mesh.mesh_tri_uvs,
        best_bary_u, best_bary_v,
        best_mob_yaw, best_mob_tilt,
        lighting.brightness[world],
        lighting.ambient[world],
        lighting.tint_r[world],
        lighting.tint_g[world],
        lighting.tint_b[world],
        lighting_mode,
    )
    is_billboard = mesh.mesh_species_billboard[best_mob_species]
    r_out = color[0] * SRGB_8BIT_SCALE
    g_out = color[1] * SRGB_8BIT_SCALE
    b_out = color[2] * SRGB_8BIT_SCALE

    if voxel_light.has_light != 0 and lighting_mode == LIGHTING_MODE_LIT:
        hit_wx = wp.clamp(int(wp.floor(eye_x + dir_x * best_t)), 0, voxel_light.light_dim_x - 1)
        hit_wy = wp.clamp(int(wp.floor(eye_y + dir_y * best_t)), 0, voxel_light.light_dim_y - 1)
        hit_wz = wp.clamp(int(wp.floor(eye_z + dir_z * best_t)), 0, voxel_light.light_dim_z - 1)
        if voxel_light.sliding_enabled[world] != 0:
            physical = page_ring_local_xy_to_physical_xy_wp(
                hit_wx, hit_wy, voxel_light.ring_base_px[world], voxel_light.ring_base_py[world],
                voxel_light.light_level.shape[1], voxel_light.light_level.shape[2], WINDOW_PAGE_SIZE_XY,
            )
            hit_wx = physical[0]
            hit_wy = physical[1]
        ll = int(voxel_light.light_level[world, hit_wx, hit_wy, hit_wz])
        if ll > 0:
            pl = wp.float(ll) / float(MAX_LIGHT_LEVEL)
            scale = pl * float(POINT_LIGHT_ADD_SCALE)
            r_out = wp.min(255.0, r_out + scale * float(POINT_LIGHT_TINT_R))
            g_out = wp.min(255.0, g_out + scale * float(POINT_LIGHT_TINT_G))
            b_out = wp.min(255.0, b_out + scale * float(POINT_LIGHT_TINT_B))

    if is_billboard != 0 and color[3] < 1.0:
        sprite_alpha = color[3]
        bg_r = wp.float(frame.rgba[world, pixel_y, pixel_x, 0])
        bg_g = wp.float(frame.rgba[world, pixel_y, pixel_x, 1])
        bg_b = wp.float(frame.rgba[world, pixel_y, pixel_x, 2])
        inv = 1.0 - sprite_alpha
        r_out = r_out * sprite_alpha + bg_r * inv
        g_out = g_out * sprite_alpha + bg_g * inv
        b_out = b_out * sprite_alpha + bg_b * inv

    frame.rgba[world, pixel_y, pixel_x, 0] = wp.uint8(r_out)
    frame.rgba[world, pixel_y, pixel_x, 1] = wp.uint8(g_out)
    frame.rgba[world, pixel_y, pixel_x, 2] = wp.uint8(b_out)
    frame.rgba[world, pixel_y, pixel_x, 3] = wp.uint8(OPAQUE_ALPHA)
    frame.depth[world, pixel_y, pixel_x, 0] = best_t


@wp.kernel
def render_projectiles_kernel(
    projectiles: ProjectileStorage,
    camera: CameraBasis,
    frame: FrameTargets,
    render_width: int,
    render_height: int,
    camera_plane_w: float,
    camera_plane_h: float,
    lighting: DayNightLighting,
    arrow_radius: float,
    lighting_mode: int,
    world_mask: wp.array(dtype=wp.bool),
) -> None:
    """Composite in-flight arrows as small shaded spheres after the mob overlay.

    Each pixel tests the live per-world projectile slots analytically and
    keeps the nearest hit passing the frame depth test. This compact sphere
    representation does not model an oriented arrow shaft."""
    world, pixel_y, pixel_x = wp.tid()
    if not world_mask[world]:
        return

    direction = compute_camera_ray_direction(
        camera, world, pixel_y, pixel_x,
        render_width, render_height,
        camera_plane_w, camera_plane_h,
    )
    eye_x = camera.eye[world, 0]
    eye_y = camera.eye[world, 1]
    eye_z = camera.eye[world, 2]
    dir_x = direction[0]
    dir_y = direction[1]
    dir_z = direction[2]

    current_depth = frame.depth[world, pixel_y, pixel_x, 0]
    best_t = float(current_depth)
    hit_any = int(0)
    r_sq = arrow_radius * arrow_radius

    for p in range(projectiles.max_projectiles):
        if projectiles.alive[world, p] == 0:
            continue
        ox = projectiles.pos[world, p, 0] - eye_x
        oy = projectiles.pos[world, p, 1] - eye_y
        oz = projectiles.pos[world, p, 2] - eye_z
        tca = ox * dir_x + oy * dir_y + oz * dir_z
        if tca <= 0.0:
            continue
        d2 = (ox * ox + oy * oy + oz * oz) - tca * tca
        if d2 > r_sq:
            continue
        thc = wp.sqrt(r_sq - d2)
        t_hit = tca - thc
        if t_hit < 0.0:
            t_hit = tca + thc
        if t_hit > 0.0 and t_hit < best_t:
            best_t = t_hit
            hit_any = 1

    if hit_any == 0:
        return

    # Arrow albedo is flat brown. Lit mode dims it with day/night state;
    # unlit mode writes those direct 8-bit sRGB bytes.
    if lighting_mode == LIGHTING_MODE_UNLIT:
        frame.rgba[world, pixel_y, pixel_x, 0] = wp.uint8(150)
        frame.rgba[world, pixel_y, pixel_x, 1] = wp.uint8(120)
        frame.rgba[world, pixel_y, pixel_x, 2] = wp.uint8(80)
    else:
        shade = clamp01(lighting.ambient[world] + lighting.brightness[world] * 0.7)
        frame.rgba[world, pixel_y, pixel_x, 0] = wp.uint8(wp.min(255.0, 150.0 * shade + 25.0))
        frame.rgba[world, pixel_y, pixel_x, 1] = wp.uint8(wp.min(255.0, 120.0 * shade + 20.0))
        frame.rgba[world, pixel_y, pixel_x, 2] = wp.uint8(wp.min(255.0, 80.0 * shade + 15.0))
    frame.rgba[world, pixel_y, pixel_x, 3] = wp.uint8(OPAQUE_ALPHA)
    frame.depth[world, pixel_y, pixel_x, 0] = best_t


@wp.kernel
def render_damage_vignette_kernel(
    frame_rgba: wp.array4d(dtype=wp.uint8),
    damage_flash: wp.array(dtype=wp.float32),
    render_width: int,
    render_height: int,
) -> None:
    world, pixel_y, pixel_x = wp.tid()

    flash = damage_flash[world]
    if flash <= 0.0:
        return

    cx = (wp.float(pixel_x) + 0.5) / wp.float(render_width) - 0.5
    cy = (wp.float(pixel_y) + 0.5) / wp.float(render_height) - 0.5
    dist = wp.sqrt(cx * cx + cy * cy) * 2.0

    if dist < VIGNETTE_RADIUS_START:
        return

    t = (dist - VIGNETTE_RADIUS_START) / (1.414 - VIGNETTE_RADIUS_START)
    t = wp.min(t, 1.0)
    alpha = t * t * VIGNETTE_MAX_ALPHA * flash

    r = wp.float(frame_rgba[world, pixel_y, pixel_x, 0])
    g = wp.float(frame_rgba[world, pixel_y, pixel_x, 1])
    b = wp.float(frame_rgba[world, pixel_y, pixel_x, 2])

    r = r * (1.0 - alpha) + 220.0 * alpha
    g = g * (1.0 - alpha) + 20.0 * alpha
    b = b * (1.0 - alpha) + 20.0 * alpha

    frame_rgba[world, pixel_y, pixel_x, 0] = wp.uint8(wp.min(r, 255.0))
    frame_rgba[world, pixel_y, pixel_x, 1] = wp.uint8(g)
    frame_rgba[world, pixel_y, pixel_x, 2] = wp.uint8(b)


__all__ = [
    "MAX_MOBS_PER_TILE",
    "TILE_SIZE",
    "MobTileBins",
    "compact_tile_mobs_kernel",
    "cull_mobs_to_tiles_kernel",
    "render_damage_vignette_kernel",
    "render_mobs_overlay_dense_kernel",
    "render_mob_overlay",
    "render_projectiles_kernel",
]


@dataclass
class MobTileBins:
    """Per-world screen-tile mob lists for the dense overlay.

    `visible` holds one bit per mob slot that may cover the screen and
    `visible_summary` one bit per non-empty visible word; both are empty
    between frames. `tile_rect` holds each visible mob's packed tile
    rectangle. `indices`/`count` are the compacted ascending lists the overlay
    reads. `max_mobs` is the highest mob-slot count this storage can bin.
    """

    indices: wp.array          # [N, tiles * MAX_MOBS_PER_TILE] int32
    count: wp.array            # [N, tiles] int32, at most MAX_MOBS_PER_TILE
    visible: wp.array          # [N, words] uint32, cleared after compaction
    visible_summary: wp.array  # [N, ceil(words / 32)] uint32, cleared after compaction
    tile_rect: wp.array        # [N, max_mobs] int32, valid where `visible` is set
    num_tiles_x: int
    num_tiles_y: int
    max_mobs: int

    @classmethod
    def allocate(cls, *, num_worlds: int, render_width: int, render_height: int,
                 max_mobs: int, device) -> "MobTileBins":
        num_tiles_x = (render_width + TILE_SIZE - 1) // TILE_SIZE
        num_tiles_y = (render_height + TILE_SIZE - 1) // TILE_SIZE
        num_tiles = num_tiles_x * num_tiles_y
        if num_tiles_x > 256 or num_tiles_y > 256:
            raise ValueError(f"mob tile rectangles hold at most 256 tiles per axis, got {num_tiles_x} x {num_tiles_y}")
        words = max(1, (max_mobs + 31) // 32)
        return cls(
            indices=wp.zeros((num_worlds, num_tiles * MAX_MOBS_PER_TILE), dtype=wp.int32, device=device),
            count=wp.zeros((num_worlds, num_tiles), dtype=wp.int32, device=device),
            visible=wp.zeros((num_worlds, words), dtype=wp.uint32, device=device),
            visible_summary=wp.zeros((num_worlds, (words + 31) // 32), dtype=wp.uint32, device=device),
            tile_rect=wp.zeros((num_worlds, max(1, max_mobs)), dtype=wp.int32, device=device),
            num_tiles_x=num_tiles_x,
            num_tiles_y=num_tiles_y,
            max_mobs=max_mobs,
        )

    def bin_visible_mobs(self, environment, mob_storage, camera, mob_count: int) -> None:
        """Rebuild every world's tile lists for the first `mob_count` mob slots."""
        if mob_count > self.max_mobs:
            raise ValueError(f"{mob_count} mob slots exceed tile-bin capacity {self.max_mobs}")
        wp.launch(
            cull_mobs_to_tiles_kernel,
            dim=(environment.num_worlds, mob_count),
            inputs=[
                mob_storage, camera, self.visible, self.visible_summary, self.tile_rect, mob_count,
                environment.render_width, environment.render_height,
                environment.camera_plane_w, environment.camera_plane_h,
                self.num_tiles_x, self.num_tiles_y,
            ],
            device=environment.device,
            block_dim=128,
        )
        wp.launch(
            compact_tile_mobs_kernel,
            dim=(environment.num_worlds, self.num_tiles_x * self.num_tiles_y),
            inputs=[self.visible, self.visible_summary, self.tile_rect, ((mob_count + 31) // 32 + 31) // 32,
                    self.num_tiles_x, self.indices, self.count, MAX_MOBS_PER_TILE],
            device=environment.device,
        )
        self.visible.zero_()
        self.visible_summary.zero_()

    def view(self) -> MobTileView:
        tiles = MobTileView()
        tiles.tile_mob_indices = self.indices
        tiles.tile_mob_count = self.count
        tiles.num_tiles_x = self.num_tiles_x
        tiles.max_per_tile = MAX_MOBS_PER_TILE
        return tiles


# Bin every world's visible mobs into screen tiles, then rasterize them over
# the frame of each world selected by `world_mask`. Returns the raster packet
# so the caller can draw further overlays (projectiles) over the same worlds.
def render_mob_overlay(environment, *, tiles: MobTileBins, mob_storage, camera, frame,
                       world_mask, mob_count: int, mesh) -> MobRasterConfig:
    from ..render_pipeline import get_day_night_lighting

    tiles.bin_visible_mobs(environment, mob_storage, camera, mob_count)
    raster, tile_view, voxel_light, model = build_mob_overlay_inputs(
        environment, world_mask=world_mask, tiles=tiles, mesh=mesh,
    )
    wp.launch(
        render_mobs_overlay_dense_kernel,
        dim=(environment.num_worlds, environment.render_height, environment.render_width),
        inputs=[
            mob_storage, camera, frame,
            raster, tile_view, voxel_light,
            get_day_night_lighting(environment), model, int(environment.lighting_mode),
        ],
        device=environment.device, block_dim=128,
    )
    return raster


def build_mob_overlay_inputs(environment, *, world_mask, tiles: MobTileBins, mesh):
    """Build the raster, culling, voxel-light and authored-mesh views for a frame."""
    raster = MobRasterConfig()
    raster.world_mask = wp.from_torch(world_mask)
    raster.render_width = environment.render_width
    raster.render_height = environment.render_height
    raster.camera_plane_w = environment.camera_plane_w
    raster.camera_plane_h = environment.camera_plane_h
    tile_view = tiles.view()
    voxel_light = MobVoxelLightView()
    # An environment without point light tints no mob; the voxel array stands
    # in for the light array, which is then never read.
    voxel_light.has_light = int(environment.point_light is not None)
    voxel_light.light_level = (environment.point_light.level_wp if voxel_light.has_light
                               else environment.bindings.world.voxels)
    voxel_light.sliding_enabled = environment.bindings.sliding.sliding_enabled
    voxel_light.ring_base_px = environment.bindings.sliding.ring_base_px
    voxel_light.ring_base_py = environment.bindings.sliding.ring_base_py
    voxel_light.light_dim_x = environment.window_x
    voxel_light.light_dim_y = environment.window_y
    voxel_light.light_dim_z = environment.window_z
    model = MobMeshRenderView()
    model.mesh_atlas = mesh["atlas"]
    model.mesh_total_tiles = mesh["total_tiles"]
    model.mesh_tri_verts = mesh["tri_verts_wp"]
    model.mesh_tri_uvs = mesh["tri_uvs_wp"]
    model.mesh_species_row = mesh["species_row_wp"]
    model.mesh_species_tile = mesh["species_tile_wp"]
    model.mesh_tri_offset = mesh["tri_offset_wp"]
    model.mesh_num_tris = mesh["num_tris_wp"]
    model.mesh_bounding_radius_sq = mesh["bounding_radius_sq_wp"]
    model.mesh_bounding_center_z = mesh["bounding_center_z_wp"]
    model.mesh_species_billboard = mesh["species_billboard_wp"]
    return raster, tile_view, voxel_light, model
