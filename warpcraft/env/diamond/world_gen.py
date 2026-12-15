# CPU reference and pre-generated terrain authoring for Diamond.
#
# Produces a dense SourceWorld with layered terrain, ores, caves and vegetation.
# This is the CPU authoring path; streaming terrain uses device generators.
#
# Terrain profile:
#   z=0           bedrock (always)
#   z=1..4        jagged bedrock gradient (MC-style: prob (5-z)/5) over stone
#   z=2..11       lava pools, abundant near bedrock (MC-style deep lava)
#   z=4..surface  stone with ore veins + cave carving + gravel pockets
#   surface       each biome's surface block over two subsurface layers
#   above surface trees, flowers, tallgrass, mushrooms
#
# Cave system:
#   worm-walk tunnels 2-4 blocks wide. ~1 in 6 worms spawns under the surface
#   and dives in at a moderate angle, opening a natural slanted cave MOUTH and
#   tunnelling down into the network; the rest wind gently underground. Pitch is
#   capped so entrances slant in rather than punching vertical shafts, and there
#   are no ravines/open pits. The agent enters via mouths or by digging. Never
#   carves bedrock.
#
# Ore authoring targets inspired by Minecraft 1.11.2.
# MC specifies veins PER CHUNK; we place veins over the whole world, and
# num_chunks = 64 * area_factor, so vein_count = mc_count_per_chunk * 64 *
# area_factor scales attempted vein counts with map area. vein_size_max uses
# the reference `size`; z bands adapt min/maxHeight (z_min floored to 4 so ore
# never lands in the z0-3 bedrock shell). z is MC's Y (surface ~z64, 256 tall).
# Our vein geometry and cave passes differ; these targets are not block parity.
#   ore       MC count/chunk  MC size  MC Y-range            warpcraft band
#   coal           20           17      0..128   uniform     z=4..128
#   iron           20            9      0..64    uniform     z=4..64
#   gold            2            9      0..32    uniform     z=4..32
#   redstone        8            8      0..16    uniform     z=4..16
#   diamond         1            8      0..16    uniform     z=4..16
#   lapis           1            7      center 16 spread 16   z=4..31 (triangular)
#   emerald      3-8/chunk       1      4..31, EXTREME HILLS ONLY (lone blocks)
import numpy as np

from warpcraft.engine.constants import (
    BLOCK_AIR,
    BLOCK_ANDESITE,
    BLOCK_BEDROCK,
    BLOCK_HUGE_BROWN_MUSHROOM_CAP,
    BLOCK_CACTUS,
    BLOCK_COAL_ORE,
    BLOCK_DIORITE,
    BLOCK_GRANITE,
    BLOCK_DIAMOND_ORE,
    BLOCK_EMERALD_ORE,
    BLOCK_GOLD_ORE,
    BLOCK_GRASS,
    BLOCK_GRAVEL,
    BLOCK_IRON_ORE,
    BLOCK_LAPIS_ORE,
    BLOCK_LAVA,
    BLOCK_LILY_PAD,
    BLOCK_MYCELIUM,
    BLOCK_PODZOL,
    BLOCK_REDSTONE_ORE,
    BLOCK_SAND,
    BLOCK_SNOW,
    BLOCK_SNOW_LAYER,
    BLOCK_STONE,
    BLOCK_WATER,
)

GRAVITY_BLOCKS = {BLOCK_SAND, BLOCK_GRAVEL}
from warpcraft.engine.source_world import SourceWorld


# Simple fractal noise using octave summation of smoothed random grids.
def _fractal_noise_2d(
    shape: tuple[int, int],
    *,
    rng: np.random.Generator,
    octaves: int = 4,
    persistence: float = 0.5,
    base_scale: int = 32,
) -> np.ndarray:
    result = np.zeros(shape, dtype=np.float64)
    amplitude = 1.0
    total_amplitude = 0.0

    for octave in range(octaves):
        scale = max(2, base_scale >> octave)
        grid_x = shape[0] // scale + 2
        grid_y = shape[1] // scale + 2
        noise_grid = rng.standard_normal((grid_x, grid_y))

        xs = np.arange(shape[0], dtype=np.float64) / scale
        ys = np.arange(shape[1], dtype=np.float64) / scale
        ix = np.floor(xs).astype(int)
        iy = np.floor(ys).astype(int)
        fx = xs - ix
        fy = ys - iy

        v00 = noise_grid[ix[:, None], iy[None, :]]
        v10 = noise_grid[ix[:, None] + 1, iy[None, :]]
        v01 = noise_grid[ix[:, None], iy[None, :] + 1]
        v11 = noise_grid[ix[:, None] + 1, iy[None, :] + 1]
        interp = (
            v00 * (1 - fx[:, None]) * (1 - fy[None, :])
            + v10 * fx[:, None] * (1 - fy[None, :])
            + v01 * (1 - fx[:, None]) * fy[None, :]
            + v11 * fx[:, None] * fy[None, :]
        )

        result += amplitude * interp
        total_amplitude += amplitude
        amplitude *= persistence

    return result / total_amplitude


def _carve_caves(
    voxels: np.ndarray,
    heightmap: np.ndarray,
    *,
    rng: np.random.Generator,
    num_worms: int = 30,
    worm_length_min: int = 40,
    worm_length_max: int = 120,
    radius_min: float = 1.5,
    radius_max: float = 3.0,
) -> None:
    # Carve cave tunnels using random worm walks through stone.
    # Each worm starts at a random underground point and walks in a slowly
    # turning direction, carving a sphere of air at each step.
    size_x, size_y, size_z = voxels.shape

    for _ in range(num_worms):
        # Start point: random underground position.
        wx = rng.uniform(4, size_x - 4)
        wy = rng.uniform(4, size_y - 4)
        surface_z = int(heightmap[int(wx), int(wy)]) if 0 <= int(wx) < size_x and 0 <= int(wy) < size_y else size_z // 4

        # ~1 in 6 worms spawns just under the surface and dives in at a moderate
        # downward angle — opening a natural cave MOUTH and tunnelling down into
        # the network (MC caves reach the surface; this is the agent's way in).
        # The rest start deep and wind gently. Pitch is kept moderate so
        # entrances slant in rather than punching vertical shafts.
        yaw = rng.uniform(0, 2 * np.pi)
        if rng.random() < 0.17:
            wz = float(rng.uniform(max(8, surface_z - 5), max(9, surface_z - 1)))
            pitch = -rng.uniform(0.4, 0.7)  # dive down from the surface
        else:
            wz = rng.uniform(6, max(8, surface_z - 4))
            pitch = rng.uniform(-0.45, 0.45)

        length = rng.integers(worm_length_min, worm_length_max + 1)
        radius = rng.uniform(radius_min, radius_max)

        # Precompute sphere offsets for the initial radius.
        r_int = int(np.ceil(radius))
        sphere = np.array([(dx, dy, dz)
                           for dx in range(-r_int, r_int + 1)
                           for dy in range(-r_int, r_int + 1)
                           for dz in range(-r_int, r_int + 1)
                           if dx * dx + dy * dy + dz * dz <= r_int * r_int],
                          dtype=np.int32)

        for step in range(length):
            ix, iy, iz = int(wx), int(wy), int(wz)
            # Apply sphere offsets.
            coords = sphere + np.array([ix, iy, iz], dtype=np.int32)
            # Bounds check.
            valid = (
                (coords[:, 0] >= 0) & (coords[:, 0] < size_x) &
                (coords[:, 1] >= 0) & (coords[:, 1] < size_y) &
                (coords[:, 2] >= 1) & (coords[:, 2] < size_z)
            )
            coords = coords[valid]
            if coords.shape[0] > 0:
                bx, by, bz = coords[:, 0], coords[:, 1], coords[:, 2]
                # Carve solid up to and including the surface so the dive-in
                # worms open natural cave mouths. Moderate pitch (below) keeps
                # these slanted entrances, not vertical shafts. Cells above the
                # surface are already air → no-op. Never bedrock.
                blocks = voxels[bx, by, bz]
                surface_z_at = heightmap[bx, by]
                carve_mask = (blocks != BLOCK_BEDROCK) & (bz >= 1) & (bz <= surface_z_at)
                if carve_mask.any():
                    cx, cy, cz = bx[carve_mask], by[carve_mask], bz[carve_mask]
                    voxels[cx, cy, cz] = BLOCK_AIR

            # Advance worm with gentle turning.
            speed = 1.0
            wx += speed * np.cos(yaw) * np.cos(pitch)
            wy += speed * np.sin(yaw) * np.cos(pitch)
            wz += speed * np.sin(pitch)

            # Slow random turn.
            yaw += rng.uniform(-0.3, 0.3)
            pitch += rng.uniform(-0.2, 0.2)
            pitch = np.clip(pitch, -0.85, 0.85)

            # Vary radius slightly.
            radius += rng.uniform(-0.1, 0.1)
            radius = np.clip(radius, radius_min, radius_max)

            # Keep in bounds.
            wx = np.clip(wx, 2, size_x - 2)
            wy = np.clip(wy, 2, size_y - 2)
            wz = np.clip(wz, 2, surface_z + 1)


def _place_ore_veins(
    voxels: np.ndarray,
    *,
    rng: np.random.Generator,
    block_id: int,
    z_min: int,
    z_max: int,
    vein_count: int,
    vein_size_min: int,
    vein_size_max: int,
    z_center: int | None = None,
    z_spread: int = 0,
) -> list[tuple[int, int, int, int]]:
    # Vein depth follows one of Minecraft's two ore-placement laws:
    #   z_center is None -> genStandardOre1: vein Y uniform in [z_min, z_max].
    #   z_center set     -> genStandardOre2: vein Y triangular about z_center
    #                       (Y = U[0,spread) + U[0,spread) + center - spread),
    #                       MC's lapis law. Result is clamped to [z_min, z_max].
    size_x, size_y, size_z = voxels.shape
    z_max = min(z_max, size_z - 1)
    veins: list[tuple[int, int, int, int]] = []

    for _ in range(vein_count):
        cx = rng.integers(0, size_x)
        cy = rng.integers(0, size_y)
        if z_center is None:
            cz = int(rng.integers(z_min, z_max + 1))
        else:
            cz = int(rng.integers(0, z_spread) + rng.integers(0, z_spread) + z_center - z_spread)
            cz = max(z_min, min(z_max, cz))
        vein_size = rng.integers(vein_size_min, vein_size_max + 1)

        x, y, z = int(cx), int(cy), int(cz)
        placed = 0
        for _ in range(vein_size):
            if 0 <= x < size_x and 0 <= y < size_y and 0 <= z < size_z:
                if voxels[x, y, z] == BLOCK_STONE:
                    voxels[x, y, z] = block_id
                    placed += 1
            axis = rng.integers(0, 3)
            direction = rng.choice([-1, 1])
            if axis == 0:
                x += direction
            elif axis == 1:
                y += direction
            else:
                z += direction
        if placed > 0:
            veins.append((int(cx), int(cy), int(cz), placed))

    return veins


def _place_emerald_ore(
    voxels: np.ndarray,
    *,
    rng: np.random.Generator,
    biome_map: np.ndarray,
    extreme_hills_id: int | None,
    z_min: int = 4,
    z_max: int = 31,
) -> list[tuple[int, int, int, int]]:
    # Minecraft 1.11.2 emerald is unlike every other ore: it generates ONLY in
    # Extreme Hills biomes, as lone single blocks (never veins), with 3-8
    # placement attempts per chunk, Y 4-31. We reproduce that exactly — gate on
    # the extreme-hills biome columns and scatter single ores at MC's per-chunk
    # rate (avg 5.5 attempts per extreme-hills chunk). Returned in the same
    # (x, y, z, n) shape as _place_ore_veins so the stats/metadata path is shared.
    size_x, size_y, size_z = voxels.shape
    z_max = min(z_max, size_z - 1)
    placed: list[tuple[int, int, int, int]] = []
    if extreme_hills_id is None:
        return placed
    columns = np.argwhere(biome_map == extreme_hills_id)  # [K, 2] (x, y)
    if len(columns) == 0:
        return placed
    # MC loops 3-8 times per chunk; over K extreme-hills columns that is
    # ~5.5 attempts per (256-column) chunk worth of that biome.
    attempts = int(round(5.5 * len(columns) / 256.0))
    for _ in range(attempts):
        x, y = (int(v) for v in columns[rng.integers(0, len(columns))])
        z = int(rng.integers(z_min, z_max + 1))
        if voxels[x, y, z] == BLOCK_STONE:
            voxels[x, y, z] = BLOCK_EMERALD_ORE
            placed.append((x, y, z, 1))
    return placed


def _place_gravel_pockets(
    voxels: np.ndarray,
    *,
    rng: np.random.Generator,
    pocket_count: int = 20,
    pocket_size_min: int = 8,
    pocket_size_max: int = 20,
) -> None:
    # Scatter gravel pockets in underground stone.
    size_x, size_y, size_z = voxels.shape
    for _ in range(pocket_count):
        cx = rng.integers(4, size_x - 4)
        cy = rng.integers(4, size_y - 4)
        cz = rng.integers(4, min(size_z // 4, size_z - 4))
        pocket_size = rng.integers(pocket_size_min, pocket_size_max + 1)

        x, y, z = int(cx), int(cy), int(cz)
        for _ in range(pocket_size):
            if 0 <= x < size_x and 0 <= y < size_y and 0 <= z < size_z:
                if voxels[x, y, z] == BLOCK_STONE:
                    voxels[x, y, z] = BLOCK_GRAVEL
            axis = rng.integers(0, 3)
            direction = rng.choice([-1, 1])
            if axis == 0:
                x += direction
            elif axis == 1:
                y += direction
            else:
                z += direction


def _settle_gravity_blocks(voxels: np.ndarray) -> None:
    # Drop any sand/gravel blocks floating above air (e.g. above caves).
    # For each column, extract gravity blocks, remove them, then stack them
    # bottom-up on top of whatever solid is below.  O(X*Y*Z) single pass.
    size_x, size_y, size_z = voxels.shape
    gravity_set = np.zeros(256, dtype=np.bool_)
    for b in GRAVITY_BLOCKS:
        gravity_set[b] = True

    for x in range(size_x):
        for y in range(size_y):
            col = voxels[x, y, :]
            grav_mask = gravity_set[col]
            if not grav_mask.any():
                continue
            # Collect gravity blocks and remove from column.
            grav_blocks = col[grav_mask].copy()
            col[grav_mask] = BLOCK_AIR
            # Re-place them: for each gravity block, find the lowest air
            # above solid ground and stack.
            place_z = 1
            for block in grav_blocks:
                # Find next air-above-solid starting from place_z.
                while place_z < size_z:
                    if col[place_z] == BLOCK_AIR and col[place_z - 1] != BLOCK_AIR:
                        break
                    place_z += 1
                if place_z < size_z:
                    col[place_z] = block
                    place_z += 1


def _place_water_ponds(
    voxels: np.ndarray,
    heightmap: np.ndarray,
    biome_map: np.ndarray = None,
    biome_list: list = None,
    *,
    rng: np.random.Generator,
    pond_count: int = 6,
    radius_min: int = 3,
    radius_max: int = 6,
) -> None:
    # Two-phase water placement:
    #   Phase 1: generate all water body shapes into a heightmap (water_z per column).
    #            Where bodies overlap, flood-fill merges them to the lowest Z.
    #   Phase 2: place water + seal into the voxel grid from the unified heightmap.
    from scipy.ndimage import label

    size_x, size_y, size_z = voxels.shape
    margin = radius_max + 4
    WATER_DEPTH = 3

    # Phase 1: build water heightmap — 0 means no water.
    water_hmap = np.zeros((size_x, size_y), dtype=np.int32)
    water_depth = np.zeros((size_x, size_y), dtype=np.int32)

    for i in range(pond_count):
        cx = int(rng.integers(margin, size_x - margin))
        cy = int(rng.integers(margin, size_y - margin))
        depth = int(rng.integers(2, 4))
        shape_type = int(rng.integers(0, 3))
        columns: set[tuple[int, int]] = set()

        if shape_type == 0:
            radius = int(rng.integers(radius_min, radius_max + 1))
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    if dx * dx + dy * dy <= radius * radius:
                        px, py = cx + dx, cy + dy
                        if 0 <= px < size_x and 0 <= py < size_y:
                            columns.add((px, py))
        elif shape_type == 1:
            # Long meandering channel ≈ a river (MC rivers are a continuous
            # biome feature; this is the closest single-pass approximation).
            length = int(rng.integers(80, 200))
            width = int(rng.integers(2, 4))
            angle = rng.uniform(0, 2 * np.pi)
            wx, wy = float(cx), float(cy)
            for _ in range(length):
                for dx in range(-width, width + 1):
                    for dy in range(-width, width + 1):
                        if dx * dx + dy * dy <= width * width:
                            px, py = int(wx) + dx, int(wy) + dy
                            if 0 <= px < size_x and 0 <= py < size_y:
                                columns.add((px, py))
                wx += np.cos(angle)
                wy += np.sin(angle)
                angle += rng.uniform(-0.3, 0.3)
                wx = np.clip(wx, margin, size_x - margin)
                wy = np.clip(wy, margin, size_y - margin)
        else:
            num_blobs = int(rng.integers(3, 7))
            for _ in range(num_blobs):
                bx = cx + int(rng.integers(-6, 7))
                by = cy + int(rng.integers(-6, 7))
                br = int(rng.integers(2, 5))
                for dx in range(-br, br + 1):
                    for dy in range(-br, br + 1):
                        if dx * dx + dy * dy <= br * br:
                            px, py = bx + dx, by + dy
                            if 0 <= px < size_x and 0 <= py < size_y:
                                columns.add((px, py))

        if not columns:
            continue

        # Water Z = lowest heightmap across the body + rim.
        rim = set()
        for px, py in columns:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nx, ny = px + dx, py + dy
                    if (nx, ny) not in columns and 0 <= nx < size_x and 0 <= ny < size_y:
                        rim.add((nx, ny))
        def _effective_h(px: int, py: int) -> int:
            h = int(heightmap[px, py])
            if 0 <= h < size_z and voxels[px, py, h] == BLOCK_SNOW_LAYER:
                return h - 1
            return h
        wz = min(_effective_h(px, py) for px, py in (columns | rim))

        for px, py in columns:
            if water_hmap[px, py] == 0 or wz < water_hmap[px, py]:
                water_hmap[px, py] = wz
                water_depth[px, py] = depth

    # Merge overlapping regions: connected water columns get the same (lowest) Z.
    labels, num_labels = label(water_hmap > 0)
    for lbl in range(1, num_labels + 1):
        mask = labels == lbl
        lowest = int(water_hmap[mask].min())
        water_hmap[mask] = lowest

    # Phase 2: place water from the unified heightmap.
    water_columns = np.argwhere(water_hmap > 0)
    for px, py in water_columns:
        wz = int(water_hmap[px, py])
        depth = int(water_depth[px, py])
        if depth == 0:
            depth = WATER_DEPTH

        seal_block = BLOCK_STONE
        if biome_map is not None and biome_list is not None:
            seal_block = biome_list[biome_map[px, py]].subsurface_block

        # Seal floor — extend down through air to solid ground.
        floor_z = wz - depth
        for z in range(floor_z, 0, -1):
            if voxels[px, py, z] != BLOCK_AIR:
                break
            voxels[px, py, z] = seal_block

        # Fill water.
        for dz in range(depth):
            z = wz - dz
            if 2 <= z < size_z:
                voxels[px, py, z] = BLOCK_WATER

        # Clear above.
        col_h = int(heightmap[px, py])
        if col_h <= wz + 1:
            for z_above in range(wz + 1, min(wz + 4, size_z)):
                if voxels[px, py, z_above] == BLOCK_AIR:
                    break
                voxels[px, py, z_above] = BLOCK_AIR

    # Seal rim walls.
    rim_mask = np.zeros((size_x, size_y), dtype=np.bool_)
    water_mask = water_hmap > 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.roll(np.roll(water_mask, dx, axis=0), dy, axis=1)
            rim_mask |= shifted & ~water_mask

    rim_coords = np.argwhere(rim_mask)
    for px, py in rim_coords:
        if not (0 <= px < size_x and 0 <= py < size_y):
            continue
        # Find the water Z of the adjacent water column.
        wz = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nx, ny = px + dx, py + dy
                if 0 <= nx < size_x and 0 <= ny < size_y and water_hmap[nx, ny] > 0:
                    if wz == 0 or water_hmap[nx, ny] < wz:
                        wz = int(water_hmap[nx, ny])
        if wz == 0:
            continue

        seal_block = BLOCK_STONE
        if biome_map is not None and biome_list is not None:
            seal_block = biome_list[biome_map[px, py]].subsurface_block

        # Fill rim down to solid ground.
        top_filled = -1
        for wz_fill in range(wz, 0, -1):
            if voxels[px, py, wz_fill] != BLOCK_AIR:
                break
            voxels[px, py, wz_fill] = seal_block
            top_filled = wz_fill

        # Surface block at the top of the fill.
        if top_filled >= 0:
            col_surface_z = int(heightmap[px, py])
            if top_filled > col_surface_z and col_surface_z < size_z:
                surface_block = voxels[px, py, col_surface_z]
                voxels[px, py, top_filled] = surface_block
                voxels[px, py, col_surface_z] = seal_block


def _place_lava_pools(
    voxels: np.ndarray,
    *,
    rng: np.random.Generator,
    pool_count: int = 8,
    radius_min: int = 2,
    radius_max: int = 4,
    z_max: int = 11,
) -> None:
    # Lava pools concentrated near bedrock (z2..11), matching Minecraft, where
    # lava is abundant at the diamond/iron depth (Y<11) — a real hazard the
    # agent meets while mining deep. Each pool seals its floor and rim so the
    # (non-flowing) lava doesn't float or leak.
    size_x, size_y, size_z = voxels.shape
    z_max = min(z_max, size_z - 2)

    for _ in range(pool_count):
        cx = rng.integers(radius_max + 2, size_x - radius_max - 2)
        cy = rng.integers(radius_max + 2, size_y - radius_max - 2)
        cz = rng.integers(2, z_max + 1)
        radius = rng.integers(radius_min, radius_max + 1)

        # Pass 1: seal floor and rim walls so lava doesn't leak.
        for dx in range(-radius - 1, radius + 2):
            for dy in range(-radius - 1, radius + 2):
                px, py = cx + dx, cy + dy
                if not (0 <= px < size_x and 0 <= py < size_y):
                    continue
                dist_sq = dx * dx + dy * dy
                inside = dist_sq <= radius * radius
                rim = not inside and dist_sq <= (radius + 1) * (radius + 1)
                if inside:
                    # Seal floor below lava.
                    if cz > 0 and voxels[px, py, cz - 1] == BLOCK_AIR:
                        voxels[px, py, cz - 1] = BLOCK_STONE
                if rim:
                    # Retaining wall on the rim.
                    if voxels[px, py, cz] == BLOCK_AIR:
                        voxels[px, py, cz] = BLOCK_STONE
                    if cz > 0 and voxels[px, py, cz - 1] == BLOCK_AIR:
                        voxels[px, py, cz - 1] = BLOCK_STONE

        # Pass 2: fill with lava.
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if dx * dx + dy * dy > radius * radius:
                    continue
                px, py = cx + dx, cy + dy
                if not (0 <= px < size_x and 0 <= py < size_y):
                    continue
                if voxels[px, py, cz] == BLOCK_AIR:
                    voxels[px, py, cz] = BLOCK_LAVA


def _place_bedrock(voxels: np.ndarray, *, rng: np.random.Generator) -> None:
    # Minecraft bedrock floor: z0 is always bedrock; z1..4 are a jagged gradient
    # where each block is bedrock with probability (5 - z) / 5 (z1 ~80%, z2 60%,
    # z3 40%, z4 20%), giving MC's classic irregular bottom shell instead of a
    # flat slab. Stamped after terrain fill but before caves/ores/lava — all of
    # which already refuse to overwrite bedrock — so the shell stays intact and
    # the agent can never dig below it.
    size_x, size_y, _ = voxels.shape
    voxels[:, :, 0] = BLOCK_BEDROCK
    for z in range(1, 5):
        prob = (5 - z) / 5.0
        mask = rng.random((size_x, size_y)) < prob
        layer = voxels[:, :, z]
        layer[mask] = BLOCK_BEDROCK


def _generate_biome_heightmap(
    size_x: int, size_y: int, size_z: int,
    biome_map: np.ndarray, biome_list: list,
    *, rng: np.random.Generator,
    blend_radius: int = 6,
) -> np.ndarray:
    # Per-column height driven by the biome's height_offset and amplitude,
    # then smoothed at biome boundaries so terrain transitions are gradual.
    base_height = max(8, size_z // 4)
    base_amplitude = max(4, size_z // 20)
    noise = _fractal_noise_2d((size_x, size_y), rng=rng, octaves=4, base_scale=32)
    noise = (noise - noise.min()) / max(1e-6, noise.max() - noise.min()) - 0.5

    # Vectorized per-biome heightmap.
    offset_lut = np.array([b.height_offset for b in biome_list], dtype=np.float64)
    amp_lut = np.array([b.amplitude for b in biome_list], dtype=np.float64)

    h_offsets = base_height + base_height * offset_lut[biome_map]  # [X, Y]
    amplitudes = base_amplitude * amp_lut[biome_map]               # [X, Y]
    raw = h_offsets + amplitudes * noise

    # Smooth with a box blur so biome boundaries blend gradually. The blur
    # covers every column, so it also softens the noise inside each biome,
    # not only the borders.
    from scipy.ndimage import uniform_filter
    smoothed = uniform_filter(raw, size=blend_radius * 2 + 1, mode="nearest")

    return np.clip(smoothed.astype(np.int32), 4, size_z - 10)


def _compute_blended_biome_map(
    biome_map: np.ndarray, biome_list: list, *, blend_radius: int = 4,
) -> np.ndarray:
    """Return a smoothed biome_map where boundary columns pick the majority
    biome within a small neighborhood, reducing jagged surface-block edges."""
    from scipy.ndimage import uniform_filter
    size_x, size_y = biome_map.shape
    n_biomes = len(biome_list)
    # One-hot encode, blur, then argmax for majority vote.
    one_hot = np.zeros((size_x, size_y, n_biomes), dtype=np.float32)
    for i in range(n_biomes):
        one_hot[:, :, i] = (biome_map == i).astype(np.float32)
    for i in range(n_biomes):
        one_hot[:, :, i] = uniform_filter(one_hot[:, :, i], size=blend_radius * 2 + 1, mode="nearest")
    return np.argmax(one_hot, axis=2).astype(np.int32)


def _fill_biome_terrain(
    voxels: np.ndarray, heightmap: np.ndarray,
    biome_map: np.ndarray, biome_list: list,
) -> None:
    from .biomes import MESA_CLAY_BANDS
    size_x, size_y, size_z = voxels.shape
    voxels[:, :, 0] = BLOCK_BEDROCK

    # Use smoothed biome map for surface blocks so boundaries aren't jagged.
    smooth_biome = _compute_blended_biome_map(biome_map, biome_list)

    # Build per-column block lookups from biome data.
    surface_lut = np.array([b.surface_block for b in biome_list], dtype=np.uint8)
    subsurface_lut = np.array([b.subsurface_block for b in biome_list], dtype=np.uint8)
    filler_lut = np.array([b.filler_block for b in biome_list], dtype=np.uint8)
    is_mesa_lut = np.array([b.name == "mesa" for b in biome_list], dtype=np.bool_)

    surface_blocks = surface_lut[smooth_biome]      # [X, Y]
    subsurface_blocks = subsurface_lut[smooth_biome]
    filler_blocks = filler_lut[smooth_biome]
    is_mesa = is_mesa_lut[smooth_biome]

    # Precompute mesa clay band for each Z.
    mesa_band = np.array([MESA_CLAY_BANDS[z % len(MESA_CLAY_BANDS)] for z in range(size_z)], dtype=np.uint8)

    # Vectorized layer fill.
    for z in range(1, size_z):
        below_surface = z < heightmap    # this column's terrain extends above z
        at_surface = z == heightmap
        near_surface = (z >= heightmap - 2) & below_surface & ~at_surface

        # Deep fill: stone or mesa clay bands.
        deep = below_surface & ~near_surface & ~at_surface
        deep_non_mesa = deep & ~is_mesa
        deep_mesa = deep & is_mesa
        if deep_non_mesa.any():
            voxels[:, :, z][deep_non_mesa] = filler_blocks[deep_non_mesa]
        if deep_mesa.any():
            voxels[:, :, z][deep_mesa] = mesa_band[z]

        if near_surface.any():
            voxels[:, :, z][near_surface] = subsurface_blocks[near_surface]
        if at_surface.any():
            voxels[:, :, z][at_surface] = surface_blocks[at_surface]


def _place_biome_trees(
    voxels: np.ndarray, heightmap: np.ndarray,
    biome_map: np.ndarray, biome_list: list,
    *, rng: np.random.Generator,
) -> None:
    from .biomes import TREE_BLOCKS
    size_x, size_y, size_z = voxels.shape

    # Enforce minimum spacing between all trees so canopies don't overlap.
    tree_occupied = np.zeros((size_x, size_y), dtype=np.bool_)
    SPACING = 4

    for x in range(3, size_x - 3):
        for y in range(3, size_y - 3):
            biome = biome_list[biome_map[x, y]]
            if biome.tree_type == "none" or biome.tree_density <= 0:
                continue
            if rng.random() >= biome.tree_density:
                continue
            # Skip if another tree is too close.
            x0, x1 = max(0, x - SPACING), min(size_x, x + SPACING + 1)
            y0, y1 = max(0, y - SPACING), min(size_y, y + SPACING + 1)
            if tree_occupied[x0:x1, y0:y1].any():
                continue
            surface_z = int(heightmap[x, y])
            if surface_z + biome.tree_height_max + 3 >= size_z:
                continue
            if voxels[x, y, surface_z] == BLOCK_AIR:
                continue
            if voxels[x, y, surface_z] == BLOCK_WATER:
                continue

            log_block, leaf_block = TREE_BLOCKS[biome.tree_type]
            trunk_h = rng.integers(biome.tree_height_min, biome.tree_height_max + 1)

            on_snow = voxels[x, y, surface_z] == BLOCK_SNOW_LAYER
            trunk_base = surface_z if on_snow else surface_z + 1
            trunk_top = trunk_base + trunk_h - 1

            # Trunk.
            for z in range(trunk_base, trunk_top + 1):
                if z < size_z:
                    voxels[x, y, z] = log_block

            # Canopy — shape varies by tree type.
            if biome.tree_type == "mushroom":
                # Two giant mushroom variants (50/50 random):
                #   Red:   wide cap (radius 3) with hanging rim — umbrella shape
                #   Brown: small flat cap (radius 2) with no overhang — table shape
                is_red = rng.random() < 0.5
                cap_block = leaf_block if is_red else BLOCK_HUGE_BROWN_MUSHROOM_CAP
                if is_red:
                    cap_r = 3
                    for dx in range(-cap_r, cap_r + 1):
                        for dy in range(-cap_r, cap_r + 1):
                            if dx * dx + dy * dy > cap_r * cap_r + 1:
                                continue
                            lx, ly = x + dx, y + dy
                            if 0 <= lx < size_x and 0 <= ly < size_y:
                                cz = trunk_top + 1
                                if 0 <= cz < size_z and voxels[lx, ly, cz] == BLOCK_AIR:
                                    voxels[lx, ly, cz] = cap_block
                                # Rim hangs down on edges.
                                edge = abs(dx) >= cap_r - 1 or abs(dy) >= cap_r - 1
                                if edge and 0 <= trunk_top < size_z and voxels[lx, ly, trunk_top] == BLOCK_AIR:
                                    voxels[lx, ly, trunk_top] = cap_block
                else:
                    cap_r = 2
                    for dx in range(-cap_r, cap_r + 1):
                        for dy in range(-cap_r, cap_r + 1):
                            if dx * dx + dy * dy > cap_r * cap_r + 1:
                                continue
                            lx, ly = x + dx, y + dy
                            if 0 <= lx < size_x and 0 <= ly < size_y:
                                cz = trunk_top + 1
                                if 0 <= cz < size_z and voxels[lx, ly, cz] == BLOCK_AIR:
                                    voxels[lx, ly, cz] = cap_block
            elif biome.tree_type == "spruce":
                # Cone shape.
                for dz in range(-1, trunk_h // 2 + 1):
                    cz = trunk_top - dz
                    r = max(1, dz)
                    r = min(r, 3)
                    for dx in range(-r, r + 1):
                        for dy in range(-r, r + 1):
                            if dx * dx + dy * dy > r * r + 1:
                                continue
                            lx, ly = x + dx, y + dy
                            if 0 <= lx < size_x and 0 <= ly < size_y and 0 <= cz < size_z:
                                if voxels[lx, ly, cz] == BLOCK_AIR:
                                    voxels[lx, ly, cz] = leaf_block
            else:
                # Sphere canopy (oak, birch, acacia, dark_oak, jungle).
                canopy_r = 2 if trunk_h < 8 else 3
                for dx in range(-canopy_r, canopy_r + 1):
                    for dy in range(-canopy_r, canopy_r + 1):
                        for dz in range(-canopy_r, canopy_r + 1):
                            if dx * dx + dy * dy + dz * dz > canopy_r * canopy_r + 1:
                                continue
                            lx, ly, lz = x + dx, y + dy, trunk_top + dz
                            if 0 <= lx < size_x and 0 <= ly < size_y and 0 <= lz < size_z:
                                if voxels[lx, ly, lz] == BLOCK_AIR:
                                    voxels[lx, ly, lz] = leaf_block

            tree_occupied[x, y] = True


def _place_biome_vegetation(
    voxels: np.ndarray, heightmap: np.ndarray,
    biome_map: np.ndarray, biome_list: list,
    *, rng: np.random.Generator,
) -> None:
    size_x, size_y, size_z = voxels.shape

    for x in range(size_x):
        for y in range(size_y):
            biome = biome_list[biome_map[x, y]]
            sz = int(heightmap[x, y])
            if sz + 1 >= size_z:
                continue
            if voxels[x, y, sz] == BLOCK_AIR:
                continue
            if sz + 1 >= size_z:
                continue

            on_water = voxels[x, y, sz] == BLOCK_WATER

            # Lily pads go on water — handle before skipping water columns.
            if on_water:
                if voxels[x, y, sz + 1] == BLOCK_AIR:
                    for block_id, density in biome.vegetation:
                        if block_id == BLOCK_LILY_PAD and rng.random() < density:
                            voxels[x, y, sz + 1] = block_id
                            break
                continue

            if voxels[x, y, sz + 1] != BLOCK_AIR:
                continue

            # Vegetation on solid ground.
            for block_id, density in biome.vegetation:
                if block_id == BLOCK_LILY_PAD:
                    continue  # Already handled above.
                if rng.random() < density:
                    on_snow = voxels[x, y, sz] == BLOCK_SNOW_LAYER
                    target_z = sz if on_snow else sz + 1
                    if block_id == BLOCK_CACTUS:
                        if voxels[x, y, sz] != BLOCK_SAND:
                            continue
                        # Stack 1–3 cactus blocks tall.
                        cactus_h = rng.integers(1, 4)
                        for ch in range(cactus_h):
                            cz = target_z + ch
                            if cz < size_z and voxels[x, y, cz] == BLOCK_AIR:
                                voxels[x, y, cz] = BLOCK_CACTUS
                        break
                    if voxels[x, y, target_z] != BLOCK_AIR and voxels[x, y, target_z] != BLOCK_SNOW_LAYER:
                        continue
                    voxels[x, y, target_z] = block_id
                    break


# ---------------------------------------------------------------------------
# Passive-mob spawn at world-gen (Minecraft 1.11.2 chunk-load convention).
# ---------------------------------------------------------------------------
# MC 1.11.2 places passive packs once at chunk generation, ~1 in 10 chunks.
# Each pack picks a random species from the chunk's biome's spawnable list,
# then drops 4 mob members within ~5 blocks of a center column whose surface
# block accepts the species.  These positions stick for the lifetime of the
# world — passive mobs do not despawn in vanilla.  We mirror that here:
# packs are stamped into source-world metadata and consumed by the env at
# init time to populate `MobStorage`.
#
# Output: source-space spawn records consumed by DiamondMobRuntime:
# reset seeding copies them into the environment-owned actor templates.
#
#     {"sx": int, "sy": int, "sz": int, "species_id": int}
#
# The module constants below match MC defaults; raise the pack chance or pack
# sizes there for denser herds.

_PASSIVE_PACK_CHUNK_SIZE = 16             # MC chunk = 16x16 columns
_PASSIVE_PACK_CHANCE = 0.10               # ~1 in 10 chunks gets a pack
_PASSIVE_PACK_RADIUS = 5                  # members fan out within ±5 blocks
_PASSIVE_PACK_DEFAULT_SIZE = 4            # MC herd size for cow/pig/sheep/...
_PASSIVE_PACK_RABBIT_SIZE = 3             # rabbits spawn in slightly smaller groups
_PASSIVE_PACK_OCELOT_RATE = 1.0 / 3.0     # MC: ocelots have a 1/3 spawn chance vs other animals


def _surface_block_accepts_species(
    species_name: str, surface_block_id: int,
) -> bool:
    # MC 1.11.2 floor-block requirement, per the wiki spawn page.  Names
    # must match warpcraft/env/diamond/mob_catalog.py.  Anything not listed gets
    # the default "grass block only" rule.
    if species_name == "mooshroom":
        return surface_block_id == BLOCK_MYCELIUM
    if species_name == "rabbit":
        # Rabbits accept grass / sand / snow, and the snow layer and podzol
        # that cover cold and mega taiga.  BIOME_ICE_PLAINS /
        # BIOME_ICE_SPIKES set surface_block=BLOCK_SNOW.
        return surface_block_id in (BLOCK_GRASS, BLOCK_SAND, BLOCK_SNOW, BLOCK_SNOW_LAYER, BLOCK_PODZOL)
    if species_name == "wolf":
        # Wolves live in the taigas, whose ground is grass, snow layer (cold
        # taiga) or podzol (mega taiga); grass alone left the two taigas that
        # list only wolves and rabbits without either.
        return surface_block_id in (BLOCK_GRASS, BLOCK_SNOW_LAYER, BLOCK_PODZOL)
    # Default: require grass.  Cow/pig/sheep/chicken/horse all need it.
    return surface_block_id == BLOCK_GRASS


def _resolve_species_ids(catalog) -> dict[str, int]:
    return {spec.name: int(spec.species_id) for spec in catalog}


def _place_passive_mob_packs(
    voxels: np.ndarray,
    heightmap: np.ndarray,
    biome_map: np.ndarray,
    biome_list: list,
    *,
    rng: np.random.Generator,
    catalog,
) -> list[dict]:
    """Pack-spawn passive mobs at world-gen time, MC 1.11.2 style.

    Returns a list of mob spawn records — one entry per individual mob,
    not per pack — ready to drop into source-world metadata.  Pack
    members are placed within ±_PASSIVE_PACK_RADIUS of the rolled
    pack-center column; each member's column must individually pass the
    floor-block check for its species (so a herd straddling a sand →
    grass boundary won't push cows onto sand).
    """
    size_x, size_y, _ = voxels.shape
    species_ids = _resolve_species_ids(catalog)
    placements: list[dict] = []

    n_chunks_x = size_x // _PASSIVE_PACK_CHUNK_SIZE
    n_chunks_y = size_y // _PASSIVE_PACK_CHUNK_SIZE
    for cx in range(n_chunks_x):
        for cy in range(n_chunks_y):
            if rng.random() >= _PASSIVE_PACK_CHANCE:
                continue
            # Pick the chunk-center column's biome and use its allowlist —
            # picking a single biome per chunk avoids splitting packs
            # across biome boundaries.
            center_x = cx * _PASSIVE_PACK_CHUNK_SIZE + _PASSIVE_PACK_CHUNK_SIZE // 2
            center_y = cy * _PASSIVE_PACK_CHUNK_SIZE + _PASSIVE_PACK_CHUNK_SIZE // 2
            biome = biome_list[biome_map[center_x, center_y]]
            if not biome.passive_mobs:
                continue
            species_name = str(rng.choice(biome.passive_mobs))
            if species_name not in species_ids:
                continue
            # MC's ocelot 1/3 rate: roll an extra gate when ocelot is picked.
            if species_name == "ocelot" and rng.random() >= _PASSIVE_PACK_OCELOT_RATE:
                continue
            species_id = species_ids[species_name]
            pack_size = _PASSIVE_PACK_RABBIT_SIZE if species_name == "rabbit" else _PASSIVE_PACK_DEFAULT_SIZE
            for _ in range(pack_size):
                ox = int(rng.integers(-_PASSIVE_PACK_RADIUS, _PASSIVE_PACK_RADIUS + 1))
                oy = int(rng.integers(-_PASSIVE_PACK_RADIUS, _PASSIVE_PACK_RADIUS + 1))
                mx = center_x + ox
                my = center_y + oy
                if not (0 <= mx < size_x and 0 <= my < size_y):
                    continue
                surface_z = int(heightmap[mx, my])
                if surface_z + 2 >= voxels.shape[2]:
                    continue
                surface_block = int(voxels[mx, my, surface_z])
                if not _surface_block_accepts_species(species_name, surface_block):
                    continue
                # Need 2 air blocks above the surface for the mob's AABB.
                if voxels[mx, my, surface_z + 1] != BLOCK_AIR:
                    continue
                if voxels[mx, my, surface_z + 2] != BLOCK_AIR:
                    continue
                placements.append({
                    "sx": int(mx),
                    "sy": int(my),
                    "sz": int(surface_z + 1),
                    "species_id": species_id,
                    "species_name": species_name,
                })
    return placements


def _place_boundary_wall(voxels: np.ndarray, *, border: int = 4, clearance: int = 10) -> None:
    # Seal the perimeter with a bedrock band. Each edge column clears the
    # nearby terrain by `clearance`, clipped to the available vertical extent.
    # `border` controls thickness; collision behavior still follows movement policy.
    from scipy.ndimage import maximum_filter

    size_x, size_y, size_z = voxels.shape
    occ = voxels != BLOCK_AIR
    has_any = occ.any(axis=2)
    # Highest non-air z per column (0 where the column is empty).
    colmax = np.where(
        has_any, size_z - 1 - occ[:, :, ::-1].argmax(axis=2), 0
    ).astype(np.int32)
    # Tallest voxel within a local neighborhood of each column (≈ border + 8
    # blocks each way), so the wall clears the ground right next to it.
    nearby = maximum_filter(colmax, size=2 * border + 9, mode="nearest")
    wall_top = np.clip(nearby + clearance + 1, 0, size_z)  # exclusive z end per column

    edge = np.zeros((size_x, size_y), dtype=bool)
    edge[:border, :] = True
    edge[-border:, :] = True
    edge[:, :border] = True
    edge[:, -border:] = True
    for x, y in np.argwhere(edge):
        voxels[x, y, : int(wall_top[x, y])] = BLOCK_BEDROCK


def generate_diamond_world(
    *,
    seed: int | None = None,
    size: tuple[int, int, int] = (1024, 1024, 256),
) -> SourceWorld:
    from .biomes import generate_biome_map

    rng = np.random.default_rng(seed)
    size_x, size_y, size_z = size
    voxels = np.zeros((size_x, size_y, size_z), dtype=np.uint8)

    # Step 1: biome-aware terrain.
    biome_map, biome_list = generate_biome_map(size_x, size_y, rng=rng)
    heightmap = _generate_biome_heightmap(size_x, size_y, size_z, biome_map, biome_list, rng=rng)
    _fill_biome_terrain(voxels, heightmap, biome_map, biome_list)
    # MC jagged bedrock shell (z0..4). Before caves/ores/lava so they preserve it.
    _place_bedrock(voxels, rng=rng)

    # Step 2: cave carving (before ores so caves expose ore on walls).
    area_factor = (size_x * size_y) / (128 * 128)
    _carve_caves(
        voxels, heightmap, rng=rng,
        num_worms=int(30 * area_factor),
    )

    # Step 3: gravel pockets underground.
    _place_gravel_pockets(voxels, rng=rng, pocket_count=int(20 * area_factor))

    # Step 3b: settle floating sand/gravel above caves.
    _settle_gravity_blocks(voxels)

    # Step 4: ore veins — reference authoring targets (see header). vein_count
    # = mc_count_per_chunk * 64 * area_factor, since num_chunks = 64 * area_factor.
    coal_veins = _place_ore_veins(
        voxels, rng=rng, block_id=BLOCK_COAL_ORE,
        z_min=4, z_max=128,
        vein_count=int(1280 * area_factor), vein_size_min=8, vein_size_max=17,
    )  # MC: 20/chunk, size 17, Y 0..128
    iron_veins = _place_ore_veins(
        voxels, rng=rng, block_id=BLOCK_IRON_ORE,
        z_min=4, z_max=64,
        vein_count=int(1280 * area_factor), vein_size_min=4, vein_size_max=9,
    )  # MC: 20/chunk, size 9, Y 0..64
    gold_veins = _place_ore_veins(
        voxels, rng=rng, block_id=BLOCK_GOLD_ORE,
        z_min=4, z_max=32,
        vein_count=int(128 * area_factor), vein_size_min=4, vein_size_max=9,
    )  # MC: 2/chunk, size 9, Y 0..32
    redstone_veins = _place_ore_veins(
        voxels, rng=rng, block_id=BLOCK_REDSTONE_ORE,
        z_min=4, z_max=16,
        vein_count=int(512 * area_factor), vein_size_min=4, vein_size_max=8,
    )  # MC: 8/chunk, size 8, Y 0..16
    lapis_veins = _place_ore_veins(
        voxels, rng=rng, block_id=BLOCK_LAPIS_ORE,
        z_min=4, z_max=31, z_center=16, z_spread=16,
        vein_count=int(64 * area_factor), vein_size_min=3, vein_size_max=7,
    )  # MC: 1/chunk, size 7, triangular Y (center 16, spread 16)
    extreme_hills_id = next(
        (i for i, b in enumerate(biome_list) if b.name == "extreme_hills"), None
    )
    emerald_veins = _place_emerald_ore(
        voxels, rng=rng, biome_map=biome_map, extreme_hills_id=extreme_hills_id,
    )  # MC: Extreme Hills only, lone blocks, 3-8/chunk, Y 4..31
    diamond_veins = _place_ore_veins(
        voxels, rng=rng, block_id=BLOCK_DIAMOND_ORE,
        z_min=4, z_max=16,
        vein_count=int(64 * area_factor), vein_size_min=4, vein_size_max=8,
    )  # MC: 1/chunk, size 8, Y 0..16

    granite_veins = _place_ore_veins(
        voxels, rng=rng, block_id=BLOCK_GRANITE,
        z_min=4, z_max=80,
        vein_count=int(640 * area_factor), vein_size_min=16, vein_size_max=33,
    )  # MC: 10/chunk, size 33, Y 0..80
    diorite_veins = _place_ore_veins(
        voxels, rng=rng, block_id=BLOCK_DIORITE,
        z_min=4, z_max=80,
        vein_count=int(640 * area_factor), vein_size_min=16, vein_size_max=33,
    )  # MC: 10/chunk, size 33, Y 0..80
    andesite_veins = _place_ore_veins(
        voxels, rng=rng, block_id=BLOCK_ANDESITE,
        z_min=4, z_max=80,
        vein_count=int(640 * area_factor), vein_size_min=16, vein_size_max=33,
    )  # MC: 10/chunk, size 33, Y 0..80

    # Step 5: water ponds on surface + lava pools underground.
    # Water: more lakes/rivers, toward MC's ~1/4-chunk lake density.
    _place_water_ponds(voxels, heightmap, biome_map, biome_list, rng=rng, pond_count=int(12 * area_factor))
    # Lava: abundant near bedrock (z2..11), matching MC's deep-lava prevalence.
    _place_lava_pools(voxels, rng=rng, pool_count=int(40 * area_factor))

    # Step 6: biome-aware trees.
    _place_biome_trees(voxels, heightmap, biome_map, biome_list, rng=rng)

    # Step 7: biome-aware vegetation + snow cover.
    _place_biome_vegetation(voxels, heightmap, biome_map, biome_list, rng=rng)

    # Step 7b: bedrock boundary wall (after trees/veg so it overtops them) — stops
    # agents walking off the map edge into the void (negative player z).
    _place_boundary_wall(voxels)

    # Step 8: passive-mob packs (MC 1.11.2 chunk-load convention).
    # Done last so the surface-block check sees the final terrain (post
    # vegetation/snow) and packs only land where the AABB actually fits.
    from warpcraft.env.diamond.mob_catalog import DIAMOND_MOB_CATALOG
    mob_positions = _place_passive_mob_packs(
        voxels, heightmap, biome_map, biome_list,
        rng=rng, catalog=DIAMOND_MOB_CATALOG,
    )

    # Log ore and cave stats.
    cave_air = int(np.sum((voxels == BLOCK_AIR) & (np.arange(size_z)[None, None, :] < heightmap[:, :, None] - 1)))
    all_veins = [
        ("coal", coal_veins), ("iron", iron_veins), ("gold", gold_veins),
        ("redstone", redstone_veins), ("lapis", lapis_veins),
        ("emerald", emerald_veins), ("diamond", diamond_veins),
        ("granite", granite_veins), ("diorite", diorite_veins),
        ("andesite", andesite_veins),
    ]
    water_count = int(np.count_nonzero(voxels == BLOCK_WATER))
    lava_count = int(np.count_nonzero(voxels == BLOCK_LAVA))
    print(f"[diamond_world_gen] caves: {cave_air:,} air blocks carved")
    print(f"[diamond_world_gen] water: {water_count} blocks")
    print(f"[diamond_world_gen] lava: {lava_count} blocks")
    for name, veins in all_veins:
        total_blocks = sum(n for _, _, _, n in veins)
        print(f"[diamond_world_gen] {name}: {len(veins)} veins, {total_blocks} blocks")

    # Mob spawn summary (per species histogram).
    if mob_positions:
        from collections import Counter
        species_hist = Counter(m["species_name"] for m in mob_positions)
        print(f"[diamond_world_gen] passive_mobs: {len(mob_positions)} total")
        for species, n in sorted(species_hist.items()):
            print(f"  {species:10s} x{n}")
    else:
        print("[diamond_world_gen] passive_mobs: 0 (no biomes rolled a pack)")

    metadata = {
        "generator": "diamond_world_gen",
        "seed": seed,
        "heightmap_base": 28,
        "heightmap_amplitude": 8,
        "cave_air_blocks": cave_air,
        "mob_positions": mob_positions,
    }
    for name, veins in all_veins:
        metadata[f"{name}_veins"] = [(x, y, z, n) for x, y, z, n in veins]

    return SourceWorld(
        voxels=voxels,
        origin_x=0,
        origin_y=0,
        origin_z=0,
        metadata=metadata,
    )
