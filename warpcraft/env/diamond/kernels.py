# Diamond-environment step kernel: crafting, tool-gated mining, and milestones.
#
# This kernel extends the standard engine step with survival-crafting mechanics:
#
#   standard movement + collision
#       |
#       v
#   tool-gated block breaking (check equipped tool vs block hardness)
#       |
#       v
#   block drop -> inventory (e.g., stone drops cobblestone)
#       |
#       v
#   craft / smelt / equip action processing
#       |
#       v
#   milestone reward check
import warp as wp
from warpcraft.engine.fluid_pipeline import FluidFloodRequests

from warpcraft.engine.constants import (
    BLOCK_ACACIA_LOG,
    BLOCK_AIR,
    BLOCK_ANDESITE,
    BLOCK_BEDROCK,
    BLOCK_BIRCH_LOG,
    BLOCK_COARSE_DIRT,
    BLOCK_COBBLESTONE,
    BLOCK_COAL_ORE,
    BLOCK_DIORITE,
    BLOCK_GRANITE,
    BLOCK_CRAFTING_TABLE,
    BLOCK_DARK_OAK_LOG,
    BLOCK_DIAMOND_ORE,
    BLOCK_DIRT,
    BLOCK_FURNACE,
    BLOCK_GRASS,
    BLOCK_IRON_ORE,
    BLOCK_JUNGLE_LOG,
    BLOCK_LAVA,
    BLOCK_MYCELIUM,
    BLOCK_PLANKS,
    BLOCK_PODZOL,
    BLOCK_SPRUCE_LOG,
    BLOCK_STONE,
    BLOCK_WATER,
    BLOCK_WOOD,
    INVENTORY_SIZE,
    ITEM_STICK,
    ITEM_WOODEN_PICKAXE,
    ITEM_STONE_PICKAXE,
    ITEM_IRON_PICKAXE,
    ITEM_IRON_INGOT,
    ITEM_DIAMOND,
    SIMULATION_DT,
)
from warpcraft.engine.contracts import ActionChannel, InteractAction, LocomotionAction, RenderDirtyState
from .actions import CraftAction
from warpcraft.engine.light_propagation import cave_light_radius_for_break, recompute_cave_light_for_edit
from warpcraft.engine.kernel_components import (
    BlockRules,
    EpisodeState,
    MovementParams,
    PlayerState,
    SlidingWindowState,
    WorldLayout,
    WorldStorage,
)
from warpcraft.engine.material_tables import DRAWTYPE_XCROSS
from warpcraft.engine.grid_access import get_block_by_window_coords, get_placed_by_window_coords
from warpcraft.engine.grid_types import grid_coord, grid_shape, window_placed_view, window_voxel_view
from warpcraft.engine.interaction_kernels import choose_relaxed_place_target, interaction_direction, interaction_eye
from warpcraft.engine.persistent_edit_kernels import apply_window_edit
from warpcraft.engine.push_gravity_kernels import block_is_gravity_affected, resolve_settled_block_coord, settle_gravity_affected_blocks_above_coord
from warpcraft.engine.raycast_dda import raycast_for_interaction_normalized
from warpcraft.engine.minecraft.movement_kernels import apply_fall_damage
from warpcraft.engine.runtime_kernels import (
    advance_standard_mechanics,
    advance_day_night_clock,
    episode_reset_requested,
    begin_standard_step,
    finalize_standard_step,
)
from warpcraft.engine.runtime_packets import InteractionResult, StepState


MILESTONE_LOG = 0
MILESTONE_PLANKS = 1
MILESTONE_STICK = 2
MILESTONE_CRAFTING_TABLE = 3
MILESTONE_WOODEN_PICKAXE = 4
MILESTONE_COBBLESTONE = 5
MILESTONE_STONE_PICKAXE = 6
MILESTONE_IRON_ORE = 7
MILESTONE_FURNACE = 8
MILESTONE_IRON_INGOT = 9
MILESTONE_IRON_PICKAXE = 10
MILESTONE_DIAMOND = 11
NUM_MILESTONES = 12

MILESTONE_REWARD = 1.0
# The health term is diamond_env's HealthReward: 0.01 times the change in
# health measured as a fraction of full health (diamond_env divides MineRL's
# life by 20). Player health here is already that fraction, 1.0 at reset, so
# the coefficient carries over unchanged.
HEALTH_REWARD_SCALE = 0.01


TOOL_HAND = 0
TOOL_WOODEN = 1
TOOL_STONE = 2
TOOL_IRON = 3


WORKSTATION_PROXIMITY_SQ = 16
MAX_WORKSTATIONS = 16


R_TYPE = 0
R_NEED_TABLE = 1
R_NEED_FURNACE = 2
R_INGR1_ID = 3
R_INGR1_COUNT = 4
R_INGR2_ID = 5
R_INGR2_COUNT = 6
R_RESULT_ID = 7
R_RESULT_COUNT = 8
R_MILESTONE_ID = 9
RECIPE_COLS = 10


@wp.func
def get_equipped_tool_tier(player: PlayerState, world: int) -> int:
    selected = player.selected_block[world]
    if selected == ITEM_WOODEN_PICKAXE:
        return TOOL_WOODEN
    if selected == ITEM_STONE_PICKAXE:
        return TOOL_STONE
    if selected == ITEM_IRON_PICKAXE:
        return TOOL_IRON
    return TOOL_HAND


@wp.func
def get_required_tool_tier(block_id: int) -> int:
    if (
        block_id == BLOCK_STONE
        or block_id == BLOCK_COBBLESTONE
        or block_id == BLOCK_COAL_ORE
        or block_id == BLOCK_GRANITE
        or block_id == BLOCK_DIORITE
        or block_id == BLOCK_ANDESITE
    ):
        return TOOL_WOODEN
    if block_id == BLOCK_IRON_ORE:
        return TOOL_STONE
    if block_id == BLOCK_DIAMOND_ORE:
        return TOOL_IRON
    return TOOL_HAND


@wp.func
def get_block_drop(block_id: int) -> int:
    if (
        block_id == BLOCK_STONE
        or block_id == BLOCK_GRANITE
        or block_id == BLOCK_DIORITE
        or block_id == BLOCK_ANDESITE
    ):
        return BLOCK_COBBLESTONE
    if block_id == BLOCK_DIAMOND_ORE:
        return ITEM_DIAMOND
    # All log variants drop oak wood (universal plank ingredient).
    if block_id == BLOCK_BIRCH_LOG or block_id == BLOCK_SPRUCE_LOG or block_id == BLOCK_JUNGLE_LOG or block_id == BLOCK_ACACIA_LOG or block_id == BLOCK_DARK_OAK_LOG:
        return BLOCK_WOOD
    # Dirt-family surface blocks all drop plain dirt (matches vanilla
    # Minecraft without Silk Touch) so the agent accumulates into the single
    # BLOCK_DIRT inventory slot consumed by PLACE_DIRT.
    if (
        block_id == BLOCK_GRASS
        or block_id == BLOCK_COARSE_DIRT
        or block_id == BLOCK_PODZOL
        or block_id == BLOCK_MYCELIUM
    ):
        return BLOCK_DIRT
    # Most blocks drop themselves.
    return block_id


@wp.func
def check_milestone(
    milestones: wp.array2d(dtype=wp.uint8),
    episode: EpisodeState,
    player: PlayerState,
    world: int,
    item_id: int,
) -> None:
    # Check if obtaining this item triggers a milestone reward.
    milestone_idx = -1
    if item_id == BLOCK_WOOD:
        milestone_idx = MILESTONE_LOG
    elif item_id == BLOCK_PLANKS:
        milestone_idx = MILESTONE_PLANKS
    elif item_id == ITEM_STICK:
        milestone_idx = MILESTONE_STICK
    elif item_id == BLOCK_CRAFTING_TABLE:
        milestone_idx = MILESTONE_CRAFTING_TABLE
    elif item_id == ITEM_WOODEN_PICKAXE:
        milestone_idx = MILESTONE_WOODEN_PICKAXE
    elif item_id == BLOCK_COBBLESTONE:
        milestone_idx = MILESTONE_COBBLESTONE
    elif item_id == ITEM_STONE_PICKAXE:
        milestone_idx = MILESTONE_STONE_PICKAXE
    elif item_id == BLOCK_IRON_ORE:
        milestone_idx = MILESTONE_IRON_ORE
    elif item_id == BLOCK_FURNACE:
        milestone_idx = MILESTONE_FURNACE
    elif item_id == ITEM_IRON_INGOT:
        milestone_idx = MILESTONE_IRON_INGOT
    elif item_id == ITEM_IRON_PICKAXE:
        milestone_idx = MILESTONE_IRON_PICKAXE
    elif item_id == ITEM_DIAMOND:
        milestone_idx = MILESTONE_DIAMOND

    if milestone_idx >= 0:
        if milestones[world, milestone_idx] == wp.uint8(0):
            milestones[world, milestone_idx] = wp.uint8(1)
            episode.reward[world] = episode.reward[world] + MILESTONE_REWARD
            player.score[world] = player.score[world] + MILESTONE_REWARD


@wp.func
def is_near_workstation_type(
    ws: wp.array3d(dtype=wp.int32),
    ws_count: wp.array(dtype=wp.int32),
    world: int,
    state: StepState,
    sliding: SlidingWindowState,
    block_type: int,
) -> int:
    # Check proximity to any placed workstation of the given type.
    # ws stores source-world coords; convert player window-local to source-world.
    total = ws_count[world]
    n = wp.min(total, MAX_WORKSTATIONS)
    px = int(state.pos_x) + sliding.window_origin_x[world]
    py = int(state.pos_y) + sliding.window_origin_y[world]
    pz = int(state.pos_z)
    for i in range(MAX_WORKSTATIONS):
        if i >= n:
            return 0
        if ws[world, i, 3] == block_type:
            dx = px - ws[world, i, 0]
            dy = py - ws[world, i, 1]
            dz = pz - ws[world, i, 2]
            if dx * dx + dy * dy + dz * dz <= WORKSTATION_PROXIMITY_SQ:
                return 1
    return 0


@wp.func
def add_workstation(
    ws: wp.array3d(dtype=wp.int32),
    ws_count: wp.array(dtype=wp.int32),
    world: int,
    x: int,
    y: int,
    z: int,
    block_type: int,
) -> None:
    total = ws_count[world]
    idx = total % MAX_WORKSTATIONS
    ws[world, idx, 0] = x
    ws[world, idx, 1] = y
    ws[world, idx, 2] = z
    ws[world, idx, 3] = block_type
    ws_count[world] = total + 1


@wp.func
def remove_workstation(
    ws: wp.array3d(dtype=wp.int32),
    ws_count: wp.array(dtype=wp.int32),
    world: int,
    x: int,
    y: int,
    z: int,
) -> None:
    # Remove the first entry matching (x, y, z) by swapping with the last.
    total = ws_count[world]
    n = wp.min(total, MAX_WORKSTATIONS)
    for i in range(MAX_WORKSTATIONS):
        if i >= n:
            return
        if ws[world, i, 0] == x and ws[world, i, 1] == y and ws[world, i, 2] == z:
            last = n - 1
            if i != last:
                ws[world, i, 0] = ws[world, last, 0]
                ws[world, i, 1] = ws[world, last, 1]
                ws[world, i, 2] = ws[world, last, 2]
                ws[world, i, 3] = ws[world, last, 3]
            ws[world, last, 0] = 0
            ws[world, last, 1] = 0
            ws[world, last, 2] = 0
            ws[world, last, 3] = 0
            ws_count[world] = total - 1
            return


def build_recipe_table() -> list[list[int]]:
    # Build the recipe lookup table indexed by CraftAction enum value.
    # Each row is [type, need_table, need_furnace, ingr1_id, ingr1_count,
    #              ingr2_id, ingr2_count, result_id, result_count, milestone_id]
    # type: 0=noop, 1=craft, 2=place_select, 3=equip
    NONE = 0
    T = [NONE] * RECIPE_COLS
    rows = [
        list(T),  # 0: NOOP
        [1, 0, 0,  BLOCK_WOOD, 1,      NONE, 0,  BLOCK_PLANKS, 4,          BLOCK_PLANKS],          # 1: CRAFT_PLANKS
        [1, 0, 0,  BLOCK_PLANKS, 2,    NONE, 0,  ITEM_STICK, 4,            ITEM_STICK],            # 2: CRAFT_STICK
        [1, 0, 0,  BLOCK_PLANKS, 4,    NONE, 0,  BLOCK_CRAFTING_TABLE, 1,  BLOCK_CRAFTING_TABLE],  # 3: CRAFT_CRAFTING_TABLE
        [2, 0, 0,  NONE, 0,            NONE, 0,  BLOCK_CRAFTING_TABLE, 0,  NONE],                  # 4: PLACE_CRAFTING_TABLE
        [1, 1, 0,  BLOCK_PLANKS, 3,    ITEM_STICK, 2,  ITEM_WOODEN_PICKAXE, 1,  ITEM_WOODEN_PICKAXE],  # 5: CRAFT_WOODEN_PICKAXE
        [1, 1, 0,  BLOCK_COBBLESTONE, 3, ITEM_STICK, 2, ITEM_STONE_PICKAXE, 1, ITEM_STONE_PICKAXE],   # 6: CRAFT_STONE_PICKAXE
        [1, 1, 0,  ITEM_IRON_INGOT, 3, ITEM_STICK, 2,  ITEM_IRON_PICKAXE, 1,  ITEM_IRON_PICKAXE],    # 7: CRAFT_IRON_PICKAXE
        [1, 1, 0,  BLOCK_COBBLESTONE, 8, NONE, 0,  BLOCK_FURNACE, 1,       BLOCK_FURNACE],         # 8: CRAFT_FURNACE
        [2, 0, 0,  NONE, 0,            NONE, 0,  BLOCK_FURNACE, 0,         NONE],                  # 9: PLACE_FURNACE
        [1, 0, 1,  BLOCK_IRON_ORE, 1,  BLOCK_COAL_ORE, 1,  ITEM_IRON_INGOT, 1,  ITEM_IRON_INGOT], # 10: SMELT_IRON_INGOT
        [3, 0, 0,  ITEM_WOODEN_PICKAXE, 1, NONE, 0,  ITEM_WOODEN_PICKAXE, 0,  NONE],              # 11: EQUIP_WOODEN_PICKAXE
        [3, 0, 0,  ITEM_STONE_PICKAXE, 1,  NONE, 0,  ITEM_STONE_PICKAXE, 0,   NONE],              # 12: EQUIP_STONE_PICKAXE
        [3, 0, 0,  ITEM_IRON_PICKAXE, 1,   NONE, 0,  ITEM_IRON_PICKAXE, 0,    NONE],              # 13: EQUIP_IRON_PICKAXE
        [3, 0, 0,  NONE, 0,            NONE, 0,  NONE, 0,                  NONE],                  # 14: EQUIP_HAND
        [2, 0, 0,  NONE, 0,            NONE, 0,  BLOCK_DIRT, 0,             NONE],                  # 15: PLACE_DIRT
    ]
    return rows


@wp.func
def try_craft(
    player: PlayerState,
    milestones: wp.array2d(dtype=wp.uint8),
    episode: EpisodeState,
    world: int,
    craft_action: int,
    state: StepState,
    sliding: SlidingWindowState,
    ws: wp.array3d(dtype=wp.int32),
    ws_count: wp.array(dtype=wp.int32),
    recipes: wp.array2d(dtype=wp.int32),
) -> None:
    # Table-driven craft/equip/place — uniform code path, minimal branching.
    rtype = recipes[craft_action, R_TYPE]
    if rtype == 0:
        return

    # Equip: set selected_block if item is in inventory (or hand=0).
    if rtype == 3:
        equip_id = recipes[craft_action, R_RESULT_ID]
        need_id = recipes[craft_action, R_INGR1_ID]
        if equip_id == 0 or (need_id > 0 and player.inventory[world, need_id] >= 1):
            player.selected_block[world] = equip_id
        return

    # Place-select: set selected_block to the placeable block.
    if rtype == 2:
        place_id = recipes[craft_action, R_RESULT_ID]
        if place_id > 0 and player.inventory[world, place_id] >= 1:
            player.selected_block[world] = place_id
        return

    # Craft: check workstation proximity, ingredients, then deduct/add.
    if recipes[craft_action, R_NEED_TABLE] != 0:
        if is_near_workstation_type(ws, ws_count, world, state, sliding, BLOCK_CRAFTING_TABLE) == 0:
            return
    if recipes[craft_action, R_NEED_FURNACE] != 0:
        if is_near_workstation_type(ws, ws_count, world, state, sliding, BLOCK_FURNACE) == 0:
            return

    i1 = recipes[craft_action, R_INGR1_ID]
    c1 = recipes[craft_action, R_INGR1_COUNT]
    i2 = recipes[craft_action, R_INGR2_ID]
    c2 = recipes[craft_action, R_INGR2_COUNT]

    if i1 > 0 and player.inventory[world, i1] < c1:
        return
    if i2 > 0 and player.inventory[world, i2] < c2:
        return

    # Deduct ingredients.
    if i1 > 0:
        player.inventory[world, i1] = player.inventory[world, i1] - c1
    if i2 > 0:
        player.inventory[world, i2] = player.inventory[world, i2] - c2

    # Add result.
    rid = recipes[craft_action, R_RESULT_ID]
    rc = recipes[craft_action, R_RESULT_COUNT]
    if rid > 0 and rc > 0:
        player.inventory[world, rid] = player.inventory[world, rid] + rc

    # Milestone check.
    mid = recipes[craft_action, R_MILESTONE_ID]
    if mid > 0:
        check_milestone(milestones, episode, player, world, mid)


@wp.func
def perform_diamond_interaction(
    storage: WorldStorage,
    materials: BlockRules,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    world: int,
    interact: int,
    state: StepState,
) -> InteractionResult:
    # Single-raycast block interaction with tool-tier gating baked in.
    # Eliminates the double raycast of the original pre-check + engine interact.
    result = InteractionResult()
    result.dirty = 0
    result.did_break = 0
    result.did_place = 0
    result.broken_block = BLOCK_AIR
    result.broken_was_placed = 0
    result.broken_x = 0
    result.broken_y = 0
    result.broken_z = 0

    if interact == int(InteractAction.NOOP):
        return result

    window = window_voxel_view(
        storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    eye = interaction_eye(state, movement)
    direction = interaction_direction(state)
    hit = raycast_for_interaction_normalized(window, world, eye, direction, movement.max_interact_distance, shape, materials.drawtype, materials.aabb_min, materials.aabb_max)
    if hit.valid == 0:
        return result

    if interact == int(InteractAction.BREAK_BLOCK):
        hit_coord = grid_coord(hit.bx, hit.by, hit.bz)
        target_block = get_block_by_window_coords(window, world, hit_coord, shape)
        if target_block == BLOCK_BEDROCK or target_block == BLOCK_WATER or target_block == BLOCK_LAVA:
            return result
        # Tool-tier gate.
        tool_tier = get_equipped_tool_tier(player, world)
        if tool_tier < get_required_tool_tier(target_block):
            return result
        placed_view = window_placed_view(
            storage.placed_mask, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py,
        )
        result.dirty = 1
        result.did_break = 1
        result.broken_block = target_block
        result.broken_was_placed = get_placed_by_window_coords(placed_view, world, hit_coord, shape)
        result.broken_x = hit.bx
        result.broken_y = hit.by
        result.broken_z = hit.bz
        apply_window_edit(storage, sliding, geometry, world, hit_coord, BLOCK_AIR, 0)
        above_z = hit.bz + 1
        if above_z < geometry.window_z:
            above_coord = grid_coord(hit.bx, hit.by, above_z)
            above_block = get_block_by_window_coords(window, world, above_coord, shape)
            if above_block != BLOCK_AIR and int(materials.drawtype[above_block]) == DRAWTYPE_XCROSS:
                apply_window_edit(storage, sliding, geometry, world, above_coord, BLOCK_AIR, 0)
        return result

    # Place path — inlined to capture placed coordinates for workstation tracking.
    if interact == int(InteractAction.PLACE_BLOCK):
        place_target = choose_relaxed_place_target(
            window, materials, world, grid_coord(hit.bx, hit.by, hit.bz), shape, state, movement,
            eye, direction, hit.distance, hit.nx, hit.ny, hit.nz,
        )
        if place_target.valid == 0:
            return result
        selected = player.selected_block[world]
        if selected <= 0 or selected >= INVENTORY_SIZE:
            return result
        if selected == BLOCK_BEDROCK:
            return result
        if player.inventory[world, selected] <= 0:
            return result
        placed_coord = place_target.coord
        if block_is_gravity_affected(materials, selected) != 0:
            placed_coord = resolve_settled_block_coord(
                window, materials, world, placed_coord, shape,
            )
            if (
                wp.float(placed_coord.x) < state.pos_x + movement.player_half_width
                and wp.float(placed_coord.x + 1) > state.pos_x - movement.player_half_width
                and wp.float(placed_coord.y) < state.pos_y + movement.player_half_width
                and wp.float(placed_coord.y + 1) > state.pos_y - movement.player_half_width
                and wp.float(placed_coord.z) < state.pos_z + movement.player_height
                and wp.float(placed_coord.z + 1) > state.pos_z
            ):
                return result
        result.dirty = 1
        result.did_place = 1
        result.broken_x = placed_coord.x
        result.broken_y = placed_coord.y
        result.broken_z = placed_coord.z
        apply_window_edit(storage, sliding, geometry, world, placed_coord, selected, 1)
        player.inventory[world, selected] = player.inventory[world, selected] - 1
        return result

    return result


@wp.func
def _local_neighborhood_has_emitter(
    storage: WorldStorage,
    materials: BlockRules,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    world: int,
    bx: int,
    by: int,
    bz: int,
) -> int:
    window = window_voxel_view(
        storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    if int(materials.light_emission[get_block_by_window_coords(window, world, grid_coord(bx, by, bz), shape)]) > 0:
        return 1
    if int(materials.light_emission[get_block_by_window_coords(window, world, grid_coord(bx - 1, by, bz), shape)]) > 0:
        return 1
    if int(materials.light_emission[get_block_by_window_coords(window, world, grid_coord(bx + 1, by, bz), shape)]) > 0:
        return 1
    if int(materials.light_emission[get_block_by_window_coords(window, world, grid_coord(bx, by - 1, bz), shape)]) > 0:
        return 1
    if int(materials.light_emission[get_block_by_window_coords(window, world, grid_coord(bx, by + 1, bz), shape)]) > 0:
        return 1
    if int(materials.light_emission[get_block_by_window_coords(window, world, grid_coord(bx, by, bz - 1), shape)]) > 0:
        return 1
    if int(materials.light_emission[get_block_by_window_coords(window, world, grid_coord(bx, by, bz + 1), shape)]) > 0:
        return 1
    return 0


# Task-specific views group state by ownership at the step boundary.
@wp.struct
class DiamondCraftingInputs:
    milestones: wp.array2d(dtype=wp.uint8)
    workstations: wp.array3d(dtype=wp.int32)
    workstations_count: wp.array(dtype=wp.int32)
    recipes: wp.array2d(dtype=wp.int32)


@wp.struct
class DiamondClockInputs:
    time_of_day: wp.array(dtype=wp.float32)
    day_length_steps: int
    day_night_render_interval: int


@wp.struct
class DiamondLightingInputs:
    sky_top_z: wp.array3d(dtype=wp.int32)
    sky_light_level: wp.array4d(dtype=wp.uint8)
    light_dirty_mask: wp.array(dtype=wp.uint8)
    sky_light_dirty_mask: wp.array(dtype=wp.uint8)
    # The pending sky edit's cell in world coordinates, so a slide or recenter
    # before the edit sweep runs cannot move it.
    sky_edit_world_xyz: wp.array2d(dtype=wp.int32)
    sky_edit_radius: wp.array(dtype=wp.int32)
    cave_light_radius: int



@wp.kernel(enable_backward=False)
def step_diamond_cave_kernel(
    storage: WorldStorage,
    materials: BlockRules,
    episode: EpisodeState,
    player: PlayerState,
    sliding: SlidingWindowState,
    geometry: WorldLayout,
    movement: MovementParams,
    crafting: DiamondCraftingInputs,
    max_episode_steps: int,
    clock: DiamondClockInputs,
    lighting: DiamondLightingInputs,
    flood: FluidFloodRequests,
    health_reward_scale: float,
) -> None:
    world = wp.tid()
    flood.z[world] = wp.int32(-1)

    begin_standard_step(episode, world)
    if episode_reset_requested(episode, world) != 0:
        return

    health_at_step_start = player.health[world]

    state = advance_standard_mechanics(
        storage, materials, episode, player, sliding, geometry, movement, world,
    )

    apply_fall_damage(movement, player, episode, world, state)

    craft_action = episode.action[world, int(ActionChannel.CRAFT)]
    try_craft(
        player, crafting.milestones, episode, world, craft_action, state,
        sliding, crafting.workstations, crafting.workstations_count, crafting.recipes,
    )

    interact = episode.action[world, int(ActionChannel.INTERACT)]
    if interact == int(InteractAction.PLACE_BLOCK):
        is_place_select_craft = (
            craft_action == int(CraftAction.PLACE_DIRT)
            or craft_action == int(CraftAction.PLACE_CRAFTING_TABLE)
            or craft_action == int(CraftAction.PLACE_FURNACE)
        )
        if is_place_select_craft:
            place_id = crafting.recipes[craft_action, R_RESULT_ID]
            equip_succeeded = 0
            if place_id > 0 and player.inventory[world, place_id] >= 1:
                equip_succeeded = 1
            if equip_succeeded == 0:
                interact = int(InteractAction.NOOP)
    interaction = perform_diamond_interaction(
        storage, materials, player, sliding, geometry, movement,
        world, interact, state,
    )

    if interaction.did_break != 0:
        drop = get_block_drop(interaction.broken_block)
        if drop != BLOCK_AIR and drop > 0 and drop < INVENTORY_SIZE:
            player.inventory[world, drop] = player.inventory[world, drop] + 1
            check_milestone(crafting.milestones, episode, player, world, drop)
        if interaction.broken_block == BLOCK_CRAFTING_TABLE or interaction.broken_block == BLOCK_FURNACE:
            remove_workstation(
                crafting.workstations, crafting.workstations_count, world,
                interaction.broken_x + sliding.window_origin_x[world],
                interaction.broken_y + sliding.window_origin_y[world],
                interaction.broken_z,
            )
        broken_coord = grid_coord(interaction.broken_x, interaction.broken_y, interaction.broken_z)
        vacated_z = settle_gravity_affected_blocks_above_coord(
            storage, materials, sliding, geometry, world, broken_coord,
        )
        if vacated_z >= 0:
            interaction.dirty = 1
        flood.x[world] = interaction.broken_x
        flood.y[world] = interaction.broken_y
        flood.z[world] = interaction.broken_z
        flood.top_z[world] = wp.max(vacated_z, interaction.broken_z)
    if interaction.dirty != 0:
        episode.render_dirty[world] = int(RenderDirtyState.VISUALS_INVALIDATED)

        needs_relight = wp.int32(0)
        if interaction.did_break != 0:
            if int(materials.light_emission[interaction.broken_block]) > 0:
                needs_relight = wp.int32(1)
        if interaction.did_place != 0:
            placed_id = player.selected_block[world]
            if int(materials.light_emission[placed_id]) > 0:
                needs_relight = wp.int32(1)
        if needs_relight == 0:
            if _local_neighborhood_has_emitter(
                storage, materials, sliding, geometry, world,
                interaction.broken_x, interaction.broken_y, interaction.broken_z,
            ) != 0:
                needs_relight = wp.int32(1)
        if needs_relight != 0:
            lighting.light_dirty_mask[world] = wp.uint8(1)

        lighting.sky_light_dirty_mask[world] = wp.uint8(1)
        lighting.sky_edit_world_xyz[world, 0] = interaction.broken_x + sliding.window_origin_x[world]
        lighting.sky_edit_world_xyz[world, 1] = interaction.broken_y + sliding.window_origin_y[world]
        lighting.sky_edit_world_xyz[world, 2] = interaction.broken_z + geometry.window_origin_z
        edit_radius = wp.int32(lighting.cave_light_radius)
        recompute_cave_light_for_edit(
            storage,
            materials,
            sliding,
            geometry,
            world,
            interaction.broken_x,
            interaction.broken_y,
            lighting.sky_top_z,
        )
        if interaction.did_break != 0 and interaction.did_place == 0:
            edit_radius = cave_light_radius_for_break(
                storage,
                materials,
                sliding,
                geometry,
                world,
                interaction.broken_x,
                interaction.broken_y,
                interaction.broken_z,
                lighting.sky_light_level,
                lighting.cave_light_radius,
            )
        lighting.sky_edit_radius[world] = edit_radius

    if interaction.did_place != 0:
        placed_block = player.selected_block[world]
        if placed_block == BLOCK_CRAFTING_TABLE or placed_block == BLOCK_FURNACE:
            add_workstation(
                crafting.workstations, crafting.workstations_count, world,
                interaction.broken_x + sliding.window_origin_x[world],
                interaction.broken_y + sliding.window_origin_y[world],
                interaction.broken_z,
                placed_block,
            )

    window = window_voxel_view(
        storage.voxels, sliding.sliding_enabled, sliding.ring_base_px, sliding.ring_base_py,
    )
    shape = grid_shape(geometry.window_x, geometry.window_y, geometry.window_z)
    feet_block = get_block_by_window_coords(
        window, world,
        grid_coord(int(state.pos_x), int(state.pos_y), int(state.pos_z)),
        shape,
    )
    locomotion = episode.action[world, int(ActionChannel.LOCOMOTION)]
    if feet_block == BLOCK_WATER:
        state.vel_x = state.vel_x * 0.4
        state.vel_y = state.vel_y * 0.4
        if (
            locomotion == int(LocomotionAction.JUMP)
            or locomotion == int(LocomotionAction.JUMP_FORWARD)
            or locomotion == int(LocomotionAction.JUMP_BACKWARD)
        ):
            state.vel_z = 3.0
        else:
            state.vel_z = state.vel_z * 0.5 + 0.02
    elif feet_block == BLOCK_LAVA:
        state.vel_x = state.vel_x * 0.25
        state.vel_y = state.vel_y * 0.25
        if (
            locomotion == int(LocomotionAction.JUMP)
            or locomotion == int(LocomotionAction.JUMP_FORWARD)
            or locomotion == int(LocomotionAction.JUMP_BACKWARD)
        ):
            state.vel_z = 2.0
        else:
            state.vel_z = state.vel_z * 0.3 + 0.01
        player.health[world] = player.health[world] - 1.0 / 300.0
        if player.health[world] <= 0.0:
            player.health[world] = 0.0
            episode.done[world] = 1

    player.hunger[world] = player.hunger[world] - (1.0 / 480.0) * SIMULATION_DT
    if player.hunger[world] < 0.0:
        player.hunger[world] = 0.0
    if player.hunger[world] <= 0.0:
        starve_floor = 1.0 / 20.0
        if player.health[world] > starve_floor:
            new_hp = player.health[world] - (1.0 / 80.0) * SIMULATION_DT
            if new_hp < starve_floor:
                new_hp = starve_floor
            player.health[world] = new_hp

    head_x = int(state.pos_x)
    head_y = int(state.pos_y)
    head_z = int(state.pos_z + movement.eye_height)
    head_block = get_block_by_window_coords(
        window, world, grid_coord(head_x, head_y, head_z), shape,
    )
    if head_block == BLOCK_WATER:
        player.air[world] = player.air[world] - (1.0 / 15.0) * SIMULATION_DT
        if player.air[world] < 0.0:
            player.air[world] = 0.0
        if player.air[world] <= 0.0:
            player.health[world] = player.health[world] - 0.1 * SIMULATION_DT
            if player.health[world] < 0.0:
                player.health[world] = 0.0
            if player.health[world] <= 0.0:
                episode.done[world] = 1
    else:
        player.air[world] = player.air[world] + 1.0 * SIMULATION_DT
        if player.air[world] > 1.0:
            player.air[world] = 1.0

    if crafting.milestones[world, MILESTONE_DIAMOND] != wp.uint8(0):
        episode.done[world] = 1

    episode.reward[world] = (
        episode.reward[world]
        + (player.health[world] - health_at_step_start) * health_reward_scale
    )

    advance_day_night_clock(clock.time_of_day, world, clock.day_length_steps)
    if clock.day_night_render_interval <= 1 or state.step_count % clock.day_night_render_interval == 0:
        episode.render_dirty[world] = int(RenderDirtyState.VISUALS_INVALIDATED)

    finalize_standard_step(episode, player, sliding, world, state, max_episode_steps, 0.0)
