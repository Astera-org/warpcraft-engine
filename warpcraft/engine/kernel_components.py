from __future__ import annotations

from typing import Any

import warp as wp
from .body_command_state import CommandPacket
from .topology_state import TopologyPacket


@wp.struct
class PersistentEditOverlay:
    count: wp.array(dtype=wp.int32)
    source_x: wp.array2d(dtype=wp.int32)
    source_y: wp.array2d(dtype=wp.int32)
    source_z: wp.array2d(dtype=wp.int32)
    value: wp.array2d(dtype=wp.uint8)       # block type (AIR for break)
    placed: wp.array2d(dtype=wp.uint8)      # provenance bit
    hash_slot: wp.array2d(dtype=wp.int32)   # open-addressing: coord -> slot
    capacity: int                           # max slots in the array
    hash_capacity: int                      # size of hash table (power of 2)


@wp.struct
class PendingEditQueue:
    count: wp.array(dtype=wp.int32)         # [N] atomic write head
    local_x: wp.array2d(dtype=wp.int32)     # [N, capacity]
    local_y: wp.array2d(dtype=wp.int32)
    local_z: wp.array2d(dtype=wp.int32)
    block: wp.array2d(dtype=wp.uint8)
    placed: wp.array2d(dtype=wp.uint8)
    capacity: int


@wp.struct
class WorldStorage:
    topology: TopologyPacket
    source_world: wp.array3d(dtype=wp.uint8)
    voxels: wp.array4d(dtype=wp.uint8)
    placed_mask: wp.array4d(dtype=wp.uint8)
    edits: PersistentEditOverlay


@wp.struct
class BlockRules:
    collision_solid: wp.array(dtype=wp.uint8)
    pushable: wp.array(dtype=wp.uint8)
    gravity_affected: wp.array(dtype=wp.uint8)
    light_emission: wp.array(dtype=wp.uint8)    # emission level (0-15) for flood-fill point light; seed kernel reads this to initialize light_level
    is_drownable: wp.array(dtype=wp.uint8)     # 1 = liquid that causes drowning/swimming
    liquid_drag: wp.array(dtype=wp.float32)    # viscous drag rate (1/sec); 0 = block isn't a liquid for vertical physics
    replaceable: wp.array(dtype=wp.uint8)      # 1 = block placement replaces this cell (Minecraft `Material.isReplaceable()` parity)
    damage_per_second: wp.array(dtype=wp.uint8)  # HP/sec the engine bleeds while the player AABB overlaps this block. 0 = harmless (default); env opts in per-block (brambles, thorns, tiken, pulse_blossom_on, …).
    climbable: wp.array(dtype=wp.uint8)        # 1 = player can climb vertically through this block like a ladder.  0 = normal (default); env opts in per-block (canes, vines, tree leaves).
    drawtype: wp.array(dtype=wp.uint8)         # `material_tables.DRAWTYPE_*` per block.  Interaction raycast reads this so the crosshair can AABB-test nodebox cells (snow, ember) instead of stopping on their full-cell DDA hit.
    aabb_min: wp.array2d(dtype=wp.float32)     # [B, 3] cell-local lower corner; read when drawtype == DRAWTYPE_NODEBOX.
    aabb_max: wp.array2d(dtype=wp.float32)     # [B, 3] cell-local upper corner; read when drawtype == DRAWTYPE_NODEBOX.
    food_for_grazing: wp.array(dtype=wp.uint8) # 1 = herbivore can eat this cell to restore energy. `group:spreading`/`group:flora` membership tested by `animals.eat_spreading_under` / `animals.eat_flora`; env opts in per-block (globo flags grass + tall flora).  Default 0.
    floor_attached: wp.array(dtype=wp.uint8)   # 1 = Luanti `attached_node=1`: drops when the cell below is broken. Only Globo's break path enforces it; the engine break path does not.  Default 0.
    flammable_level: wp.array(dtype=wp.uint8)  # `groups.flammable` (0-100).  Fire-spread kernel rolls `random(0..100) < flammable_level * ignite_factor` per neighbour.  0 = won't burn (default).
    drop_item_id: wp.array(dtype=wp.uint8)     # block/item ID that drops when this block is broken; 0 = nothing drops.  Envs fill this table at configure time — no if-chains in the hot path.
    mine_level: wp.array(dtype=wp.uint8)         # 0 = indestructible, 1 = hand-breakable, 2+ = reserved for tool tiers.  See MINE_LEVEL_* constants in engine.constants.
    loot_stack_max: wp.array(dtype=wp.uint8)     # max items of this block per loot slot; 0 = not a loot item
    break_ticks_needed: wp.array(dtype=wp.uint8) # ticks of continuous BREAK_BLOCK to break; 0 = instant
    spawn_passable: wp.array(dtype=wp.uint8)     # 1 = top-down spawn search passes through this block (canopies, plantlike flora).  Default 0 keeps natural terrain as a valid spawn surface; envs flip it to 1 for their leaf / log / canopy ids so the player lands on the dirt below instead of on top of a tree.


@wp.struct
class MaterialRenderTables:
    texture_atlas: wp.Texture2D
    face_texture_index: wp.array2d(dtype=wp.int32)
    num_textures: int
    drawtype: wp.array(dtype=wp.uint8)
    block_alpha: wp.array(dtype=wp.float32)
    xcross_texture_atlas: wp.Texture2D
    xcross_texture_index: wp.array(dtype=wp.int32)
    num_xcross_textures: int
    aabb_min: wp.array2d(dtype=wp.float32)
    aabb_max: wp.array2d(dtype=wp.float32)
    light_emission: wp.array(dtype=wp.uint8)


@wp.struct
class EpisodeState:
    action: wp.array2d(dtype=wp.int32)            # [N, ACTION_TENSOR_WIDTH]: locomotion, look, interact, craft
    reset: wp.array(dtype=wp.int32)               # 1 = caller requests fresh episode
    reward: wp.array(dtype=wp.float32)            # scalar feedback this step
    done: wp.array(dtype=wp.int32)                # 1 = episode ended
    time_limit: wp.array(dtype=wp.int32)          # 1 = done was timeout (not death)
    render_dirty: wp.array(dtype=wp.int32)        # RenderDirtyState: cached pixels need refreshing


@wp.struct
class PlayerState:
    command: CommandPacket
    pos: wp.array2d(dtype=wp.float32)             # [N, 3] window-local feet position (x, y, z)
    vel: wp.array2d(dtype=wp.float32)             # [N, 3] gravity + collision
    yaw: wp.array(dtype=wp.float32)               # horizontal facing (radians)
    pitch: wp.array(dtype=wp.float32)             # vertical look (radians); steps clamp to +/-MovementParams.pitch_max_deg
    yaw_vel: wp.array(dtype=wp.float32)           # yaw angular velocity (rad/tick); advanced only under camera inertia, else 0
    pitch_vel: wp.array(dtype=wp.float32)         # pitch angular velocity (rad/tick); advanced only under camera inertia, else 0
    move_intent: wp.array(dtype=wp.vec2)          # bounded body-frame intent; commands use their own physical actuation packet
    health: wp.array(dtype=wp.float32)
    hunger: wp.array(dtype=wp.float32)
    thirst: wp.array(dtype=wp.float32)
    energy: wp.array(dtype=wp.float32)
    air: wp.array(dtype=wp.float32)
    body_temp: wp.array(dtype=wp.float32)
    score: wp.array(dtype=wp.float32)
    on_ground: wp.array(dtype=wp.int32)           # 1 = standing on solid
    jump_buffer_timer: wp.array(dtype=wp.float32) # "pressed jump early" grace (s)
    coyote_timer: wp.array(dtype=wp.float32)      # "just left ground" grace (s)
    fall_distance: wp.array(dtype=wp.float32)     # blocks fallen since last ground-contact (Minecraft fall-damage tracker)
    contact: wp.array(dtype=wp.int32)             # ContactFlag bits written by the collision resolve each step
    noise_identity: wp.array(dtype=wp.int32)      # stable caller-owned identity for control noise
    step_count: wp.array(dtype=wp.int32)          # logical steps this episode; command.native_ticks counts integration ticks
    inventory: wp.array2d(dtype=wp.int32)         # [N, INVENTORY_SIZE] count per inventory ID
    selected_block: wp.array(dtype=wp.int32)      # equipped block for placement
    player_debug: wp.array2d(dtype=wp.float32)


@wp.struct
class SlidingWindowState:
    sliding_enabled: wp.array(dtype=wp.int32)     # 0 = direct dense, 1 = page ring
    window_origin_x: wp.array(dtype=wp.int32)
    window_origin_y: wp.array(dtype=wp.int32)
    ring_base_px: wp.array(dtype=wp.int32)
    ring_base_py: wp.array(dtype=wp.int32)
    pending_shift_dx_page: wp.array(dtype=wp.int32)
    pending_shift_dy_page: wp.array(dtype=wp.int32)


@wp.struct
class WorldLayout:
    window_x: int
    window_y: int
    window_z: int
    source_origin_x: int
    source_origin_y: int
    source_window_z_start: int
    window_origin_z: int
    source_x: int
    source_y: int
    source_z: int
    halo: int


@wp.struct
class MovementParams:
    player_half_width: float
    player_height: float
    eye_height: float
    move_speed: float
    swim_speed: float
    lava_speed: float
    sprint_speed_multiplier: float
    jump_speed: float
    gravity: float
    water_swim_up_speed: float
    climb_speed: float
    climbable_grab_margin: float
    jump_buffer_time_limit: float
    coyote_time_limit: float
    look_delta_deg: float
    pitch_look_delta_deg: float
    pitch_max_deg: float
    allow_pitch: int
    fixed_pitch_deg: float
    allow_backward: int
    allow_strafe: int
    allow_jump: int
    fall_damage_hp_scale: float
    max_interact_distance: float
    auto_step_height: float
    # Optional control modes. Zero-init leaves every mode off
    move_inertia_enabled: int
    move_inertia_retain: float
    camera_inertia_enabled: int
    camera_inertia_retain: float
    move_noise_enabled: int
    move_noise_min: float
    move_noise_max: float
    camera_noise_enabled: int
    camera_noise_min: float
    camera_noise_max: float
    noise_seed: int
    swept_collision: int
    nodebox_support_by_cell: int


@wp.struct
class ResetPolicy:
    starting_inventory_block: int
    starting_inventory_count: int
    auto_reset_enabled: int
    initial_window_origin_x: int
    initial_window_origin_y: int
    spawn_jitter_radius: int
    spawn_rand_seed: wp.array(dtype=wp.int32)
    spawn_search_from_top: int
    authored_spawn: int                 # 1 = place the player at authored_spawn_pos instead of searching
    authored_spawn_pos: wp.vec3         # global block coordinates, feet height
    authored_spawn_yaw: float


@wp.struct
class CameraInput:
    pos: wp.array2d(dtype=wp.float32)             # [N, 3] player position
    yaw: wp.array(dtype=wp.float32)
    pitch: wp.array(dtype=wp.float32)


@wp.struct
class CameraBasis:
    eye: wp.array2d(dtype=wp.float32)             # camera position
    forward: wp.array2d(dtype=wp.float32)         # look direction
    right: wp.array2d(dtype=wp.float32)           # image-plane horizontal
    up: wp.array2d(dtype=wp.float32)              # image-plane vertical, pointing DOWN the screen: cross(forward, right); pixel rows grow along it


@wp.struct
class FrameTargets:
    rgba: wp.array4d(dtype=wp.uint8)              # [N, H, W, 4] color image
    depth: wp.array4d(dtype=wp.float32)           # [N, H, W, 1] ray distance (inf=miss)
    hit_block: wp.array4d(dtype=wp.int32)         # [N, H, W, 4] block id + voxel xyz
    hit_face: wp.array4d(dtype=wp.int32)          # [N, H, W, 1] optional hit face id sidecar
    exit_distance: wp.array4d(dtype=wp.float32)   # [N, H, W, 1] deferred-shape retry scratch; meaningful only while depth is sentinel
    deferred_shape_world: wp.array(dtype=wp.int32)        # [N] 1 if any pixel in the world wrote a deferred-shape sentinel this frame
    front_transparent_block: wp.array3d(dtype=wp.uint8)   # [N, H, W] first transparent block hit by primary ray (0 if none)


@wp.struct
class PlayerDebugSnapshot:
    pos_x: float
    pos_y: float
    pos_z: float
    vel_x: float
    vel_y: float
    vel_z: float
    yaw: float
    pitch: float
    health: float
    hunger: float
    thirst: float
    energy: float
    air: float
    score: float
    on_ground: int
    step_count: int
    window_origin_x: int
    window_origin_y: int


@wp.struct
class MobStorage:
    pos: wp.array3d(dtype=wp.float32)              # [N, MAX_MOBS, 3]
    vel: wp.array3d(dtype=wp.float32)              # [N, MAX_MOBS, 3]
    yaw: wp.array2d(dtype=wp.float32)              # [N, MAX_MOBS] rendered/physics heading — smoothed toward target_yaw by the step kernel
    target_yaw: wp.array2d(dtype=wp.float32)       # [N, MAX_MOBS] AI-chosen heading — step kernel rotates `yaw` toward this at `MOB_MAX_TURN_RATE_PER_SECOND`
    alive: wp.array2d(dtype=wp.int32)              # [N, MAX_MOBS]
    on_ground: wp.array2d(dtype=wp.int32)          # [N, MAX_MOBS]
    ai_state: wp.array2d(dtype=wp.int32)           # [N, MAX_MOBS]
    ai_timer: wp.array2d(dtype=wp.float32)         # [N, MAX_MOBS]
    species_id: wp.array2d(dtype=wp.int32)         # [N, MAX_MOBS] index into MobSpeciesTable
    hp: wp.array2d(dtype=wp.float32)               # [N, MAX_MOBS]
    attack_timer: wp.array2d(dtype=wp.float32)     # [N, MAX_MOBS] cooldown (seconds)
    energy: wp.array2d(dtype=wp.float32)           # [N, MAX_MOBS] reserve that drains per-tick; zero = starve
    age: wp.array2d(dtype=wp.float32)              # [N, MAX_MOBS] elapsed lifetime (seconds since spawn)
    fuse_timer: wp.array2d(dtype=wp.float32)       # [N, MAX_MOBS] detonation fuse countdown for explosive species
    max_mobs: int


@wp.struct
class ProjectileStorage:
    pos: wp.array3d(dtype=wp.float32)              # [N, MAX_PROJECTILES, 3] window-local (x, y, z)
    vel: wp.array3d(dtype=wp.float32)              # [N, MAX_PROJECTILES, 3] blocks/sec
    alive: wp.array2d(dtype=wp.int32)              # [N, MAX_PROJECTILES] 1 = in flight
    life: wp.array2d(dtype=wp.float32)             # [N, MAX_PROJECTILES] seconds of flight left before self-despawn
    damage: wp.array2d(dtype=wp.float32)           # [N, MAX_PROJECTILES] MC-HP-unit hit damage (scaled at impact)
    spawn_head: wp.array(dtype=wp.int32)           # [N] atomic ring cursor into the per-world pool
    max_projectiles: int


def make_projectile_storage(proj_views, *, max_projectiles: int) -> ProjectileStorage:
    s = ProjectileStorage()
    s.pos = proj_views.pos
    s.vel = proj_views.vel
    s.alive = proj_views.alive
    s.life = proj_views.life
    s.damage = proj_views.damage
    s.spawn_head = proj_views.spawn_head
    s.max_projectiles = int(max_projectiles)
    return s


def make_mob_storage(mob_views, *, max_mobs: int) -> MobStorage:
    s = MobStorage()
    s.pos = mob_views.pos
    s.vel = mob_views.vel
    s.yaw = mob_views.yaw
    s.target_yaw = mob_views.target_yaw
    s.alive = mob_views.alive
    s.on_ground = mob_views.on_ground
    s.ai_state = mob_views.ai_state
    s.ai_timer = mob_views.ai_timer
    s.species_id = mob_views.species_id
    s.hp = mob_views.hp
    s.attack_timer = mob_views.attack_timer
    s.energy = mob_views.energy
    s.age = mob_views.age
    s.fuse_timer = mob_views.fuse_timer
    s.max_mobs = int(max_mobs)
    return s


def make_world_storage(
    world_views: Any,
    *,
    edit_capacity: int,
    edit_hash_capacity: int,
) -> WorldStorage:
    edits = PersistentEditOverlay()
    edits.count = world_views.edit_count
    edits.source_x = world_views.edit_source_x
    edits.source_y = world_views.edit_source_y
    edits.source_z = world_views.edit_source_z
    edits.value = world_views.edit_value
    edits.placed = world_views.edit_placed
    edits.hash_slot = world_views.edit_hash_slot
    edits.capacity = int(edit_capacity)
    edits.hash_capacity = int(edit_hash_capacity)

    s = WorldStorage()
    s.topology = world_views.topology
    s.source_world = world_views.source_world
    s.voxels = world_views.voxels
    s.placed_mask = world_views.placed_mask
    s.edits = edits
    return s


def make_block_rules(material_views: Any) -> BlockRules:
    s = BlockRules()
    s.collision_solid = material_views.collision_solid
    s.pushable = material_views.pushable
    s.gravity_affected = material_views.gravity_affected
    s.light_emission = material_views.light_emission
    s.is_drownable = material_views.is_drownable
    s.liquid_drag = material_views.liquid_drag
    s.replaceable = material_views.replaceable
    s.damage_per_second = material_views.damage_per_second
    s.climbable = material_views.climbable
    s.drawtype = material_views.drawtype
    s.aabb_min = material_views.aabb_min
    s.aabb_max = material_views.aabb_max
    s.food_for_grazing = material_views.food_for_grazing
    s.floor_attached = material_views.floor_attached
    s.flammable_level = material_views.flammable_level
    s.drop_item_id = material_views.drop_item_id
    s.mine_level = material_views.mine_level
    s.loot_stack_max = material_views.loot_stack_max
    s.break_ticks_needed = material_views.break_ticks_needed
    s.spawn_passable = material_views.spawn_passable
    return s


def make_material_render_tables(material_views: Any) -> MaterialRenderTables:
    s = MaterialRenderTables()
    s.texture_atlas = material_views.texture_atlas
    s.face_texture_index = material_views.face_texture_index
    s.num_textures = material_views.num_textures
    s.drawtype = material_views.drawtype
    s.block_alpha = material_views.block_alpha
    s.xcross_texture_atlas = material_views.xcross_texture_atlas
    s.xcross_texture_index = material_views.xcross_texture_index
    s.num_xcross_textures = material_views.num_xcross_textures
    s.aabb_min = material_views.aabb_min
    s.aabb_max = material_views.aabb_max
    s.light_emission = material_views.light_emission
    return s


def make_episode_state(episode_views: Any) -> EpisodeState:
    s = EpisodeState()
    s.action = episode_views.action
    s.reset = episode_views.reset
    s.reward = episode_views.reward
    s.done = episode_views.done
    s.time_limit = episode_views.time_limit
    s.render_dirty = episode_views.render_dirty
    return s


def make_player_state(player_views: Any) -> PlayerState:
    s = PlayerState()
    s.command = player_views.command
    s.pos = player_views.pos
    s.vel = player_views.vel
    s.yaw = player_views.yaw
    s.pitch = player_views.pitch
    s.yaw_vel = player_views.yaw_vel
    s.pitch_vel = player_views.pitch_vel
    s.move_intent = player_views.move_intent
    s.health = player_views.health
    s.hunger = player_views.hunger
    s.thirst = player_views.thirst
    s.energy = player_views.energy
    s.air = player_views.air
    s.body_temp = player_views.body_temp
    s.score = player_views.score
    s.on_ground = player_views.on_ground
    s.jump_buffer_timer = player_views.jump_buffer
    s.coyote_timer = player_views.coyote
    s.fall_distance = player_views.fall_distance
    s.contact = player_views.contact
    s.noise_identity = player_views.noise_identity
    s.step_count = player_views.step_count
    s.inventory = player_views.inventory
    s.selected_block = player_views.selected_block
    s.player_debug = player_views.player_debug
    return s


def make_sliding_window_state(sliding_views: Any) -> SlidingWindowState:
    s = SlidingWindowState()
    s.sliding_enabled = sliding_views.sliding_enabled
    s.window_origin_x = sliding_views.window_origin_x
    s.window_origin_y = sliding_views.window_origin_y
    s.ring_base_px = sliding_views.ring_base_px
    s.ring_base_py = sliding_views.ring_base_py
    s.pending_shift_dx_page = sliding_views.pending_shift_dx_page
    s.pending_shift_dy_page = sliding_views.pending_shift_dy_page
    return s


def make_world_layout(environment: Any) -> WorldLayout:
    s = WorldLayout()
    s.window_x = int(environment.window_x)
    s.window_y = int(environment.window_y)
    s.window_z = int(environment.window_z)
    s.source_origin_x = int(environment.source_origin_x)
    s.source_origin_y = int(environment.source_origin_y)
    s.source_window_z_start = int(environment.source_window_z_start)
    s.window_origin_z = int(environment.window_origin_z)
    s.source_x = int(environment.source_x)
    s.source_y = int(environment.source_y)
    s.source_z = int(environment.source_z)
    s.halo = int(environment.window_halo)
    return s


def make_movement_params(movement: Any) -> MovementParams:
    s = MovementParams()
    s.player_half_width = float(movement.player_half_width)
    s.player_height = float(movement.player_height)
    s.eye_height = float(movement.eye_height)
    s.move_speed = float(movement.move_speed)
    s.swim_speed = float(movement.swim_speed)
    s.lava_speed = float(movement.lava_speed)
    s.sprint_speed_multiplier = float(movement.sprint_speed_multiplier)
    s.jump_speed = float(movement.jump_speed)
    s.gravity = float(movement.gravity)
    s.water_swim_up_speed = float(movement.water_swim_up_speed)
    s.climb_speed = float(movement.climb_speed)
    s.climbable_grab_margin = float(movement.climbable_grab_margin)
    s.jump_buffer_time_limit = float(movement.jump_buffer_time)
    s.coyote_time_limit = float(movement.coyote_time)
    s.look_delta_deg = float(movement.look_delta_deg)
    s.pitch_look_delta_deg = float(
        movement.pitch_look_delta_deg
        if movement.pitch_look_delta_deg is not None
        else movement.look_delta_deg
    )
    s.pitch_max_deg = float(movement.pitch_max_deg)
    s.allow_pitch = int(movement.allow_pitch)
    s.fixed_pitch_deg = float(movement.fixed_pitch_deg)
    s.allow_backward = int(movement.allow_backward)
    s.allow_strafe = int(movement.allow_strafe)
    s.allow_jump = int(movement.allow_jump)
    s.fall_damage_hp_scale = float(movement.fall_damage_hp_scale)
    s.max_interact_distance = float(movement.max_interact_distance)
    s.auto_step_height = float(movement.auto_step_height)
    s.move_inertia_enabled = int(movement.move_inertia_enabled)
    s.move_inertia_retain = float(movement.move_inertia_retain)
    s.camera_inertia_enabled = int(movement.camera_inertia_enabled)
    s.camera_inertia_retain = float(movement.camera_inertia_retain)
    s.move_noise_enabled = int(movement.move_noise_enabled)
    s.move_noise_min = float(movement.move_noise_min)
    s.move_noise_max = float(movement.move_noise_max)
    s.camera_noise_enabled = int(movement.camera_noise_enabled)
    s.camera_noise_min = float(movement.camera_noise_min)
    s.camera_noise_max = float(movement.camera_noise_max)
    s.noise_seed = int(movement.noise_seed)
    s.swept_collision = int(movement.swept_collision)
    s.nodebox_support_by_cell = int(movement.nodebox_support_by_cell)
    return s


# The reset policy's scalars, read from the environment's settings. A reset
# recorded into a CUDA graph bakes them in, so `reset_requested_worlds`
# re-records the graph whenever these differ from the recorded ones.
def reset_policy_scalars(environment: Any) -> tuple:
    spawn = environment.authored_spawn
    return (
        int(environment.starting_inventory.selected_block),
        int(environment.starting_inventory.selected_count),
        int(environment.auto_reset),
        int(environment.initial_window_origin_x),
        int(environment.initial_window_origin_y),
        int(environment.spawn_jitter_radius),
        int(environment.spawn_search_from_top),
        None if spawn is None else (float(spawn.x), float(spawn.y), float(spawn.z), float(spawn.yaw)),
    )


def make_reset_policy(environment: Any) -> ResetPolicy:
    (inventory_block, inventory_count, auto_reset, origin_x, origin_y, jitter, from_top,
     spawn) = reset_policy_scalars(environment)
    policy = ResetPolicy()
    policy.starting_inventory_block = inventory_block
    policy.starting_inventory_count = inventory_count
    policy.auto_reset_enabled = auto_reset
    policy.initial_window_origin_x = origin_x
    policy.initial_window_origin_y = origin_y
    policy.spawn_jitter_radius = jitter
    policy.spawn_rand_seed = wp.from_torch(environment.spawn_rand_seed, dtype=wp.int32)
    policy.spawn_search_from_top = from_top
    policy.authored_spawn = int(spawn is not None)
    if spawn is not None:
        policy.authored_spawn_pos = wp.vec3(spawn[0], spawn[1], spawn[2])
        policy.authored_spawn_yaw = spawn[3]
    return policy


def make_camera_input(player_views: Any) -> CameraInput:
    s = CameraInput()
    s.pos = player_views.pos
    s.yaw = player_views.yaw
    s.pitch = player_views.pitch
    return s


def make_camera_basis(camera_views: Any) -> CameraBasis:
    s = CameraBasis()
    s.eye = camera_views.eye
    s.forward = camera_views.forward
    s.right = camera_views.right
    s.up = camera_views.up
    return s


def make_frame_targets(frame_views: Any) -> FrameTargets:
    s = FrameTargets()
    s.rgba = frame_views.rgba
    s.depth = frame_views.depth
    s.hit_block = frame_views.hit_block
    s.hit_face = frame_views.hit_face
    s.exit_distance = frame_views.exit_distance
    s.deferred_shape_world = frame_views.deferred_shape_world
    s.front_transparent_block = frame_views.front_transparent_block
    return s
