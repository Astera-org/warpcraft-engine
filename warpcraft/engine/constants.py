from .contracts import PlayerDebugField


# Sliding windows move in pages of this many blocks along x and y
# (see window_page_ring.py).
WINDOW_PAGE_SIZE_XY = 4

WORLD_X = 64
WORLD_Y = 64
WORLD_Z = 64

# Units:
#   lengths -> blocks
#   speeds  -> blocks / second
#   gravity -> blocks / second^2
PLAYER_HALF_WIDTH = 0.60
PLAYER_HEIGHT = 2.30
PLAYER_EYE_HEIGHT = 1.40
PLAYER_SPEED = 5.0
JUMP_SPEED = 6.0
GRAVITY = -9.81
JUMP_BUFFER_TIME = 0.12
COYOTE_TIME = 0.10

SIMULATION_DT = 1.0 / 60.0

# LOOK_DELTA_DEG stays in degrees at the input layer because it is easier for
# humans to reason about than radians. The kernels convert it later.
MAX_INTERACT_DISTANCE = 10.0
LOOK_DELTA_DEG = 5.0
CAMERA_PITCH_MAX = 89.0

INVENTORY_SIZE = 128
MAX_EPISODE_STEPS = 1000
MAX_PERSISTENT_WINDOW_EDITS = 4096

REWARD_SURVIVAL = 0.01
# Body temperature (degrees C) a player starts every episode with.
PLAYER_START_BODY_TEMP = 37.0
REWARD_FALL_OUT = -1.0

# Falling below this height counts as leaving the playable space.
FALL_OUT_Z = -10.0

# The debug tensor width must stay coupled to the enum contract.
PLAYER_DEBUG_WIDTH = int(PlayerDebugField.NUM_FIELDS)

BLOCK_AIR = 0
BLOCK_GRASS = 1
BLOCK_DIRT = 2
BLOCK_STONE = 3
BLOCK_BEDROCK = 4
BLOCK_SAND = 5
BLOCK_WATER = 6
BLOCK_WOOD = 7
BLOCK_LEAVES = 8
BLOCK_GOAL = 9
BLOCK_DOOR = 10
BLOCK_PUSH_BLOCK = 11
BLOCK_APPLE = 32
BLOCK_SNOW = 33
BLOCK_ROSE = 34
BLOCK_PLANKS = 35
BLOCK_COBBLESTONE = 36
BLOCK_IRON_ORE = 37
BLOCK_DIAMOND_ORE = 38
BLOCK_COAL_ORE = 39
BLOCK_CRAFTING_TABLE = 40
BLOCK_FURNACE = 41
ITEM_STICK = 42
ITEM_WOODEN_PICKAXE = 43
ITEM_STONE_PICKAXE = 44
ITEM_IRON_PICKAXE = 45
ITEM_IRON_INGOT = 46
ITEM_DIAMOND = 47
BLOCK_GRAVEL = 48
BLOCK_CLAY = 49
BLOCK_MYCELIUM = 50
BLOCK_PODZOL = 51
BLOCK_ICE = 52
BLOCK_PACKED_ICE = 53
BLOCK_OBSIDIAN = 54
BLOCK_GOLD_ORE = 55
BLOCK_REDSTONE_ORE = 56
BLOCK_LAPIS_ORE = 57
BLOCK_EMERALD_ORE = 58
BLOCK_TALLGRASS = 59
BLOCK_RED_FLOWER = 60
BLOCK_YELLOW_FLOWER = 61
BLOCK_BROWN_MUSHROOM = 62
BLOCK_RED_MUSHROOM = 63
BLOCK_CACTUS = 64
BLOCK_REEDS = 65
BLOCK_VINE = 66
BLOCK_LAVA = 67
BLOCK_BIRCH_LOG = 68
BLOCK_BIRCH_LEAVES = 69
BLOCK_SPRUCE_LOG = 70
BLOCK_SPRUCE_LEAVES = 71
BLOCK_JUNGLE_LOG = 72
BLOCK_JUNGLE_LEAVES = 73
BLOCK_ACACIA_LOG = 74
BLOCK_ACACIA_LEAVES = 75
BLOCK_DARK_OAK_LOG = 76
BLOCK_DARK_OAK_LEAVES = 77
BLOCK_SNOW_LAYER = 78
BLOCK_COARSE_DIRT = 79
BLOCK_HARDENED_CLAY = 80
BLOCK_STAINED_CLAY_ORANGE = 81
BLOCK_STAINED_CLAY_YELLOW = 82
BLOCK_STAINED_CLAY_RED = 83
BLOCK_STAINED_CLAY_WHITE = 84
BLOCK_STAINED_CLAY_BROWN = 85
BLOCK_DEAD_BUSH = 86
BLOCK_FERN = 87
BLOCK_LILY_PAD = 88
BLOCK_COCOA = 89
BLOCK_MELON = 90
BLOCK_MOSSY_COBBLESTONE = 91
BLOCK_HUGE_MUSHROOM_STEM = 92
BLOCK_HUGE_MUSHROOM_CAP = 93
BLOCK_HUGE_BROWN_MUSHROOM_CAP = 94
BLOCK_SPAWN_NODE = 95
BLOCK_GRANITE = 96
BLOCK_DIORITE = 97
BLOCK_ANDESITE = 98

BLOCK_NUM_TYPES = BLOCK_ANDESITE + 1

# Size of every per-block material table (face_colors, pushable,
# gravity_affected, etc.).  Engine names ids 0..BLOCK_NUM_TYPES-1,
# but envs claim additional ids from the env-extension range, so
# bounds checks on a block id should compare against this constant —
# not `BLOCK_NUM_TYPES`, which only covers engine-named ids.
BLOCK_ID_TABLE_SIZE = 256

ENV_BLOCK_ID_BASE = BLOCK_NUM_TYPES  # first slot after the named engine palette
ENV_BLOCK_ID_COUNT = 256 - ENV_BLOCK_ID_BASE  # remaining uint8 slots for env content
ENV_BLOCK_ID_LAST = ENV_BLOCK_ID_BASE + ENV_BLOCK_ID_COUNT - 1  # 255

assert ENV_BLOCK_ID_LAST < 256, (
    "env-extension range must fit inside the 256-slot material tables"
)
assert ENV_BLOCK_ID_BASE >= BLOCK_NUM_TYPES, (
    "env-extension range must start after engine's named block ids"
)

MAX_MOBS = 5000

MOB_AI_IDLE = 0
MOB_AI_WALK = 1
MOB_AI_TURN = 2
MOB_AI_ATTACK = 3      # male bulls: chase the player
MOB_AI_WINDUP = 4      # attack animation: back up before charge
MOB_AI_CHARGE = 5      # attack animation: lunge forward, deals damage on end
MOB_AI_RETREAT = 6     # post-hit: bull backs away after landing a hit
MOB_AI_FLEE = 7        # prey running away from nearest predator in view
MOB_AI_DEAD = 8        # corpse: visible but inert; despawns when ai_timer expires

MOB_MAX_TURN_RATE_PER_SECOND = 12.5663706

MOB_ATTACK_COOLDOWN = 3.5      # seconds between hits
MOB_WINDUP_DURATION = 0.8      # seconds: back-up phase (visible retreat)
MOB_CHARGE_DURATION = 0.6      # seconds: lunge phase (ends with damage)
MOB_CHARGE_SPEED_MULT = 3.0    # charge speed = walk_speed * this
MOB_RETREAT_DURATION = 0.6     # seconds: bull backs away after hit
MOB_RETREAT_SPEED_MULT = 1.2   # retreat speed = walk_speed * this
MOB_KNOCKBACK_DIST = 1.5       # blocks: player pushed back on hit

if BLOCK_NUM_TYPES > INVENTORY_SIZE:
    raise ValueError(
        f"block ids require inventory slots up to {BLOCK_NUM_TYPES - 1}, "
        f"but INVENTORY_SIZE={INVENTORY_SIZE}"
    )

# Face ids represent which outward normal a ray hit on a voxel cube.
FACE_POS_X = 0
FACE_NEG_X = 1
FACE_POS_Y = 2
FACE_NEG_Y = 3
FACE_POS_Z = 4
FACE_NEG_Z = 5
# Face groups shared by environment texture tables.
ALL_FACES = (FACE_POS_X, FACE_NEG_X, FACE_POS_Y, FACE_NEG_Y, FACE_POS_Z, FACE_NEG_Z)
SIDE_FACES = (FACE_POS_X, FACE_NEG_X, FACE_POS_Y, FACE_NEG_Y)

# Mine-level constants for MaterialTables.mine_level.
# 0 = indestructible; 1 = bare-hand; 2+ reserved for tool tiers.
MINE_LEVEL_HAND = 1
