from __future__ import annotations

# Shared mob simulation and rendering constants.
#
# These values live in their own Python-only module so step and render Warp
# modules can import the same meaning without forcing their kernels into one
# large compile unit.

MOB_COLLISION_RADIUS = 0.80

MOB_WALK_SPEED = 1.5
MOB_GRAVITY = -9.81
MOB_HALF_WIDTH = 0.45
MOB_TILT_REST_HEIGHT = MOB_HALF_WIDTH
MOB_HEIGHT = 1.15

MOB_VERTICAL_VIEW_LIMIT = 4.0

HOVER_DRIFT_SPEED = 0.5
HOVER_DEADBAND = 1.0
HOVER_GROUND_SEARCH_DEPTH = 24

TILE_SIZE = 8
MOB_SCREEN_RADIUS = 4.0
MAX_MOBS_PER_TILE = 40
CULL_MAX_DISTANCE_SQ = 25.0 * 25.0

VIGNETTE_RADIUS_START = 0.55
VIGNETTE_MAX_ALPHA = 0.45

# --- Projectiles (skeleton arrows / witch potions) -----------------------
# Ranged mobs spawn entities into a small per-world projectile pool that
# lives outside MobStorage (arrows are not mobs — no AI, no collision AABB,
# different lifecycle).  The pool is a fixed ring: a ranged mob claims the
# next slot via an atomic head and wraps around, overwriting the oldest
# arrow once the ring fills. Capacity bounds memory; a crowded ranged
# population can overwrite an arrow that is still in flight.
MAX_PROJECTILES = 24

# Arrow flight model.  ARROW_LIFETIME bounds how long a missed arrow keeps
# marching before it self-despawns (MC arrows persist 60 s stuck in a wall,
# but for an RL env we drop them quickly to keep the pool free).  The visual
# radius is the half-extent of the rendered billboard quad and the sphere
# used for the player-hit test.
ARROW_LIFETIME = 3.0
ARROW_VISUAL_RADIUS = 0.14
# Vertical offset above a target's feet that ranged mobs aim at — roughly
# mid-torso for the 2.30-block player, matching where MC aims its bow shots.
PROJECTILE_TARGET_AIM_HEIGHT = 1.0
# Eye height (as a fraction of MOB_HEIGHT) the arrow launches from.
MOB_EYE_HEIGHT_FRACTION = 0.9

# Per-shot direction jitter (added to the unit aim vector before scaling by
# speed) so a ranged mob is not pixel-perfect — mirrors MC's bow inaccuracy,
# which scales with difficulty.  Small enough that it still threatens.
RANGED_INACCURACY = 0.06

# Distance band (blocks) a ranged mob tries to hold while aggroed: it walks in
# when farther than the max and backs away when closer than the min, otherwise
# it stands and fires.  Mirrors MC's bow-skeleton "kite at range" behaviour.
RANGED_KEEP_MIN_DIST = 4.0
RANGED_KEEP_MAX_DIST = 12.0


__all__ = [
    "ARROW_LIFETIME",
    "ARROW_VISUAL_RADIUS",
    "MAX_PROJECTILES",
    "MOB_EYE_HEIGHT_FRACTION",
    "PROJECTILE_TARGET_AIM_HEIGHT",
    "RANGED_INACCURACY",
    "RANGED_KEEP_MAX_DIST",
    "RANGED_KEEP_MIN_DIST",
    "CULL_MAX_DISTANCE_SQ",
    "HOVER_DEADBAND",
    "HOVER_DRIFT_SPEED",
    "HOVER_GROUND_SEARCH_DEPTH",
    "MAX_MOBS_PER_TILE",
    "MOB_COLLISION_RADIUS",
    "MOB_GRAVITY",
    "MOB_HALF_WIDTH",
    "MOB_HEIGHT",
    "MOB_SCREEN_RADIUS",
    "MOB_TILT_REST_HEIGHT",
    "MOB_VERTICAL_VIEW_LIMIT",
    "MOB_WALK_SPEED",
    "TILE_SIZE",
    "VIGNETTE_MAX_ALPHA",
    "VIGNETTE_RADIUS_START",
]
