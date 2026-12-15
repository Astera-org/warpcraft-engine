from __future__ import annotations

from warpcraft.engine.constants import PLAYER_HEIGHT
from warpcraft.engine.mob_specs import (
    MOB_LOGIC_AGGRESSIVE,
    MOB_LOGIC_PEACEFUL,
    MOB_LOGIC_PREDATOR,
    BaseMobSpec,
    MobAssets,
    MobAttack,
)
from warpcraft.resources import ResourceId

# Seconds an explosive mob's fuse burns once the player is inside its blast
# radius. Every mob a slot receives (reset, hostile spawn, passive refill)
# starts with a full fuse; a slot that kept 0 or a stale value detonated at
# once.
CREEPER_FUSE_SECONDS = 1.5

def _b3d_assets(model: str, texture: str, height_blocks: float) -> MobAssets:
    """Declare a logical model and skin slot. Generated art is the default;
    an asset directory may supply a B3D/OBJ model and PNG skin for that slot."""
    return MobAssets(
        model=ResourceId("warpcraft.resources", f"models/{model}"),
        textures=(ResourceId("warpcraft.resources", f"textures/{texture}"),),
        visual_height=height_blocks,
        billboard=False,
    )


ZOMBIE = BaseMobSpec(
    name="zombie",
    species_id=0,
    max_hp=20.0,
    max_speed=2.3,
    view_range=16.0,
    attack=MobAttack(range=1.0, damage_groups={"fleshy": 3.0}, cooldown=1.0),
    logic=MOB_LOGIC_PREDATOR,
    attack_chance=1.0,
    jump_height=1.0,
    predators=(),
    prey=("player",),
    assets=_b3d_assets("mobs_mc_zombie.b3d", "mobs_mc_zombie.png", PLAYER_HEIGHT * 1.0),
)

SKELETON = BaseMobSpec(
    name="skeleton",
    species_id=1,
    max_hp=20.0,
    max_speed=2.5,
    view_range=16.0,
    attack=MobAttack(
        range=1.0,
        damage_groups={"fleshy": 4.0},
        cooldown=1.5,
        is_ranged=True,
        projectile_speed=30.0,
    ),
    logic=MOB_LOGIC_PREDATOR,
    attack_chance=1.0,
    jump_height=1.0,
    predators=(),
    prey=("player",),
    assets=_b3d_assets("mobs_mc_skeleton.b3d", "mobs_mc_skeleton_with_bow.png", PLAYER_HEIGHT * 1.0),
)

CREEPER = BaseMobSpec(
    name="creeper",
    species_id=2,
    max_hp=20.0,
    max_speed=2.0,
    view_range=16.0,
    attack=MobAttack(range=1.5, damage_groups={"fleshy": 0.0}, cooldown=1.0),
    logic=MOB_LOGIC_PREDATOR,
    attack_chance=1.0,
    jump_height=1.0,
    predators=(),
    prey=("player",),
    blast_radius=3.0,
    blast_damage=49.0,
    assets=_b3d_assets("mobs_mc_creeper.b3d", "mobs_mc_creeper.png", PLAYER_HEIGHT * 0.95),
)

SPIDER = BaseMobSpec(
    name="spider",
    species_id=3,
    max_hp=16.0,
    max_speed=3.0,
    view_range=16.0,
    attack=MobAttack(range=1.0, damage_groups={"fleshy": 2.0}, cooldown=1.0),
    logic=MOB_LOGIC_AGGRESSIVE,
    attack_chance=0.6,
    jump_height=1.5,
    predators=(),
    prey=("player",),
    assets=_b3d_assets("mobs_mc_spider.b3d", "mobs_mc_spider.png", PLAYER_HEIGHT * 0.24),
)

WITCH = BaseMobSpec(
    name="witch",
    species_id=4,
    max_hp=26.0,
    max_speed=2.5,
    view_range=16.0,
    attack=MobAttack(range=1.0, damage_groups={"fleshy": 6.0}, cooldown=1.0),
    logic=MOB_LOGIC_PREDATOR,
    attack_chance=1.0,
    jump_height=1.0,
    predators=(),
    prey=("player",),
    assets=_b3d_assets("mobs_mc_witch.b3d", "mobs_mc_witch.png", PLAYER_HEIGHT * 1.0),
)

ENDERMAN = BaseMobSpec(
    name="enderman",
    species_id=5,
    max_hp=40.0,
    max_speed=3.0,
    view_range=16.0,
    attack=MobAttack(range=1.5, damage_groups={"fleshy": 7.0}, cooldown=1.0),
    logic=MOB_LOGIC_AGGRESSIVE,
    attack_chance=0.3,
    jump_height=2.0,
    predators=(),
    prey=("player",),
    assets=_b3d_assets("mobs_mc_enderman.b3d", "mobs_mc_enderman_with_eyes.png", PLAYER_HEIGHT * 1.5),
)

SLIME = BaseMobSpec(
    name="slime",
    species_id=6,
    max_hp=16.0,
    max_speed=4.0,
    view_range=16.0,
    attack=MobAttack(range=1.0, damage_groups={"fleshy": 4.0}, cooldown=1.0),
    logic=MOB_LOGIC_PREDATOR,
    attack_chance=1.0,
    jump_height=1.5,
    predators=(),
    prey=("player",),
    assets=_b3d_assets("mobs_mc_slime.b3d", "mobs_mc_slime.png", PLAYER_HEIGHT * 0.6),
)

COW = BaseMobSpec(
    name="cow",
    species_id=7,
    max_hp=10.0,
    max_speed=2.0,
    view_range=8.0,
    attack=MobAttack(range=0.0, damage_groups={"fleshy": 0.0}),
    logic=MOB_LOGIC_PEACEFUL,
    attack_chance=0.0,
    jump_height=1.0,
    predators=("wolf",),
    prey=(),
    assets=_b3d_assets("mobs_mc_cow.b3d", "mobs_mc_cow.png", PLAYER_HEIGHT * 0.55),
)

PIG = BaseMobSpec(
    name="pig",
    species_id=8,
    max_hp=10.0,
    max_speed=2.5,
    view_range=8.0,
    attack=MobAttack(range=0.0, damage_groups={"fleshy": 0.0}),
    logic=MOB_LOGIC_PEACEFUL,
    attack_chance=0.0,
    jump_height=1.0,
    predators=("wolf",),
    prey=(),
    assets=_b3d_assets("mobs_mc_pig.b3d", "mobs_mc_pig.png", PLAYER_HEIGHT * 0.55),
)

SHEEP = BaseMobSpec(
    name="sheep",
    species_id=9,
    max_hp=8.0,
    max_speed=2.3,
    view_range=8.0,
    attack=MobAttack(range=0.0, damage_groups={"fleshy": 0.0}),
    logic=MOB_LOGIC_PEACEFUL,
    attack_chance=0.0,
    jump_height=1.0,
    predators=("wolf",),
    prey=(),
    assets=_b3d_assets("mobs_mc_sheep.b3d", "mobs_mc_sheep_woolly.png", PLAYER_HEIGHT * 0.7),
)

CHICKEN = BaseMobSpec(
    name="chicken",
    species_id=10,
    max_hp=4.0,
    max_speed=2.5,
    view_range=8.0,
    attack=MobAttack(range=0.0, damage_groups={"fleshy": 0.0}),
    logic=MOB_LOGIC_PEACEFUL,
    attack_chance=0.0,
    jump_height=0.5,
    predators=("ocelot", "wolf"),
    prey=(),
    assets=_b3d_assets("mobs_mc_chicken.b3d", "mobs_mc_chicken.png", PLAYER_HEIGHT * 0.4),
)

RABBIT = BaseMobSpec(
    name="rabbit",
    species_id=11,
    max_hp=3.0,
    max_speed=6.0,                 # rabbits sprint at 0.6 — clearly the fastest passive
    view_range=8.0,
    attack=MobAttack(range=0.0, damage_groups={"fleshy": 0.0}),
    logic=MOB_LOGIC_PEACEFUL,
    attack_chance=0.0,
    jump_height=1.5,
    predators=("ocelot", "wolf"),
    prey=(),
    assets=_b3d_assets("mobs_mc_rabbit.b3d", "mobs_mc_rabbit_brown.png", PLAYER_HEIGHT * 0.25),
)

HORSE = BaseMobSpec(
    name="horse",
    species_id=12,
    max_hp=15.0,
    max_speed=2.25,
    view_range=8.0,
    attack=MobAttack(range=0.0, damage_groups={"fleshy": 0.0}),
    logic=MOB_LOGIC_PEACEFUL,
    attack_chance=0.0,
    jump_height=1.5,
    predators=(),
    prey=(),
    assets=_b3d_assets("mobs_mc_horse.b3d", "mobs_mc_horse_brown.png", PLAYER_HEIGHT * 1.1),
)

MOOSHROOM = BaseMobSpec(
    name="mooshroom",
    species_id=13,
    max_hp=10.0,
    max_speed=2.0,
    view_range=8.0,
    attack=MobAttack(range=0.0, damage_groups={"fleshy": 0.0}),
    logic=MOB_LOGIC_PEACEFUL,
    attack_chance=0.0,
    jump_height=1.0,
    predators=("wolf",),
    prey=(),
    assets=_b3d_assets("mobs_mc_cow.b3d", "mobs_mc_mooshroom.png", PLAYER_HEIGHT * 0.55),
)

OCELOT = BaseMobSpec(
    name="ocelot",
    species_id=14,
    max_hp=10.0,
    max_speed=3.0,
    view_range=12.0,
    attack=MobAttack(range=1.0, damage_groups={"fleshy": 3.0}),
    logic=MOB_LOGIC_AGGRESSIVE,    # only triggers on prey list (chicken)
    attack_chance=0.0,             # 0% vs player → never aggresses player
    jump_height=2.0,
    predators=(),
    prey=("chicken",),
    assets=_b3d_assets("mobs_mc_cat.b3d", "mobs_mc_cat_ocelot.png", PLAYER_HEIGHT * 0.15),
)

WOLF = BaseMobSpec(
    name="wolf",
    species_id=15,
    max_hp=8.0,
    max_speed=3.0,
    view_range=16.0,
    attack=MobAttack(range=1.0, damage_groups={"fleshy": 4.0}),
    logic=MOB_LOGIC_AGGRESSIVE,
    attack_chance=0.0,             # never picks fight with player
    jump_height=1.5,
    predators=(),
    prey=("sheep", "rabbit", "chicken"),
    assets=_b3d_assets("mobs_mc_wolf.b3d", "mobs_mc_wolf.png", PLAYER_HEIGHT * 0.25),
)

DIAMOND_MOB_CATALOG = (
    ZOMBIE,
    SKELETON,
    CREEPER,
    SPIDER,
    WITCH,
    ENDERMAN,
    SLIME,
    COW,
    PIG,
    SHEEP,
    CHICKEN,
    RABBIT,
    HORSE,
    MOOSHROOM,
    OCELOT,
    WOLF,
)


__all__ = [
    "CHICKEN",
    "COW",
    "CREEPER",
    "DIAMOND_MOB_CATALOG",
    "ENDERMAN",
    "HORSE",
    "MOOSHROOM",
    "OCELOT",
    "PIG",
    "RABBIT",
    "SHEEP",
    "SKELETON",
    "SLIME",
    "SPIDER",
    "WITCH",
    "WOLF",
    "ZOMBIE",
]
