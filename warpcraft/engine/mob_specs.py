from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import warp as wp

from warpcraft.resources import ResourceId
from warpcraft.resources.asset_directory import load_visual_texture, resolve_asset_directory, resolve_model_override
from warpcraft.resources.generated_visuals import generate_mob_mesh
from .luanti_model import (
    _DEFAULT_PIXELS_PER_BLOCK,
    _load_model_mesh,
    _resize_tile_rgba,
)

MOB_LOGIC_PEACEFUL = 0
"""Peaceful brain: wanders, never aggresses the player.  Used by cow
and pegasun females today."""

MOB_LOGIC_AGGRESSIVE = 1
"""Aggressive brain: aggresses on a per-species `attack_chance` roll
when the player walks into view range.  Used by cow bulls, pegasun
males, gazelle males, lavaox males, and kubwakubwa."""

MOB_LOGIC_PREDATOR = 2
"""Predator brain: always aggresses on the player when in view.
Used by wolves (both sexes)."""

@dataclass(frozen=True)
class MobAttack:
    """Melee attack description — mirrors mobkit's `attack` table.

    `damage_groups` maps damage-type names to amounts. Current player and
    mob-combat paths read the `"fleshy"` amount into the species table.

    `cooldown` is the per-species reload window (seconds) after a
    successful bite. It defaults to 3.5 s, the value of
    `constants.MOB_ATTACK_COOLDOWN`; faster predators (puma, darkasthaan)
    and slower ones (cow, gazelle) override it.
    """

    range: float                          # melee range in blocks
    damage_groups: Mapping[str, float]    # e.g. {"fleshy": 300.0}
    cooldown: float = 3.5                 # seconds between hits
    is_ranged: bool = False               # True → mob shoots a projectile instead of biting (skeleton bow, witch potion)
    projectile_speed: float = 0.0         # launch speed (blocks/sec) for ranged attacks; 0 for melee


@dataclass(frozen=True)
class MobAssets:
    """Logical visual slots for one mob. The default mesh and skin are generated.

    User B3D/OBJ geometry and PNG skins are selected from the asset directory.
    visual_height normalizes either geometry to the task's intended height.
    Billboard species use a generated cross mesh with the same skin override.
    Resource IDs describe filenames, not bundled third-party art.
    """
    model: ResourceId | None = None         # external mesh slot; None for billboard mobs
    textures: tuple[ResourceId, ...] = ()   # generated or external skins, in atlas order
    visual_height: float | None = None      # optional uniform rescale target, in blocks
    billboard: bool = False                 # True → synthesise an X-cross sprite mesh instead of loading `.b3d`


@dataclass(frozen=True)
class BaseMobSpec:
    name: str               # diagnostic tag, not read by kernels
    species_id: int         # authoritative id used on GPU, in metadata, and by every consumer
    max_hp: float
    max_speed: float        # blocks per second (walking)
    view_range: float       # blocks (not squared; `build_species_table` squares)
    attack: MobAttack
    logic: int              # one of MOB_LOGIC_*
    attack_chance: float = 0.6
    jump_height: float = 0.0
    hover_height: float = 0.0
    predators: tuple[str, ...] = ()
    prey: tuple[str, ...] = ()
    friends: tuple[str, ...] = ()
    assets: MobAssets | None = None
    emission_block_id: int = 0
    emission_chance_per_second: float = 0.0
    blast_radius: float = 0.0
    blast_chance_per_second: float = 0.0
    blast_damage: float = 0.0
    energy_max: float = 0.0
    energy_drain_per_second: float = 0.0
    lifespan_seconds: float = 0.0
    flora_eat_chance_per_second: float = 0.0
    flora_eat_energy_gain: float = 0.0
    flora_eat_destroys_block: int = 0
    night_walk_to_idle_bias: float = 0.0
    flees_player: bool = False
    idle_orbit_speed: float = 0.0
    heal_rate_per_second: float = 0.0
    egg_block_id: int = 0
    birth_chance_per_second: float = 0.0
    egg_energy_cost: float = 0.0
    offspring_species: str = ""
    birth_litter_size: int = 1
    hunt_energy_fraction: float = 0.0
    predator_hunger_gates_player: bool = False
    eats_player_eggs: bool = False
    min_temp_celsius: float = -1.0e9
    max_temp_celsius: float = 1.0e9
    drops_skipfungus_carcass: bool = False
    non_physical: bool = False
    hibernates: bool = False
    hibernate_energy_threshold: float = 1000.0
    hibernate_drain_factor: float = 0.005
    carcass_level: int = 0
    carcass_energy_value: float = 0.0
    eats_carcass: bool = False
    eats_carcass_min_level: int = 1
    eats_carcass_max_level: int = 4
    eats_carcass_radius: float = 3.0
    flock_min_dist: float = 0.0
    flock_chance_per_second: float = 0.05


@wp.struct
class MobSpeciesTable:
    num_species: int
    max_hp: wp.array(dtype=wp.float32)
    max_speed: wp.array(dtype=wp.float32)
    view_range_sq: wp.array(dtype=wp.float32)
    attack_range_sq: wp.array(dtype=wp.float32)
    attack_damage_fleshy: wp.array(dtype=wp.float32)
    attack_cooldown: wp.array(dtype=wp.float32)
    attack_is_ranged: wp.array(dtype=wp.int32)        # 1 → fires a projectile from `view_range`; 0 → melee contact
    projectile_speed: wp.array(dtype=wp.float32)      # launch speed (blocks/sec) for ranged species
    logic: wp.array(dtype=wp.int32)
    attack_chance: wp.array(dtype=wp.float32)
    jump_height: wp.array(dtype=wp.float32)
    hover_height: wp.array(dtype=wp.float32)
    billboard: wp.array(dtype=wp.int32)
    predator_mask: wp.array(dtype=wp.int32)
    prey_mask: wp.array(dtype=wp.int32)
    friend_mask: wp.array(dtype=wp.int32)
    flock_min_dist_sq: wp.array(dtype=wp.float32)
    flock_chance_per_second: wp.array(dtype=wp.float32)
    emission_block_id: wp.array(dtype=wp.int32)
    emission_chance_per_second: wp.array(dtype=wp.float32)
    blast_radius: wp.array(dtype=wp.float32)
    blast_chance_per_second: wp.array(dtype=wp.float32)
    blast_damage: wp.array(dtype=wp.float32)
    energy_max: wp.array(dtype=wp.float32)
    energy_drain_per_second: wp.array(dtype=wp.float32)
    lifespan_seconds: wp.array(dtype=wp.float32)
    flora_eat_chance_per_second: wp.array(dtype=wp.float32)
    flora_eat_energy_gain: wp.array(dtype=wp.float32)
    flora_eat_destroys_block: wp.array(dtype=wp.int32)
    night_walk_to_idle_bias: wp.array(dtype=wp.float32)
    flees_player: wp.array(dtype=wp.int32)
    idle_orbit_speed: wp.array(dtype=wp.float32)
    heal_rate_per_second: wp.array(dtype=wp.float32)
    egg_block_id: wp.array(dtype=wp.int32)
    birth_chance_per_second: wp.array(dtype=wp.float32)
    egg_energy_cost: wp.array(dtype=wp.float32)
    offspring_species_id: wp.array(dtype=wp.int32)
    birth_litter_size: wp.array(dtype=wp.int32)
    hunt_energy_fraction: wp.array(dtype=wp.float32)
    predator_hunger_gates_player: wp.array(dtype=wp.uint8)
    eats_player_eggs: wp.array(dtype=wp.uint8)
    min_temp_celsius: wp.array(dtype=wp.float32)
    max_temp_celsius: wp.array(dtype=wp.float32)
    drops_skipfungus_carcass: wp.array(dtype=wp.uint8)
    non_physical: wp.array(dtype=wp.uint8)
    hibernates: wp.array(dtype=wp.uint8)
    hibernate_energy_threshold: wp.array(dtype=wp.float32)
    hibernate_drain_factor: wp.array(dtype=wp.float32)
    carcass_level: wp.array(dtype=wp.int32)
    carcass_energy_value: wp.array(dtype=wp.float32)
    eats_carcass: wp.array(dtype=wp.uint8)
    eats_carcass_min_level: wp.array(dtype=wp.int32)
    eats_carcass_max_level: wp.array(dtype=wp.int32)
    eats_carcass_radius_sq: wp.array(dtype=wp.float32)


def build_species_table(
    specs: Sequence[BaseMobSpec],
    *,
    device,
) -> MobSpeciesTable:
    """Marshal a Python catalog into GPU-resident arrays.

    Every spec declares its own `species_id`, and that id doubles as
    the row index into every GPU array in the returned table — we
    validate the ids form a dense 0..N-1 sequence here so there is no
    silent mismatch later when a kernel reads `table.field[spec_id]`.
    Pre-generated mob positions in world metadata store the same
    id, so the contract must survive a reset.
    """
    n = len(specs)
    if n == 0:
        raise ValueError("build_species_table requires at least one spec")
    for expected, spec in enumerate(specs):
        if spec.species_id != expected:
            raise ValueError(
                f"species catalog must be sorted by species_id with no gaps; "
                f"position {expected} holds species '{spec.name}' "
                f"whose id is {spec.species_id}"
            )

    if n > 32:
        raise ValueError(
            f"build_species_table: >32 species ({n}) does not fit in an int32 bitmask"
        )
    name_to_id: dict[str, int] = {spec.name: spec.species_id for spec in specs}
    predator_masks = np.zeros(n, dtype=np.int32)
    prey_masks = np.zeros(n, dtype=np.int32)
    friend_masks = np.zeros(n, dtype=np.int32)
    for spec in specs:
        for pred_name in spec.predators:
            if pred_name == "player":
                continue
            if pred_name not in name_to_id:
                raise ValueError(
                    f"species '{spec.name}' lists unknown predator '{pred_name}' "
                    f"— must match a catalog species name"
                )
            predator_masks[spec.species_id] |= np.int32(1) << np.int32(name_to_id[pred_name])
        for prey_name in spec.prey:
            if prey_name == "player":
                continue
            if prey_name not in name_to_id:
                raise ValueError(
                    f"species '{spec.name}' lists unknown prey '{prey_name}' "
                    f"— must match a catalog species name"
                )
            prey_masks[spec.species_id] |= np.int32(1) << np.int32(name_to_id[prey_name])
        for friend_name in spec.friends:
            if friend_name not in name_to_id:
                raise ValueError(
                    f"species '{spec.name}' lists unknown friend '{friend_name}' "
                    f"— must match a catalog species name"
                )
            friend_masks[spec.species_id] |= np.int32(1) << np.int32(name_to_id[friend_name])

    t = MobSpeciesTable()
    t.num_species = int(n)
    t.max_hp = wp.array(
        np.asarray([s.max_hp for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.max_speed = wp.array(
        np.asarray([s.max_speed for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.view_range_sq = wp.array(
        np.asarray([s.view_range * s.view_range for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.attack_range_sq = wp.array(
        np.asarray(
            [s.attack.range * s.attack.range for s in specs],
            dtype=np.float32,
        ),
        dtype=wp.float32, device=device,
    )
    t.attack_damage_fleshy = wp.array(
        np.asarray(
            [float(s.attack.damage_groups.get("fleshy", 0.0)) for s in specs],
            dtype=np.float32,
        ),
        dtype=wp.float32, device=device,
    )
    t.attack_cooldown = wp.array(
        np.asarray([float(s.attack.cooldown) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.attack_is_ranged = wp.array(
        np.asarray([1 if s.attack.is_ranged else 0 for s in specs], dtype=np.int32),
        dtype=wp.int32, device=device,
    )
    t.projectile_speed = wp.array(
        np.asarray([float(s.attack.projectile_speed) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.logic = wp.array(
        np.asarray([int(s.logic) for s in specs], dtype=np.int32),
        dtype=wp.int32, device=device,
    )
    t.attack_chance = wp.array(
        np.asarray([float(s.attack_chance) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.jump_height = wp.array(
        np.asarray([float(s.jump_height) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.hover_height = wp.array(
        np.asarray([float(s.hover_height) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.billboard = wp.array(
        np.asarray(
            [
                1 if (s.assets is not None and s.assets.billboard) else 0
                for s in specs
            ],
            dtype=np.int32,
        ),
        dtype=wp.int32, device=device,
    )
    t.predator_mask = wp.array(predator_masks, dtype=wp.int32, device=device)
    t.prey_mask = wp.array(prey_masks, dtype=wp.int32, device=device)
    t.friend_mask = wp.array(friend_masks, dtype=wp.int32, device=device)
    t.flock_min_dist_sq = wp.array(
        np.asarray([float(s.flock_min_dist) ** 2 for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.flock_chance_per_second = wp.array(
        np.asarray([float(s.flock_chance_per_second) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.emission_block_id = wp.array(
        np.asarray([int(s.emission_block_id) for s in specs], dtype=np.int32),
        dtype=wp.int32, device=device,
    )
    t.emission_chance_per_second = wp.array(
        np.asarray([float(s.emission_chance_per_second) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.blast_radius = wp.array(
        np.asarray([float(s.blast_radius) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.blast_chance_per_second = wp.array(
        np.asarray([float(s.blast_chance_per_second) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.blast_damage = wp.array(
        np.asarray([float(s.blast_damage) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.energy_max = wp.array(
        np.asarray([float(s.energy_max) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.energy_drain_per_second = wp.array(
        np.asarray([float(s.energy_drain_per_second) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.lifespan_seconds = wp.array(
        np.asarray([float(s.lifespan_seconds) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.flora_eat_chance_per_second = wp.array(
        np.asarray([float(s.flora_eat_chance_per_second) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.flora_eat_energy_gain = wp.array(
        np.asarray([float(s.flora_eat_energy_gain) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.flora_eat_destroys_block = wp.array(
        np.asarray([int(s.flora_eat_destroys_block) for s in specs], dtype=np.int32),
        dtype=wp.int32, device=device,
    )
    t.night_walk_to_idle_bias = wp.array(
        np.asarray([float(s.night_walk_to_idle_bias) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.flees_player = wp.array(
        np.asarray([int(bool(s.flees_player)) for s in specs], dtype=np.int32),
        dtype=wp.int32, device=device,
    )
    t.idle_orbit_speed = wp.array(
        np.asarray([float(s.idle_orbit_speed) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.heal_rate_per_second = wp.array(
        np.asarray([float(s.heal_rate_per_second) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.egg_block_id = wp.array(
        np.asarray([int(s.egg_block_id) for s in specs], dtype=np.int32),
        dtype=wp.int32, device=device,
    )
    t.birth_chance_per_second = wp.array(
        np.asarray([float(s.birth_chance_per_second) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.egg_energy_cost = wp.array(
        np.asarray([float(s.egg_energy_cost) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    offspring_ids = []
    for s in specs:
        if s.offspring_species:
            if s.offspring_species not in name_to_id:
                raise ValueError(
                    f"species '{s.name}' lists unknown offspring '{s.offspring_species}' "
                    f"— must match a catalog species name"
                )
            offspring_ids.append(name_to_id[s.offspring_species])
        else:
            offspring_ids.append(int(s.species_id))
    t.offspring_species_id = wp.array(
        np.asarray(offspring_ids, dtype=np.int32),
        dtype=wp.int32, device=device,
    )
    t.birth_litter_size = wp.array(
        np.asarray([max(1, int(s.birth_litter_size)) for s in specs], dtype=np.int32),
        dtype=wp.int32, device=device,
    )
    t.hunt_energy_fraction = wp.array(
        np.asarray([float(s.hunt_energy_fraction) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.predator_hunger_gates_player = wp.array(
        np.asarray([1 if s.predator_hunger_gates_player else 0 for s in specs], dtype=np.uint8),
        dtype=wp.uint8, device=device,
    )
    t.eats_player_eggs = wp.array(
        np.asarray([1 if s.eats_player_eggs else 0 for s in specs], dtype=np.uint8),
        dtype=wp.uint8, device=device,
    )
    t.min_temp_celsius = wp.array(
        np.asarray([float(s.min_temp_celsius) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.max_temp_celsius = wp.array(
        np.asarray([float(s.max_temp_celsius) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.drops_skipfungus_carcass = wp.array(
        np.asarray([1 if s.drops_skipfungus_carcass else 0 for s in specs], dtype=np.uint8),
        dtype=wp.uint8, device=device,
    )
    t.non_physical = wp.array(
        np.asarray([1 if s.non_physical else 0 for s in specs], dtype=np.uint8),
        dtype=wp.uint8, device=device,
    )
    t.hibernates = wp.array(
        np.asarray([1 if s.hibernates else 0 for s in specs], dtype=np.uint8),
        dtype=wp.uint8, device=device,
    )
    t.hibernate_energy_threshold = wp.array(
        np.asarray([float(s.hibernate_energy_threshold) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.hibernate_drain_factor = wp.array(
        np.asarray([float(s.hibernate_drain_factor) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.carcass_level = wp.array(
        np.asarray([int(s.carcass_level) for s in specs], dtype=np.int32),
        dtype=wp.int32, device=device,
    )
    t.carcass_energy_value = wp.array(
        np.asarray([float(s.carcass_energy_value) for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    t.eats_carcass = wp.array(
        np.asarray([1 if s.eats_carcass else 0 for s in specs], dtype=np.uint8),
        dtype=wp.uint8, device=device,
    )
    t.eats_carcass_min_level = wp.array(
        np.asarray([int(s.eats_carcass_min_level) for s in specs], dtype=np.int32),
        dtype=wp.int32, device=device,
    )
    t.eats_carcass_max_level = wp.array(
        np.asarray([int(s.eats_carcass_max_level) for s in specs], dtype=np.int32),
        dtype=wp.int32, device=device,
    )
    t.eats_carcass_radius_sq = wp.array(
        np.asarray([float(s.eats_carcass_radius) ** 2 for s in specs], dtype=np.float32),
        dtype=wp.float32, device=device,
    )
    return t


def _make_billboard_quad_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(vertices, uvs, tris)` for a 1-quad double-sided sprite.

    Four vertices, four triangles (two front-facing, two back-facing
    with reversed winding so the sprite reads right-side-up whether
    the camera looks at the +normal or -normal side).
    """
    vertices = np.array([
        [-0.5, 0.0, 0.0],   # 0 BL
        [ 0.5, 0.0, 0.0],   # 1 BR
        [ 0.5, 1.0, 0.0],   # 2 TR
        [-0.5, 1.0, 0.0],   # 3 TL
    ], dtype=np.float32)

    uvs = np.array([
        [0.0, 1.0],
        [1.0, 1.0],
        [1.0, 0.0],
        [0.0, 0.0],
    ], dtype=np.float32)

    tris = np.array([
        [0, 1, 2], [0, 2, 3],   # +normal face (CCW seen from +Z)
        [0, 2, 1], [0, 3, 2],   # -normal face (reversed winding)
    ], dtype=np.uint32)

    return vertices, uvs, tris


def build_mob_mesh_bank(
    mesh_groups: Sequence[Sequence[BaseMobSpec]],
    *,
    num_catalog_species: int,
    device: str,
    torch_device: object,
    tile_size: int = 128,
    pixels_per_block: float = _DEFAULT_PIXELS_PER_BLOCK,
) -> dict:
    """Build one unified GPU bank for every triangle-mesh species.

    `mesh_groups` is a list where each element is a tuple of
    `BaseMobSpec` that share the same logical mesh slot — typically
    the two sex variants of one animal.  For each group we:

      * generate geometry or load its external B3D/OBJ, applying the
        standard Blitz3D→warpcraft axis remap + pixels/block scale
        + ground alignment, and produce a per-triangle `tri_verts`
        and `tri_uvs` slab;
      * stack every generated or user-provided skin onto a running mega-atlas (one
        TILE_SIZE row band per variant across ALL species);
      * record the group's slice bounds in `tri_offset` / `num_tris`
        and its bounding-sphere radius, and write the per-species
        lookup rows so the render kernel can route a `species_id`
        through to the right geometry + texture tile without any
        per-species branching.

    Missing external geometry uses the generated body/head/leg mesh. Invalid
    user geometry raises with its path; species never disappear silently.

    Returns a dict with Warp views suitable for the render kernel's
        shared `mesh_*` argument bank.
    """
    import torch

    tri_verts_blocks: list[np.ndarray] = []
    tri_uvs_blocks: list[np.ndarray] = []
    tile_blocks: list[np.ndarray] = []

    tri_offset_list: list[int] = []
    num_tris_list: list[int] = []
    bounding_radius_sq_list: list[float] = []
    bounding_center_z_list: list[float] = []

    species_row = np.full(int(num_catalog_species), -1, dtype=np.int32)
    species_tile = np.full(int(num_catalog_species), -1, dtype=np.int32)
    species_billboard = np.zeros(int(num_catalog_species), dtype=np.int32)

    tri_cursor = 0
    tile_cursor = 0
    row_cursor = 0

    for group in mesh_groups:
        if not group:
            continue
        head = group[0]
        if head.assets is None:
            print(
                f"[build_mob_mesh_bank] spec '{head.name}' has no assets; "
                f"skipping group"
            )
            continue
        head_is_billboard = bool(head.assets.billboard)
        model_resource = None if head_is_billboard else head.assets.model
        visual_height = head.assets.visual_height
        for spec in group:
            if spec.assets is None:
                raise ValueError(f"mesh group entry '{spec.name}' has no assets")
            spec_is_billboard = bool(spec.assets.billboard)
            spec_model_resource = None if spec_is_billboard else spec.assets.model
            if spec_is_billboard != head_is_billboard or spec_model_resource != model_resource:
                raise ValueError(
                    f"mesh group mixes geometry: '{head.name}' uses "
                    f"{model_resource if not head_is_billboard else '<billboard>'}, "
                    f"'{spec.name}' uses "
                    f"{spec_model_resource if not spec_is_billboard else '<billboard>'}"
                )
            if spec.assets.visual_height != visual_height:
                raise ValueError(
                    f"mesh group mixes visual_height: '{head.name}' uses "
                    f"{visual_height}, '{spec.name}' uses {spec.assets.visual_height}"
                )

        if head_is_billboard:
            vertices_blitz, uvs, tris = _make_billboard_quad_mesh()
            _root = None
        else:
            model_path = resolve_model_override(model_resource, resolve_asset_directory())
            if model_path is None:
                vertices_blitz, uvs, tris = generate_mob_mesh()
            else:
                try:
                    vertices_blitz, uvs, tris, _root = _load_model_mesh(model_path)
                except ModuleNotFoundError:
                    raise
                except Exception as exc:
                    raise ValueError(f"invalid model override {model_path}: {exc}") from exc
            if (vertices_blitz.size == 0 or tris.size == 0
                    or not np.isfinite(vertices_blitz).all() or not np.isfinite(uvs).all()
                    or int(tris.max()) >= len(vertices_blitz) or len(uvs) != len(vertices_blitz)):
                raise ValueError(f"invalid geometry for {model_resource.relative_path}")

        vertices_warp = np.empty_like(vertices_blitz)
        vertices_warp[:, 0] = vertices_blitz[:, 0]
        vertices_warp[:, 1] = -vertices_blitz[:, 2]
        vertices_warp[:, 2] = vertices_blitz[:, 1]
        inv = 1.0 / float(pixels_per_block)
        vertices_warp *= inv
        z_shift = float(vertices_warp[:, 2].min())
        vertices_warp[:, 2] -= z_shift
        if visual_height is not None:
            current_height = float(vertices_warp[:, 2].max() - vertices_warp[:, 2].min())
            if current_height > 1.0e-9:
                scale = float(visual_height) / current_height
                vertices_warp *= scale
                vertices_warp[:, 2] -= float(vertices_warp[:, 2].min())

        tris64 = tris.astype(np.int64)
        group_tri_verts = np.ascontiguousarray(
            vertices_warp[tris64].astype(np.float32),
        )
        group_tri_uvs = np.ascontiguousarray(uvs[tris64].astype(np.float32))
        group_num_tris = int(group_tri_verts.shape[0])
        group_center_z = 0.5 * float(vertices_warp[:, 2].min() + vertices_warp[:, 2].max())
        dz = vertices_warp[:, 2] - group_center_z
        group_br_sq = float(
            (vertices_warp[:, 0] ** 2 + vertices_warp[:, 1] ** 2 + dz ** 2).max()
        ) * 1.05

        tri_verts_blocks.append(group_tri_verts)
        tri_uvs_blocks.append(group_tri_uvs)
        tri_offset_list.append(tri_cursor)
        num_tris_list.append(group_num_tris)
        bounding_radius_sq_list.append(group_br_sq)
        bounding_center_z_list.append(float(group_center_z))
        tri_cursor += group_num_tris

        for spec in group:
            assert spec.assets is not None  # checked above
            for texture_resource in spec.assets.textures:
                tex_rgba = load_visual_texture(texture_resource, resolve_asset_directory())
                tile_blocks.append(_resize_tile_rgba(tex_rgba, tile_size))
                species_row[spec.species_id] = row_cursor
                species_tile[spec.species_id] = tile_cursor
                if head_is_billboard:
                    species_billboard[spec.species_id] = 1
                tile_cursor += 1
        row_cursor += 1

    if not tri_verts_blocks:
        return _empty_mesh_bank(
            num_catalog_species=int(num_catalog_species),
            device=device, torch_device=torch_device,
            tile_size=tile_size,
        )

    concat_tri_verts = np.concatenate(tri_verts_blocks, axis=0)
    concat_tri_uvs = np.concatenate(tri_uvs_blocks, axis=0)
    mega_atlas = np.ascontiguousarray(np.concatenate(tile_blocks, axis=0))

    atlas = wp.Texture2D(
        data=mega_atlas,
        filter_mode=0,
        address_mode=1,
        normalized_coords=True,
        device=device,
    )
    tri_verts_t = torch.from_numpy(concat_tri_verts).to(torch_device)
    tri_uvs_t = torch.from_numpy(concat_tri_uvs).to(torch_device)
    species_row_t = torch.from_numpy(np.ascontiguousarray(species_row)).to(torch_device)
    species_tile_t = torch.from_numpy(np.ascontiguousarray(species_tile)).to(torch_device)
    species_billboard_t = torch.from_numpy(
        np.ascontiguousarray(species_billboard)
    ).to(torch_device)
    tri_offset_t = torch.from_numpy(
        np.asarray(tri_offset_list, dtype=np.int32)
    ).to(torch_device)
    num_tris_t = torch.from_numpy(
        np.asarray(num_tris_list, dtype=np.int32)
    ).to(torch_device)
    bounding_t = torch.from_numpy(
        np.asarray(bounding_radius_sq_list, dtype=np.float32)
    ).to(torch_device)
    bounding_center_z_t = torch.from_numpy(
        np.asarray(bounding_center_z_list, dtype=np.float32)
    ).to(torch_device)

    return {
        "atlas": atlas,
        "total_tiles": int(tile_cursor),
        "tri_verts_wp": wp.from_torch(tri_verts_t, dtype=wp.float32),
        "tri_uvs_wp": wp.from_torch(tri_uvs_t, dtype=wp.float32),
        "species_row_wp": wp.from_torch(species_row_t, dtype=wp.int32),
        "species_tile_wp": wp.from_torch(species_tile_t, dtype=wp.int32),
        "species_billboard_wp": wp.from_torch(species_billboard_t, dtype=wp.int32),
        "tri_offset_wp": wp.from_torch(tri_offset_t, dtype=wp.int32),
        "num_tris_wp": wp.from_torch(num_tris_t, dtype=wp.int32),
        "bounding_radius_sq_wp": wp.from_torch(bounding_t, dtype=wp.float32),
        "bounding_center_z_wp": wp.from_torch(bounding_center_z_t, dtype=wp.float32),
        "species_row_cpu": species_row,
        "_torch_tensors": [
            tri_verts_t, tri_uvs_t, species_row_t, species_tile_t,
            species_billboard_t,
            tri_offset_t, num_tris_t, bounding_t, bounding_center_z_t,
        ],
    }


def _empty_mesh_bank(
    *,
    num_catalog_species: int,
    device: str,
    torch_device: object,
    tile_size: int,
) -> dict:
    """Zero-mesh fallback bank used when no mesh species loaded.

    Warp still needs legal arrays to bind to the kernel's mesh
    parameters, so we hand back single-row stubs with all
    `species_row` entries set to -1 (the kernel dispatch treats that
    as "not a mesh species").
    """
    import torch

    atlas_np = np.zeros((tile_size, tile_size, 4), dtype=np.uint8)
    atlas = wp.Texture2D(
        data=atlas_np,
        filter_mode=0,
        address_mode=1,
        normalized_coords=True,
        device=device,
    )
    tri_verts_t = torch.zeros((1, 3, 3), dtype=torch.float32, device=torch_device)
    tri_uvs_t = torch.zeros((1, 3, 2), dtype=torch.float32, device=torch_device)
    species_row_t = torch.full(
        (int(num_catalog_species),), -1, dtype=torch.int32, device=torch_device,
    )
    species_tile_t = torch.full(
        (int(num_catalog_species),), -1, dtype=torch.int32, device=torch_device,
    )
    species_billboard_t = torch.zeros(
        (int(num_catalog_species),), dtype=torch.int32, device=torch_device,
    )
    tri_offset_t = torch.zeros(1, dtype=torch.int32, device=torch_device)
    num_tris_t = torch.zeros(1, dtype=torch.int32, device=torch_device)
    bounding_t = torch.zeros(1, dtype=torch.float32, device=torch_device)
    bounding_center_z_t = torch.zeros(1, dtype=torch.float32, device=torch_device)
    return {
        "atlas": atlas,
        "total_tiles": 1,
        "tri_verts_wp": wp.from_torch(tri_verts_t, dtype=wp.float32),
        "tri_uvs_wp": wp.from_torch(tri_uvs_t, dtype=wp.float32),
        "species_row_wp": wp.from_torch(species_row_t, dtype=wp.int32),
        "species_tile_wp": wp.from_torch(species_tile_t, dtype=wp.int32),
        "species_billboard_wp": wp.from_torch(species_billboard_t, dtype=wp.int32),
        "tri_offset_wp": wp.from_torch(tri_offset_t, dtype=wp.int32),
        "num_tris_wp": wp.from_torch(num_tris_t, dtype=wp.int32),
        "bounding_radius_sq_wp": wp.from_torch(bounding_t, dtype=wp.float32),
        "bounding_center_z_wp": wp.from_torch(bounding_center_z_t, dtype=wp.float32),
        "species_row_cpu": np.full(int(num_catalog_species), -1, dtype=np.int32),
        "_torch_tensors": [
            tri_verts_t, tri_uvs_t, species_row_t, species_tile_t,
            species_billboard_t,
            tri_offset_t, num_tris_t, bounding_t, bounding_center_z_t,
        ],
    }


__all__ = [
    "BaseMobSpec",
    "MobAssets",
    "MobAttack",
    "MobSpeciesTable",
    "MOB_LOGIC_AGGRESSIVE",
    "MOB_LOGIC_PEACEFUL",
    "MOB_LOGIC_PREDATOR",
    "build_mob_mesh_bank",
    "build_species_table",
]
