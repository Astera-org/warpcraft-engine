# Author spawn-node rules and serialize their source-world metadata.
# Generators interpret these records; live actor storage belongs to the runtime.

from __future__ import annotations

from dataclasses import asdict, dataclass, fields


# ---------------------------------------------------------------------------
# Noise params — Luanti `NoiseParams` subset for 2D cluster masks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NoiseParams:
    """Luanti-style parameters for a 2D placement field.

    Generators apply offset and scale to an octave sum controlled by spread,
    persistence and lacunarity. The record stores authoring parameters; the
    CPU and device generators own their respective lattice samplers. It does
    not imply identical samples to Luanti Perlin noise.

    The seed combines with the world seed. Spread is an isotropic feature
    size in blocks; persistence scales amplitude and lacunarity scales
    frequency between octaves."""
    offset: float = 0.0
    scale: float = 1.0
    spread: int = 100
    seed: int = 0
    octaves: int = 1
    persistence: float = 1.0
    lacunarity: float = 2.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "NoiseParams":
        return cls(**d)


# ---------------------------------------------------------------------------
# Spawn node spec — Luanti `register_decoration` analogue
# ---------------------------------------------------------------------------

PLACEMENT_FILL_RATIO = "fill_ratio"
PLACEMENT_NOISE = "noise"


@dataclass(frozen=True)
class SpawnNodeSpec:
    """One unified spec: WHO to spawn + WHERE + HOW.

    Mirrors the parameter list of Luanti's `register_decoration` so an
    env author can describe a new animal habitat by editing a single
    record instead of adding a per-species branch in the world
    generator.

    Attributes:
        mob_type, species_weights:
            WHO to spawn at each registered node.  `species_weights`
            is a tuple of `(species_id, weight)` pairs — each pair
            names one catalog row and how strongly that row is
            preferred.  The weight has two meanings depending on the
            spawn mode below:
              * `spawn_radius == 0`  → weights are **probabilities**
                over which species hatches from the node.  They do
                not need to sum to 1 (the hatcher normalises), but
                they must be non-negative.  Pegasun uses
                `((F, 0.4), (M, 0.6))` to get 40 % female / 60 %
                male, sneachan uses a single entry `((SNEACHAN, 1.0),)`
                because it has no sex split in the original mod.
              * `spawn_radius > 0`   → weights are **density
                multipliers** for independent per-species density
                passes.  The Luanti cow herd runs two `spawnHerd`
                calls at the same density for cow and cow_male, so
                cows here use `((F, 1.0), (M, 1.0))` and every
                qualifying soil cell has `d` chance of hatching a
                female AND `d` chance of hatching a male.  A
                `((A, 2.0), (B, 1.0))` weighting would make A twice
                as dense as B in the herd.
        placement, fill_ratio, noise_params:
            HOW columns become candidate nodes.  Two strategies match
            Luanti's two decoration modes:
              * `"fill_ratio"` — independent Bernoulli per column with
                probability `fill_ratio`.  Matches Luanti's simple
                decoration with a numeric `fill_ratio`.
              * `"noise"` — each column accepts with probability
                `max(0, noise)` where `noise = offset + scale * fBm`.
                Matches Luanti's simple decoration with `noise_params`.
        y_min, y_max:
            Absolute Z band the generated surface must fall in.
            Env authors translate any Luanti-relative altitude rules.
        spawn_radius, density_min, density_max:
            How the generator interprets a spawn node when emitting candidates.
            `spawn_radius == 0` → one mob per node.
            `spawn_radius > 0`  → Luanti `spawnHerd` scan: pick a
            random density `d ∈ [density_min, density_max]` per node,
            then run one independent density pass per entry in
            `species_weights` at `d × weight` over nearby soil
            columns.

    The spec has no per-species budget. Device hatch passes impose
    candidate bounds and the runtime actor-pool capacity; excess
    candidates are dropped during generation, including streaming refills.
    """

    # -- WHO -----------------------------------------------------------------
    mob_type: str
    species_weights: tuple[tuple[int, float], ...]

    # -- HOW -----------------------------------------------------------------
    placement: str = PLACEMENT_FILL_RATIO
    fill_ratio: float = 0.0
    noise_params: NoiseParams | None = None

    # -- WHERE ---------------------------------------------------------------
    y_min: int = 1
    y_max: int = 1_000_000
    # Luanti `place_on` — restrict the surface blocks this spec accepts.
    # `None` means "use the generator's default soil_blocks set" (every
    # soil type is legal).  A frozenset narrows placement to e.g. only
    # grassland soil, mirroring the original mod's per-species
    # `grassland_on`, `duneland_on`, `all_soils_on` tables.
    surface_blocks: frozenset[int] | None = None

    # -- PER-NODE SPAWN -------------------------------------------------------
    spawn_radius: int = 0
    density_min: float = 0.0
    density_max: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.noise_params is not None:
            d["noise_params"] = self.noise_params.to_dict()
        if self.surface_blocks is not None:
            d["surface_blocks"] = sorted(int(b) for b in self.surface_blocks)
        d["species_weights"] = [
            [int(sid), float(w)] for sid, w in self.species_weights
        ]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SpawnNodeSpec":
        allowed = {f.name for f in fields(cls)}
        payload = {k: v for k, v in d.items() if k in allowed}
        np_entry = payload.get("noise_params")
        if isinstance(np_entry, dict):
            payload["noise_params"] = NoiseParams.from_dict(np_entry)
        surf = payload.get("surface_blocks")
        if surf is not None and not isinstance(surf, frozenset):
            payload["surface_blocks"] = frozenset(int(b) for b in surf)
        weights = payload.get("species_weights")
        if weights is not None:
            payload["species_weights"] = tuple(
                (int(entry[0]), float(entry[1])) for entry in weights
            )
        return cls(**payload)


# ---------------------------------------------------------------------------
# Spawn node registry — maps (x, y, z) positions to specs
# ---------------------------------------------------------------------------

class SpawnNodeRegistry:
    """CPU-side registry mapping spawn-node positions to their specs.

    Serializes to/from a plain list-of-dicts for storage in SourceWorld
    metadata.  The voxel array holds the BLOCK_SPAWN_NODE markers; this
    registry holds the attributes.
    """

    def __init__(self) -> None:
        self._nodes: dict[tuple[int, int, int], SpawnNodeSpec] = {}

    def register(self, x: int, y: int, z: int, spec: SpawnNodeSpec) -> None:
        self._nodes[(x, y, z)] = spec

    def unregister(self, x: int, y: int, z: int) -> None:
        """Remove a source-world spawn-node metadata entry if present."""
        self._nodes.pop((x, y, z), None)

    def get(self, x: int, y: int, z: int) -> SpawnNodeSpec | None:
        return self._nodes.get((x, y, z))

    def all_nodes(self) -> dict[tuple[int, int, int], SpawnNodeSpec]:
        return dict(self._nodes)

    def nodes_by_type(self, mob_type: str) -> list[tuple[int, int, int]]:
        """Return positions of all nodes with the given mob_type."""
        return [pos for pos, spec in self._nodes.items() if spec.mob_type == mob_type]

    def spec_for_type(self, mob_type: str) -> SpawnNodeSpec | None:
        """Return the spec for the first node of this type."""
        for spec in self._nodes.values():
            if spec.mob_type == mob_type:
                return spec
        return None

    def __len__(self) -> int:
        return len(self._nodes)

    # ── Serialization ────────────────────────────────────────────────────

    def to_metadata(self) -> list[dict]:
        """Serialize to a JSON-friendly list for SourceWorld metadata."""
        entries = []
        for (x, y, z), spec in self._nodes.items():
            entry = spec.to_dict()
            entry["x"] = x
            entry["y"] = y
            entry["z"] = z
            entries.append(entry)
        return entries

    @classmethod
    def from_metadata(cls, entries: list[dict]) -> "SpawnNodeRegistry":
        """Deserialize from SourceWorld metadata."""
        registry = cls()
        for entry in entries:
            d = dict(entry)
            x = d.pop("x")
            y = d.pop("y")
            z = d.pop("z")
            registry.register(x, y, z, SpawnNodeSpec.from_dict(d))
        return registry


__all__ = [
    "NoiseParams",
    "PLACEMENT_FILL_RATIO",
    "PLACEMENT_NOISE",
    "SpawnNodeRegistry",
    "SpawnNodeSpec",
]
