from __future__ import annotations


class _NoiseParams:
    __slots__ = ("offset", "scale", "spread", "seed", "octaves",
                 "persistence", "lacunarity", "_composed_seed")

    def __init__(self, offset: float, scale: float,
                 spread: tuple[float, float, float],
                 seed: int, octaves: int,
                 persistence: float, lacunarity: float,
                 *, world_seed: int):
        self.offset = float(offset)
        self.scale = float(scale)
        self.spread = (float(spread[0]), float(spread[1]), float(spread[2]))

        self.seed = int(seed)
        self.octaves = int(octaves)
        self.persistence = float(persistence)
        self.lacunarity = float(lacunarity)
        self._composed_seed = (int(world_seed) + self.seed) & 0x7FFFFFFF


def _make_params(world_seed: int) -> dict[str, _NoiseParams]:
    return {
        "terrain_height":      _NoiseParams(
            -12.0, 34.0, (192, 192, 192), 5202, 6, 0.5, 2.0, world_seed=world_seed),
        "rivers":              _NoiseParams(
            0.0,  1.0,  (128, 128, 128), -6050, 5, 0.6, 2.0, world_seed=world_seed),
        "valley_depth":        _NoiseParams(
            6.0,  3.0,  (144, 144, 144), -1914, 1, 1.0, 2.0, world_seed=world_seed),
        "valley_profile":      _NoiseParams(
            0.6,  0.5,  (160, 160, 160),   777, 1, 1.0, 2.0, world_seed=world_seed),
        "inter_valley_slope":  _NoiseParams(
            0.5,  0.5,  ( 64,  64,  64),   746, 1, 1.0, 2.0, world_seed=world_seed),
        "inter_valley_fill":   _NoiseParams(
            0.0,  1.0,  ( 64,  96,  64),  1993, 4, 0.8, 2.0, world_seed=world_seed),
    }


_DEFAULT_RIVER_SIZE_PCT = 5
_DEFAULT_RIVER_DEPTH = 4


__all__ = [
    "_NoiseParams",
    "_make_params",
    "_DEFAULT_RIVER_SIZE_PCT",
    "_DEFAULT_RIVER_DEPTH",
]
