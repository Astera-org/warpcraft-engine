from __future__ import annotations

# Which listed plants act on a step.
#
# Globo's plant systems (flora, mushroom and undersea spread, cane growth,
# surface regrowth, buried-grass die-off, thorn fruiting, lava sparks) give
# every listed cell the same small chance per step, around 1 in 10,000.
# Rolling each cell every step cost a random draw per cell per step, so a
# world with 2,048 grass cells paid 2,048 draws to find, on average, a fifth
# of an event.
#
# Instead each world draws the gaps between acting cells. With per-cell
# chance p, the number of cells skipped before the next one that acts is
# geometric:
#
#     gap = floor(ln(u) / ln(1 - p)),   u uniform in (0, 1]
#
# so walking the list by gaps picks the same set of cells in distribution as
# rolling each one, for one draw per event. Each world and step seeds its own
# stream, salted per system, so runs repeat exactly; which cell acts on which
# step differs from per-cell rolls, but every cell keeps chance p per step.
#
# The draws themselves stay in each kernel body: Warp functions receive the
# random state by value, so a helper that drew would hand back the same
# number every time.
import warp as wp

FLORA_SPREAD_EVENTS = wp.constant(1)
MUSHROOM_SPREAD_EVENTS = wp.constant(2)
CANE_GROWTH_EVENTS = wp.constant(3)
SURFACE_SPREAD_EVENTS = wp.constant(4)
BURIED_GRASS_EVENTS = wp.constant(5)
UNDERSEA_SPREAD_EVENTS = wp.constant(6)
THORNS_FRUIT_EVENTS = wp.constant(7)
LAVA_SPARK_EVENTS = wp.constant(8)
# Flames and embers roll for every entry each step; they share the per-world
# seeding so their draws repeat run to run.
FLAME_EVENTS = wp.constant(9)
EMBER_EVENTS = wp.constant(10)


@wp.func
def plant_event_gap_scale(chance_per_step: float) -> float:
    # 1 / ln(1 - p), negative, so ln(u) times it is a non-negative gap. It is
    # computed in float64 because 1 - p rounds away most of a small p in
    # float32. A chance of 1 gives -0: every cell acts. A rate high enough to
    # give more than one event per step also means every cell acts; past 1,
    # ln(1 - p) would be NaN.
    p = wp.min(wp.float64(chance_per_step), wp.float64(1.0))
    return float(wp.float64(1.0) / wp.log(wp.float64(1.0) - p))


@wp.func
def plant_event_seed(world: int, step_count: int, system: int) -> int:
    return int(
        wp.uint32(world) * wp.uint32(2654435761)
        + wp.uint32(step_count) * wp.uint32(19349663)
        + wp.uint32(system) * wp.uint32(83492791)
        + wp.uint32(2166136261)
    )


__all__ = [
    "BURIED_GRASS_EVENTS",
    "CANE_GROWTH_EVENTS",
    "EMBER_EVENTS",
    "FLAME_EVENTS",
    "FLORA_SPREAD_EVENTS",
    "LAVA_SPARK_EVENTS",
    "MUSHROOM_SPREAD_EVENTS",
    "SURFACE_SPREAD_EVENTS",
    "THORNS_FRUIT_EVENTS",
    "UNDERSEA_SPREAD_EVENTS",
    "plant_event_gap_scale",
    "plant_event_seed",
]
