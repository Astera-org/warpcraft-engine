import dataclasses

from warpcraft.engine.constants import (
    BLOCK_GRAVEL,
    BLOCK_SAND,
)
from ..blocks import (
    BLOCK_DUNELAND_SOIL,
    BLOCK_GRASSLAND_BARREN_SOIL,
    BLOCK_GRASSLAND_SOIL,
    BLOCK_HIGHLAND_SOIL,
    BLOCK_MARSHLAND_SOIL,
    BLOCK_SILT,
    BLOCK_WOODLAND_SOIL,
)
from warpcraft.engine.material_tables import DRAWTYPE_CUBE, DRAWTYPE_XCROSS

from ..blocks import (
    BLOCK_ALAF,
    BLOCK_ANPERLA,
    BLOCK_BALLOO_HYCE_PLANT,
    BLOCK_BARLEY,
    BLOCK_BRAMBLES,
    BLOCK_BRONACH,
    BLOCK_CANA,
    BLOCK_CHALIN,
    BLOCK_COFFEE,
    BLOCK_DAMO,
    BLOCK_DAWN_CACTUS,
    BLOCK_DESCOR,
    BLOCK_GALANTA,
    BLOCK_GEMEDI,
    BLOCK_GITIRI,
    BLOCK_GLOW_STONE,
    BLOCK_GOLDCAP,
    BLOCK_GRIB_WEED,
    BLOCK_GUMBOLINE,
    BLOCK_HAKIMI,
    BLOCK_KELP,
    BLOCK_MARBHAN,
    BLOCK_MERKI,
    BLOCK_MOMO,
    BLOCK_MOON_BERRY,
    BLOCK_NEBIYI,
    BLOCK_PAPAYA,
    BLOCK_POTATOES,
    BLOCK_PULSE_BLOSSOM,
    BLOCK_PULSE_BLOSSOM_ON,
    BLOCK_SARI,
    BLOCK_SEAGRASS,
    BLOCK_SEA_BEANS,
    BLOCK_SEA_LETTUCE,
    BLOCK_SUMAC,
    BLOCK_SUN_BERRY,
    BLOCK_TANAI,
    BLOCK_TASHVISH,
    BLOCK_THOKA,
    BLOCK_THORNS,
    BLOCK_THORNS_FRUIT,
    BLOCK_TIKEN,
    BLOCK_TIKUSATI,
    BLOCK_VANSANO,
    BLOCK_WIHA,
    BLOCK_ZUFANI,
)
from .flora_spec import FloraSpec


# ---------------------------------------------------------------------------
# Texture-path helpers
# ---------------------------------------------------------------------------

def _nn_texture(name: str) -> str:
    """Logical sprite slot under env/globo/nodes_nature/textures for generated art or overrides."""
    return f"nodes_nature/textures/nodes_nature_{name}.png"


def _main_texture(filename: str) -> str:
    """Logical sprite slot under env/globo/main/textures; pass the .png extension."""
    return f"main/textures/{filename}"

def _plain(
    *,
    block_id: int,
    name: str,
    texture_path: str,
    place_on: tuple[int, ...],
    fill_ratio: float,
    light_source: int = 0,
    damage_per_second: int = 0,
    y_min_luanti: int = 1,
    y_max_luanti: int = 31000,
    flammable_level: int = 30,
) -> FloraSpec:
    return FloraSpec(
        block_id=block_id,
        name=name,
        texture_path=texture_path,
        drawtype=int(DRAWTYPE_XCROSS),
        collision_solid=0,
        climbable=0,
        light_source=light_source,
        damage_per_second=damage_per_second,
        place_on_soils=place_on,
        fill_ratio=fill_ratio,
        y_min_luanti=y_min_luanti,
        y_max_luanti=y_max_luanti,
        flammable_level=flammable_level,
    )


def _cube(
    *,
    block_id: int,
    name: str,
    texture_path: str,
    place_on: tuple[int, ...],
    fill_ratio: float,
    light_source: int = 0,
    damage_per_second: int = 0,
    y_min_luanti: int = 1,
    y_max_luanti: int = 31000,
) -> FloraSpec:
    return FloraSpec(
        block_id=block_id,
        name=name,
        texture_path=texture_path,
        drawtype=int(DRAWTYPE_CUBE),
        collision_solid=1,
        climbable=0,
        light_source=light_source,
        damage_per_second=damage_per_second,
        place_on_soils=place_on,
        fill_ratio=fill_ratio,
        y_min_luanti=y_min_luanti,
        y_max_luanti=y_max_luanti,
    )


def _cane(
    *,
    block_id: int,
    name: str,
    texture_path: str,
    place_on: tuple[int, ...],
    fill_ratio: float,
    climbable: int,
    damage_per_second: int = 0,
    column_height: int = 7,
    y_min_luanti: int = 1,
    y_max_luanti: int = 31000,
    flammable_level: int = 30,
) -> FloraSpec:
    return FloraSpec(
        block_id=block_id,
        name=name,
        texture_path=texture_path,
        drawtype=int(DRAWTYPE_XCROSS),
        collision_solid=0,
        climbable=climbable,
        light_source=0,
        damage_per_second=damage_per_second,
        place_on_soils=place_on,
        fill_ratio=fill_ratio,
        y_min_luanti=y_min_luanti,
        y_max_luanti=y_max_luanti,
        column_height=column_height,
        flammable_level=flammable_level,
    )


def _searooted(
    *,
    block_id: int,
    name: str,
    texture_path: str,
    place_on: tuple[int, ...],
    fill_ratio: float,
    column_height: int = 1,
    y_min_luanti: int = -31000,
    y_max_luanti: int = 31000,
) -> FloraSpec:
    return FloraSpec(
        block_id=block_id,
        name=name,
        texture_path=texture_path,
        drawtype=int(DRAWTYPE_XCROSS),
        collision_solid=0,
        climbable=0,
        light_source=0,
        damage_per_second=0,
        place_on_soils=place_on,
        fill_ratio=fill_ratio,
        y_min_luanti=y_min_luanti,
        y_max_luanti=y_max_luanti,
        column_height=column_height,
        submerged=True,
    )


SARI = _plain(
    block_id=BLOCK_SARI, name="sari", texture_path=_nn_texture("sari"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.20,
    flammable_level=40,
)

TANAI = _plain(
    block_id=BLOCK_TANAI, name="tanai", texture_path=_nn_texture("tanai"),
    place_on=(int(BLOCK_MARSHLAND_SOIL),), fill_ratio=0.30,
    flammable_level=40,
)

ALAF = _plain(
    block_id=BLOCK_ALAF, name="alaf", texture_path=_nn_texture("alaf"),
    place_on=(int(BLOCK_DUNELAND_SOIL),), fill_ratio=0.10,
    y_max_luanti=620,
)

DAMO = _plain(
    block_id=BLOCK_DAMO, name="damo", texture_path=_nn_texture("damo"),
    place_on=(int(BLOCK_WOODLAND_SOIL),), fill_ratio=0.10,
    y_max_luanti=650,
)

VANSANO = _plain(
    block_id=BLOCK_VANSANO, name="vansano", texture_path=_nn_texture("vansano"),
    place_on=(int(BLOCK_WOODLAND_SOIL),), fill_ratio=0.010,
    y_max_luanti=650,
)

THOKA = _plain(
    block_id=BLOCK_THOKA, name="thoka", texture_path=_nn_texture("thoka"),
    place_on=(int(BLOCK_HIGHLAND_SOIL),), fill_ratio=0.30,
)

MOMO = _plain(
    block_id=BLOCK_MOMO, name="momo", texture_path=_nn_texture("momo"),
    place_on=(int(BLOCK_WOODLAND_SOIL),), fill_ratio=0.001,
)

TASHVISH = _plain(
    block_id=BLOCK_TASHVISH, name="tashvish", texture_path=_nn_texture("tashvish"),
    place_on=(int(BLOCK_GRASSLAND_BARREN_SOIL),), fill_ratio=0.30,
    flammable_level=40,
)


GITIRI = _plain(
    block_id=BLOCK_GITIRI, name="gitiri", texture_path=_nn_texture("gitiri"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.04,
)

BRONACH = _plain(
    block_id=BLOCK_BRONACH, name="bronach", texture_path=_nn_texture("bronach"),
    place_on=(int(BLOCK_MARSHLAND_SOIL),), fill_ratio=0.025,
)

WIHA = _plain(
    block_id=BLOCK_WIHA, name="wiha", texture_path=_nn_texture("wiha"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.001,
)

HAKIMI = _plain(
    block_id=BLOCK_HAKIMI, name="hakimi", texture_path=_nn_texture("hakimi"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.0005,
)

TIKUSATI = _plain(
    block_id=BLOCK_TIKUSATI, name="tikusati", texture_path=_nn_texture("tikusati"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.0005,
)

NEBIYI = _plain(
    block_id=BLOCK_NEBIYI, name="nebiyi", texture_path=_nn_texture("nebiyi"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.0005,
    flammable_level=10,
)

ZUFANI = _plain(
    block_id=BLOCK_ZUFANI, name="zufani", texture_path=_nn_texture("zufani"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.001,
    flammable_level=10,
)

GALANTA = _plain(
    block_id=BLOCK_GALANTA, name="galanta", texture_path=_nn_texture("galanta"),
    place_on=(int(BLOCK_MARSHLAND_SOIL),), fill_ratio=0.001,
)

MARBHAN = _plain(
    block_id=BLOCK_MARBHAN, name="marbhan", texture_path=_nn_texture("marbhan"),
    place_on=(int(BLOCK_MARSHLAND_SOIL),), fill_ratio=0.0005,
    flammable_level=10,
)

ANPERLA = _plain(
    block_id=BLOCK_ANPERLA, name="anperla", texture_path=_nn_texture("anperla"),
    place_on=(int(BLOCK_DUNELAND_SOIL),), fill_ratio=0.0005,
    y_max_luanti=620,
)

BARLEY = _plain(
    block_id=BLOCK_BARLEY, name="barley", texture_path=_main_texture("barley.png"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.001,
)

COFFEE = _plain(
    block_id=BLOCK_COFFEE, name="coffee", texture_path=_main_texture("coffee.png"),
    place_on=(int(BLOCK_HIGHLAND_SOIL),), fill_ratio=0.003,
)

DAWN_CACTUS = _plain(
    block_id=BLOCK_DAWN_CACTUS, name="dawn_cactus",
    texture_path=_main_texture("dawn_cactus.png"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.003,
    y_min_luanti=30,
)

DESCOR = _plain(
    block_id=BLOCK_DESCOR, name="descor", texture_path=_main_texture("descor.png"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.009,
    y_min_luanti=35,
)

GOLDCAP = _plain(
    block_id=BLOCK_GOLDCAP, name="goldcap", texture_path=_main_texture("goldcap.png"),
    place_on=(int(BLOCK_MARSHLAND_SOIL),), fill_ratio=0.01,
    flammable_level=10,
)

GRIB_WEED = _plain(
    block_id=BLOCK_GRIB_WEED, name="grib_weed",
    texture_path=_main_texture("grib_weed.png"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.001,
)

GUMBOLINE = _plain(
    block_id=BLOCK_GUMBOLINE, name="gumboline",
    texture_path=_main_texture("gumboline.png"),
    place_on=(int(BLOCK_HIGHLAND_SOIL),), fill_ratio=0.002,
    y_min_luanti=80,
)

PAPAYA = _plain(
    block_id=BLOCK_PAPAYA, name="papaya", texture_path=_main_texture("papaya.png"),
    place_on=(int(BLOCK_MARSHLAND_SOIL),), fill_ratio=0.01,
)

POTATOES = _plain(
    block_id=BLOCK_POTATOES, name="potatoes",
    texture_path=_main_texture("potato_plant.png"),
    place_on=(
        int(BLOCK_GRASSLAND_SOIL),
        int(BLOCK_WOODLAND_SOIL),
        int(BLOCK_MARSHLAND_SOIL),
        int(BLOCK_DUNELAND_SOIL),
        int(BLOCK_HIGHLAND_SOIL),
    ),
    fill_ratio=0.001,
)

SUMAC = _plain(
    block_id=BLOCK_SUMAC, name="sumac", texture_path=_main_texture("sumac.png"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.001,
)

MERKI = _plain(
    block_id=BLOCK_MERKI, name="merki", texture_path=_nn_texture("merki"),
    place_on=(int(BLOCK_HIGHLAND_SOIL),), fill_ratio=0.005,
    light_source=2,
    flammable_level=10,
)

MOON_BERRY = _plain(
    block_id=BLOCK_MOON_BERRY, name="moon_berry",
    texture_path=_main_texture("moon_berry.png"),
    place_on=(
        int(BLOCK_GRASSLAND_SOIL),
        int(BLOCK_WOODLAND_SOIL),
        int(BLOCK_MARSHLAND_SOIL),
        int(BLOCK_DUNELAND_SOIL),
        int(BLOCK_HIGHLAND_SOIL),
    ),
    fill_ratio=0.00125,
    light_source=4,
    y_max_luanti=20,
    flammable_level=30,
)

SUN_BERRY = _plain(
    block_id=BLOCK_SUN_BERRY, name="sun_berry",
    texture_path=_main_texture("sun_berry.png"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.00125,
    light_source=13,
    y_min_luanti=25,
    flammable_level=30,
)

PULSE_BLOSSOM = _plain(
    block_id=BLOCK_PULSE_BLOSSOM, name="pulse_blossom",
    texture_path=_main_texture("pulse_blossom.png"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.001,
    flammable_level=20,
)

PULSE_BLOSSOM_ON = _plain(
    block_id=BLOCK_PULSE_BLOSSOM_ON, name="pulse_blossom_on",
    texture_path=_main_texture("pulse_blossom_on.png"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.0,
    light_source=10,
    flammable_level=20,
)

BRAMBLES = _plain(
    block_id=BLOCK_BRAMBLES, name="brambles",
    texture_path=_main_texture("brambles.png"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.001,
    damage_per_second=50,
    flammable_level=40,
)

THORNS = _plain(
    block_id=BLOCK_THORNS, name="thorns",
    texture_path=_main_texture("thorns_1.png"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.0015,
    damage_per_second=50,
)

THORNS_FRUIT = _plain(
    block_id=BLOCK_THORNS_FRUIT, name="thorns_fruit",
    texture_path=_main_texture("thorns_3.png"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.0,
    damage_per_second=50,
)

GLOW_STONE = _cube(
    block_id=BLOCK_GLOW_STONE, name="glow_stone",
    texture_path=_main_texture("glow_stone.png"),
    place_on=(int(BLOCK_HIGHLAND_SOIL),), fill_ratio=0.031,
    light_source=14,
)

GEMEDI = _cane(
    block_id=BLOCK_GEMEDI, name="gemedi", texture_path=_nn_texture("gemedi"),
    place_on=(int(BLOCK_GRASSLAND_SOIL),), fill_ratio=0.001,
    climbable=0,
)

CANA = _cane(
    block_id=BLOCK_CANA, name="cana", texture_path=_nn_texture("cana"),
    place_on=(int(BLOCK_MARSHLAND_SOIL),), fill_ratio=0.001,
    climbable=0,
)

TIKEN = _cane(
    block_id=BLOCK_TIKEN, name="tiken", texture_path=_nn_texture("tiken"),
    place_on=(int(BLOCK_DUNELAND_SOIL),), fill_ratio=0.001,
    climbable=1,
    damage_per_second=50,
)

CHALIN = _cane(
    block_id=BLOCK_CHALIN, name="chalin", texture_path=_nn_texture("chalin"),
    place_on=(int(BLOCK_WOODLAND_SOIL),), fill_ratio=0.0075,
    climbable=1,
)

KELP = _searooted(
    block_id=BLOCK_KELP, name="kelp", texture_path=_nn_texture("kelp"),
    place_on=(int(BLOCK_GRAVEL),), fill_ratio=0.05,
    column_height=5,
)

SEAGRASS = _searooted(
    block_id=BLOCK_SEAGRASS, name="seagrass", texture_path=_nn_texture("seagrass"),
    place_on=(int(BLOCK_SAND),), fill_ratio=0.10,
)

SEA_LETTUCE = _searooted(
    block_id=BLOCK_SEA_LETTUCE, name="sea_lettuce",
    texture_path=_nn_texture("sea_lettuce"),
    place_on=(int(BLOCK_SILT),), fill_ratio=0.10,
)

# Dry beach line: the ground at the water's top level (Luanti y=1, where
# water fills y <= 1), so the plant stands in air at the shore. Ground at y=0
# always has water above it here, and the plant never spawned there.
BALLOO_HYCE_PLANT = _plain(
    block_id=BLOCK_BALLOO_HYCE_PLANT, name="balloo_hyce_plant",
    texture_path=_main_texture("balloo_hyce_plant.png"),
    place_on=(int(BLOCK_SAND), int(BLOCK_SILT), int(BLOCK_GRAVEL)),
    fill_ratio=0.0006,
    y_min_luanti=1, y_max_luanti=1,
)

SEA_BEANS_SHALLOW = _searooted(
    block_id=BLOCK_SEA_BEANS, name="sea_beans_shallow",
    texture_path=_main_texture("sea_beans.png"),
    place_on=(int(BLOCK_SAND), int(BLOCK_SILT), int(BLOCK_GRAVEL)),
    fill_ratio=0.0015,
    column_height=1,
)
SEA_BEANS_SHALLOW = dataclasses.replace(
    SEA_BEANS_SHALLOW, y_min_luanti=-2, y_max_luanti=-2, place_offset_y=3,
)

SEA_BEANS_DEEP = _searooted(
    block_id=BLOCK_SEA_BEANS, name="sea_beans_deep",
    texture_path=_main_texture("sea_beans.png"),
    place_on=(int(BLOCK_SAND), int(BLOCK_SILT), int(BLOCK_GRAVEL)),
    fill_ratio=0.0015,
    column_height=1,
)
SEA_BEANS_DEEP = dataclasses.replace(
    SEA_BEANS_DEEP, y_min_luanti=-3, y_max_luanti=-3, place_offset_y=4,
)

SEA_BEANS_DEEPER = _searooted(
    block_id=BLOCK_SEA_BEANS, name="sea_beans_deeper",
    texture_path=_main_texture("sea_beans.png"),
    place_on=(int(BLOCK_SAND), int(BLOCK_SILT), int(BLOCK_GRAVEL)),
    fill_ratio=0.0015,
    column_height=1,
)
SEA_BEANS_DEEPER = dataclasses.replace(
    SEA_BEANS_DEEPER, y_min_luanti=-4, y_max_luanti=-4, place_offset_y=5,
)


# ---------------------------------------------------------------------------
# Catalogue — append-only.
# ---------------------------------------------------------------------------

GLOBO_FLORA: tuple[FloraSpec, ...] = (
    # nodes_nature, fill_ratio
    SARI, TANAI, ALAF, DAMO, VANSANO, THOKA, MOMO, TASHVISH,
    # nodes_nature, noise (approximated)
    GITIRI, BRONACH, WIHA, HAKIMI, TIKUSATI, NEBIYI, ZUFANI, GALANTA,
    MARBHAN, ANPERLA,
    # main, plain
    BARLEY, COFFEE, DAWN_CACTUS, DESCOR, GOLDCAP, GRIB_WEED, GUMBOLINE,
    PAPAYA, POTATOES, SUMAC,
    # glow
    MERKI, MOON_BERRY, SUN_BERRY, PULSE_BLOSSOM, PULSE_BLOSSOM_ON,
    # damage
    BRAMBLES, THORNS, THORNS_FRUIT,
    # cube glow
    GLOW_STONE,
    # vertical canes (climbable)
    GEMEDI, CANA, TIKEN, CHALIN,
    # underwater rooted
    KELP, SEAGRASS, SEA_LETTUCE,
    # aquatic main-mod (beach-line + sea-bean stalks at three depths)
    BALLOO_HYCE_PLANT,
    SEA_BEANS_SHALLOW, SEA_BEANS_DEEP, SEA_BEANS_DEEPER,
)


__all__ = [
    "SARI", "TANAI", "ALAF", "DAMO", "VANSANO", "THOKA", "MOMO",
    "TASHVISH", "GITIRI", "BRONACH", "WIHA", "HAKIMI", "TIKUSATI",
    "NEBIYI", "ZUFANI", "GALANTA", "MARBHAN", "ANPERLA",
    "BARLEY", "COFFEE", "DAWN_CACTUS", "DESCOR", "GOLDCAP",
    "GRIB_WEED", "GUMBOLINE", "PAPAYA", "POTATOES", "SUMAC",
    "MERKI", "MOON_BERRY", "SUN_BERRY", "PULSE_BLOSSOM",
    "PULSE_BLOSSOM_ON",
    "BRAMBLES", "THORNS", "THORNS_FRUIT",
    "GLOW_STONE",
    "GEMEDI", "CANA", "TIKEN", "CHALIN",
    "KELP", "SEAGRASS", "SEA_LETTUCE",
    "BALLOO_HYCE_PLANT",
    "SEA_BEANS_SHALLOW", "SEA_BEANS_DEEP", "SEA_BEANS_DEEPER",
    "GLOBO_FLORA",
]
