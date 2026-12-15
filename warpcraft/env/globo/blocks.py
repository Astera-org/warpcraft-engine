from __future__ import annotations

from warpcraft.engine.constants import (
    BLOCK_COARSE_DIRT,
    BLOCK_DIRT,
    BLOCK_GRASS,
    BLOCK_GRAVEL,
    BLOCK_MYCELIUM,
    BLOCK_PODZOL,
    BLOCK_SAND,
    ENV_BLOCK_ID_BASE,
)


BLOCK_GLOW_FLOWER           = ENV_BLOCK_ID_BASE + 0    # 96
BLOCK_EGG                   = ENV_BLOCK_ID_BASE + 1    # 97

BLOCK_MARAKA_TREE           = ENV_BLOCK_ID_BASE + 2    # 98 — trunk (nodes_nature:maraka_tree)
BLOCK_MARAKA_LEAVES         = ENV_BLOCK_ID_BASE + 3    # 99 — canopy (nodes_nature:maraka_leaves)
BLOCK_MARAKA_NUT            = ENV_BLOCK_ID_BASE + 4    # 100 — edible pickup (nodes_nature:maraka_nut)
BLOCK_TANGKAL_TREE          = ENV_BLOCK_ID_BASE + 5    # 101 — trunk (nodes_nature:tangkal_tree)
BLOCK_TANGKAL_LEAVES        = ENV_BLOCK_ID_BASE + 6    # 102 — canopy (nodes_nature:tangkal_leaves)
BLOCK_TANGKAL_FRUIT         = ENV_BLOCK_ID_BASE + 7    # 103 — edible pickup (nodes_nature:tangkal_fruit)
BLOCK_FRESHWATER            = ENV_BLOCK_ID_BASE + 8    # 104 — maraka base pool (nodes_nature:freshwater_source)

BLOCK_GRASSLAND_SOIL        = ENV_BLOCK_ID_BASE + 9    # 105 — prairie (nodes_nature:grassland_soil)
BLOCK_WOODLAND_SOIL         = ENV_BLOCK_ID_BASE + 10   # 106 — duff (nodes_nature:woodland_soil)
BLOCK_MARSHLAND_SOIL        = ENV_BLOCK_ID_BASE + 11   # 107 — marsh (nodes_nature:marshland_soil)
BLOCK_DUNELAND_SOIL         = ENV_BLOCK_ID_BASE + 12   # 108 — dune (nodes_nature:duneland_soil)
BLOCK_HIGHLAND_SOIL         = ENV_BLOCK_ID_BASE + 13   # 109 — alpine (nodes_nature:highland_soil)
BLOCK_GRASSLAND_BARREN_SOIL = ENV_BLOCK_ID_BASE + 14   # 110 — grass_bar (nodes_nature:grassland_barren_soil)
BLOCK_SILT                  = ENV_BLOCK_ID_BASE + 15   # 111 — nodes_nature:silt (beaches and marsh filler)
BLOCK_LOAM                  = ENV_BLOCK_ID_BASE + 16   # 112 — nodes_nature:loam (woodland filler)
BLOCK_LIMESTONE             = ENV_BLOCK_ID_BASE + 17   # 113 — nodes_nature:limestone (shared surface stone)

BLOCK_SARI                  = ENV_BLOCK_ID_BASE + 18   # 114 — first nodes_nature plantlike
BLOCK_TANAI                 = ENV_BLOCK_ID_BASE + 19   # 115 — fibrous reed in marshland
BLOCK_ALAF                  = ENV_BLOCK_ID_BASE + 20   # 116 — fibrous in duneland
BLOCK_DAMO                  = ENV_BLOCK_ID_BASE + 21   # 117 — fibrous in woodland
BLOCK_VANSANO               = ENV_BLOCK_ID_BASE + 22   # 118 — herbaceous in woodland
BLOCK_THOKA                 = ENV_BLOCK_ID_BASE + 23   # 119 — fibrous in highland
BLOCK_MOMO                  = ENV_BLOCK_ID_BASE + 24   # 120 — herbaceous in dry woodland
BLOCK_TASHVISH              = ENV_BLOCK_ID_BASE + 25   # 121 — fibrous in barren grassland
BLOCK_GITIRI                = ENV_BLOCK_ID_BASE + 26   # 122 — woody in grassland
BLOCK_BRONACH               = ENV_BLOCK_ID_BASE + 27   # 123 — woody in marshland
BLOCK_WIHA                  = ENV_BLOCK_ID_BASE + 28   # 124 — herbaceous in grassland
BLOCK_HAKIMI                = ENV_BLOCK_ID_BASE + 29   # 125 — herbaceous in grassland
BLOCK_TIKUSATI              = ENV_BLOCK_ID_BASE + 30   # 126 — herbaceous in grassland
BLOCK_NEBIYI                = ENV_BLOCK_ID_BASE + 31   # 127 — mushroom in grassland
BLOCK_ZUFANI                = ENV_BLOCK_ID_BASE + 32   # 128 — mushroom in grassland
BLOCK_GALANTA               = ENV_BLOCK_ID_BASE + 33   # 129 — herbaceous in marshland
BLOCK_MARBHAN               = ENV_BLOCK_ID_BASE + 34   # 130 — mushroom in marshland
BLOCK_MERKI                 = ENV_BLOCK_ID_BASE + 35   # 131 — mushroom, light=2

BLOCK_MOON_BERRY            = ENV_BLOCK_ID_BASE + 36   # 132 — light=4
BLOCK_SUN_BERRY             = ENV_BLOCK_ID_BASE + 37   # 133 — light=13
BLOCK_BRAMBLES              = ENV_BLOCK_ID_BASE + 38   # 134 — damage=50
BLOCK_THORNS                = ENV_BLOCK_ID_BASE + 39   # 135 — damage=50
BLOCK_ANPERLA               = ENV_BLOCK_ID_BASE + 40   # 136 — herbaceous in duneland
BLOCK_BARLEY                = ENV_BLOCK_ID_BASE + 41   # 137 — grassland grass
BLOCK_COFFEE                = ENV_BLOCK_ID_BASE + 42   # 138 — highland
BLOCK_DAWN_CACTUS           = ENV_BLOCK_ID_BASE + 43   # 139 — grassland (y_min=30)
BLOCK_DESCOR                = ENV_BLOCK_ID_BASE + 44   # 140 — grassland (y_min=35)
BLOCK_GOLDCAP               = ENV_BLOCK_ID_BASE + 45   # 141 — marshland mushroom
BLOCK_GRIB_WEED             = ENV_BLOCK_ID_BASE + 46   # 142 — grassland
BLOCK_GUMBOLINE             = ENV_BLOCK_ID_BASE + 47   # 143 — high_soils (y_min=80)
BLOCK_PAPAYA                = ENV_BLOCK_ID_BASE + 48   # 144 — marshland
BLOCK_POTATOES              = ENV_BLOCK_ID_BASE + 49   # 145 — all soils
BLOCK_SUMAC                 = ENV_BLOCK_ID_BASE + 50   # 146 — grassland
BLOCK_GLOW_STONE            = ENV_BLOCK_ID_BASE + 51   # 147 — light=14 (cube)
BLOCK_PULSE_BLOSSOM         = ENV_BLOCK_ID_BASE + 52   # 148 — dim resting state
BLOCK_PULSE_BLOSSOM_ON      = ENV_BLOCK_ID_BASE + 53   # 149 — light=10 (timer-driven; render static)

BLOCK_KAGUM_TREE            = ENV_BLOCK_ID_BASE + 54   # 150 — saltwater-coast tree trunk
BLOCK_KAGUM_LEAVES          = ENV_BLOCK_ID_BASE + 55   # 151 — kagum canopy
BLOCK_KAGUM_POD             = ENV_BLOCK_ID_BASE + 56   # 152 — kagum fruit (light=7)
BLOCK_SASARAN_TREE          = ENV_BLOCK_ID_BASE + 57   # 153 — alpine pine trunk
BLOCK_SASARAN_LEAVES        = ENV_BLOCK_ID_BASE + 58   # 154 — sasaran needles
BLOCK_SASARAN_CONE          = ENV_BLOCK_ID_BASE + 59   # 155 — sasaran fruit

BLOCK_GEMEDI                = ENV_BLOCK_ID_BASE + 60   # 156 — grassland cane (walkable)
BLOCK_CANA                  = ENV_BLOCK_ID_BASE + 61   # 157 — marshland cane (walkable)
BLOCK_TIKEN                 = ENV_BLOCK_ID_BASE + 62   # 158 — duneland cane (climbable, damage=50)
BLOCK_CHALIN                = ENV_BLOCK_ID_BASE + 63   # 159 — dry-woodland cane (climbable)

BLOCK_KELP                  = ENV_BLOCK_ID_BASE + 64   # 160 — gravel seabed, 4–6 blocks tall
BLOCK_SEAGRASS              = ENV_BLOCK_ID_BASE + 65   # 161 — sand seabed, 1 block
BLOCK_SEA_LETTUCE           = ENV_BLOCK_ID_BASE + 66   # 162 — silt seabed, 1 block

BLOCK_BALLOO_HYCE_PLANT     = ENV_BLOCK_ID_BASE + 67   # 163 — beach-line plantlike
BLOCK_SEA_BEANS             = ENV_BLOCK_ID_BASE + 68   # 164 — sea-surface plantlike, three depth bands

BLOCK_EMBER                 = ENV_BLOCK_ID_BASE + 69   # 165 — nodebox 1/4-cell chunk near lava

BLOCK_COW_EGG               = ENV_BLOCK_ID_BASE + 70   # 166 — `animals:cow_eggs`
BLOCK_PEGASUN_EGG           = ENV_BLOCK_ID_BASE + 71   # 167 — `animals:pegasun_eggs`
BLOCK_GAZELLE_EGG           = ENV_BLOCK_ID_BASE + 72   # 168 — `animals:gazelle_eggs`
BLOCK_WOLF_EGG              = ENV_BLOCK_ID_BASE + 73   # 169 — `animals:wolf_eggs`
BLOCK_SNEACHAN_EGG          = ENV_BLOCK_ID_BASE + 74   # 170 — `animals:sneachan_eggs`
BLOCK_IMPETHU_EGG           = ENV_BLOCK_ID_BASE + 75   # 171 — `animals:impethu_eggs`
BLOCK_LAVAOX_EGG            = ENV_BLOCK_ID_BASE + 76   # 172 — `animals:lavaox_eggs`
BLOCK_PUMA_EGG              = ENV_BLOCK_ID_BASE + 77   # 173 — `animals:puma_eggs`
BLOCK_DARKASTHAAN_EGG       = ENV_BLOCK_ID_BASE + 78   # 174 — `animals:darkasthaan_eggs`
BLOCK_KUBWAKUBWA_EGG        = ENV_BLOCK_ID_BASE + 79   # 175 — `animals:kubwakubwa_eggs`
BLOCK_MONGOOSE_EGG          = ENV_BLOCK_ID_BASE + 80   # 176 — `animals:mongoose_eggs`

GLOBO_MOB_EGG_BLOCKS = (
    BLOCK_COW_EGG, BLOCK_PEGASUN_EGG, BLOCK_GAZELLE_EGG, BLOCK_WOLF_EGG,
    BLOCK_SNEACHAN_EGG, BLOCK_IMPETHU_EGG, BLOCK_LAVAOX_EGG, BLOCK_PUMA_EGG,
    BLOCK_DARKASTHAAN_EGG, BLOCK_KUBWAKUBWA_EGG, BLOCK_MONGOOSE_EGG,
)

BLOCK_GRASSLAND_SOIL_STAIR        = ENV_BLOCK_ID_BASE + 81   # 177
BLOCK_WOODLAND_SOIL_STAIR         = ENV_BLOCK_ID_BASE + 82   # 178
BLOCK_MARSHLAND_SOIL_STAIR        = ENV_BLOCK_ID_BASE + 83   # 179
BLOCK_DUNELAND_SOIL_STAIR         = ENV_BLOCK_ID_BASE + 84   # 180
BLOCK_HIGHLAND_SOIL_STAIR         = ENV_BLOCK_ID_BASE + 85   # 181
BLOCK_GRASSLAND_BARREN_SOIL_STAIR = ENV_BLOCK_ID_BASE + 86   # 182
BLOCK_SILT_STAIR                  = ENV_BLOCK_ID_BASE + 87   # 183

BLOCK_THORNS_FRUIT                = ENV_BLOCK_ID_BASE + 88   # 184 — main:thorns_fruit
BLOCK_FLAME                       = ENV_BLOCK_ID_BASE + 89   # 185 — main:flame (200 dps, light=13)
BLOCK_TANGLER_HEART               = ENV_BLOCK_ID_BASE + 90   # 186 — main:tangler_heart (world generation never places it; its hazard is not ported)

BLOCK_SLEEP                       = ENV_BLOCK_ID_BASE + 89   # 185

FLORA_BLOCK_BASE_ID = BLOCK_SARI  # first flora id; flora ids = SARI..EMBER, contiguous


SOIL_BLOCKS = frozenset({
    BLOCK_GRASS,
    BLOCK_DIRT,
    BLOCK_SAND,
    BLOCK_GRAVEL,
    BLOCK_COARSE_DIRT,
    BLOCK_PODZOL,
    BLOCK_MYCELIUM,
    BLOCK_GRASSLAND_SOIL,
    BLOCK_WOODLAND_SOIL,
    BLOCK_MARSHLAND_SOIL,
    BLOCK_DUNELAND_SOIL,
    BLOCK_HIGHLAND_SOIL,
    BLOCK_GRASSLAND_BARREN_SOIL,
    BLOCK_SILT,
})
