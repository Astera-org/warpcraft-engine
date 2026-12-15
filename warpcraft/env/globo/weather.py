# The uploaded catalog feeds shared device climate transitions and per-world
# render and hazard passes. Local palettes, cloud scales and particle densities
# are adaptations; these values do not promise upstream visual or timing parity.

from __future__ import annotations

from dataclasses import dataclass

def _hex_to_srgb01(s: str) -> tuple[float, float, float]:
    """Parse a `#RRGGBB` string into a `(r, g, b)` tuple of sRGB floats 0..1.

    Luanti weather authoring uses hex colour strings for every sky /
    cloud / horizon tint, so we keep the registry readable by storing
    the same strings inline and converting at load time.
    """
    s = s.lstrip("#")
    if len(s) != 6:
        raise ValueError(f"expected `#RRGGBB` hex string, got {s!r}")
    r = int(s[0:2], 16) / 255.0
    g = int(s[2:4], 16) / 255.0
    b = int(s[4:6], 16) / 255.0
    return (r, g, b)

@dataclass(frozen=True)
class WeatherState:
    """Authored visual and hazard rules for one shared climate state.

    Sky modes select the engine palette or a time-of-day blend of the three
    hex colors. sky_sunset_strength weights the dawn blend; built-in states
    author black nights. Colors are converted for device lighting at upload.

    Cloud density selects occupied cells in a horizontal world-space grid.
    The current overlay intersects cloud_height and paints cloud_shadow_hex
    only on upward sky rays from below the plane. cloud_color_hex and
    cloud_thickness remain catalog parameters; this flat pass does not
    shade side faces or use thickness to intersect a volume.

    Fog blends pixels toward fog_color_hex according to depth/fog_distance;
    a zero distance disables its effect. Snow, rain and dust densities select
    slots from a fixed particle pool, not emission rates or guaranteed visible
    counts. Textures are generated unless the asset directory overrides them.
    Inactive weather passes return in their kernels; Python does not gate
    launches by reading the current weather back.

    lightning_intensity is the probability of starting a burst on an idle
    simulation tick. Rendering reads the stored flash flag; burst timing,
    strike damage and ignition advance independently of rendering.
    damage_per_second is the separate continuous weather HP drain.

    Each chain entry is (target, frozen, cold, mid, hot probabilities). At a
    scheduled transition attempt, climate_state.py tests entries in order in
    the current temperature column and the last success wins. An empty chain
    has no outgoing transition; weather_dynamic=False disables transitions
    independently of the authored chain."""

    name: str
    day_sky_hex: str
    dawn_sky_hex: str
    night_sky_hex: str

    sky_mode: str = "engine_default"

    sky_sunset_strength: float = 0.7
    cloud_density: float = 0.0
    cloud_color_hex: str = "#FFFFFF"

    cloud_shadow_hex: str = "#CCCCCC"
    cloud_height: float = 150.0

    cloud_thickness: float = 16.0

    cloud_cell_size: float = 16.0

    fog_color_hex: str = "#FFFFFF"
    fog_distance: float = 0.0

    snow_particle_density: float = 0.0

    rain_particle_density: float = 0.0

    dust_particle_density: float = 0.0

    lightning_intensity: float = 0.0

    damage_per_second: float = 0.0

    chain: tuple[tuple[str, float, float, float, float], ...] = ()

    @property
    def day_sky_srgb(self) -> tuple[float, float, float]:
        return _hex_to_srgb01(self.day_sky_hex)

    @property
    def dawn_sky_srgb(self) -> tuple[float, float, float]:
        return _hex_to_srgb01(self.dawn_sky_hex)

    @property
    def night_sky_srgb(self) -> tuple[float, float, float]:
        return _hex_to_srgb01(self.night_sky_hex)


    @property
    def cloud_shadow_srgb(self) -> tuple[float, float, float]:
        return _hex_to_srgb01(self.cloud_shadow_hex)

    @property
    def fog_color_srgb(self) -> tuple[float, float, float]:
        return _hex_to_srgb01(self.fog_color_hex)

CLEAR = WeatherState(
    name="clear",
    day_sky_hex="#BBDDF6",
    dawn_sky_hex="#9EADFF",
    night_sky_hex="#000000",
    sky_mode="custom_palette",
    cloud_density=0.0,
    chain=(
        ("light_cloud", 0.30, 0.30, 0.30, 0.30),
        ("light_haze",  0.00, 0.00, 0.00, 0.05),
    ),
)

LIGHT_CLOUD = WeatherState(
    name="light_cloud",
    day_sky_hex="#BBDDF6",
    dawn_sky_hex="#9EADFF",

    night_sky_hex="#000000",
    sky_mode="custom_palette",

    cloud_density=0.2,
    cloud_color_hex="#FFFFFF",
    cloud_shadow_hex="#CCCCCC",

    cloud_height=300.0,

    cloud_thickness=8.0,
    cloud_cell_size=32.0,
    chain=(
        ("clear", 0.10, 0.20, 0.40, 0.50),
        ("medium_cloud", 0.75, 0.50, 0.30, 0.30),
        ("snow_flurry", 0.10, 0.00, 0.00, 0.00),
    ),
)

OVERCAST = WeatherState(
    name="overcast",
    day_sky_hex="#B5B6B6",

    dawn_sky_hex="#CBC0D6",

    night_sky_hex="#000000",
    sky_mode="custom_palette",
    sky_sunset_strength=0.0,
    cloud_density=0.6,
    cloud_color_hex="#777985",
    cloud_shadow_hex="#CCCCCC",
    cloud_height=300.0,

    cloud_thickness=128.0,
    cloud_cell_size=32.0,
    chain=(
        ("overcast_light_rain", 0.01, 0.20, 0.10, 0.50),
        ("light_rain", 0.01, 0.05, 0.15, 0.25),
        ("medium_cloud", 0.01, 0.01, 0.01, 0.10),
        ("overcast_light_snow", 0.25, 0.00, 0.00, 0.00),
        ("light_snow", 0.10, 0.00, 0.00, 0.00),
        ("fog", 0.15, 0.10, 0.01, 0.01),
    ),
)

MEDIUM_CLOUD = WeatherState(
    name="medium_cloud",
    day_sky_hex="#BBDDF6",
    dawn_sky_hex="#9EADFF",

    night_sky_hex="#000000",
    sky_mode="custom_palette",
    cloud_density=0.3,
    cloud_color_hex="#FFFFFF",
    cloud_shadow_hex="#CCCCCC",
    cloud_height=300.0,

    cloud_thickness=15.0,
    cloud_cell_size=32.0,
    chain=(
        ("light_cloud", 0.20, 0.20, 0.30, 0.50),
        ("overcast", 0.06, 0.06, 0.06, 0.06),
        ("sun_shower", 0.00, 0.50, 0.30, 0.02),
        ("snow_flurry", 0.25, 0.00, 0.00, 0.00),
    ),
)

FOG = WeatherState(
    name="fog",
    day_sky_hex="#B5B6B6",
    dawn_sky_hex="#CBC0D6",

    night_sky_hex="#000000",
    sky_mode="custom_palette",
    sky_sunset_strength=0.0,

    cloud_density=0.0,

    cloud_color_hex="#FFFFFF",
    fog_color_hex="#FFFFFF",
    fog_distance=24.0,
    chain=(
        ("overcast_light_rain", 0.00, 0.01, 0.01, 0.05),
        ("overcast_light_snow", 0.05, 0.00, 0.00, 0.00),
        ("overcast", 0.02, 0.02, 0.02, 0.05),
        ("clear", 0.00, 0.00, 0.01, 0.05),
    ),
)

LIGHT_SNOW = WeatherState(
    name="light_snow",
    day_sky_hex="#97C0F9",
    dawn_sky_hex="#9EADFF",
    night_sky_hex="#000000",
    sky_mode="custom_palette",
    cloud_density=0.5,
    cloud_color_hex="#C9CCDB",
    cloud_shadow_hex="#C9CCDB",
    cloud_height=300.0,
    cloud_thickness=64.0,
    cloud_cell_size=32.0,
    snow_particle_density=0.3,
    chain=(
        ("overcast_light_rain", 0.00, 0.75, 1.00, 1.00),
        ("overcast", 0.15, 1.00, 1.00, 1.00),
        ("snow_flurry", 0.25, 0.00, 0.00, 0.00),
        ("overcast_light_snow", 0.25, 0.00, 0.00, 0.00),
    ),
)

SNOW_FLURRY = WeatherState(
    name="snow_flurry",
    day_sky_hex="#A5D4F6",
    dawn_sky_hex="#9EADFF",

    night_sky_hex="#000000",
    sky_mode="custom_palette",
    cloud_density=0.4,
    cloud_color_hex="#FFFFFF",
    cloud_shadow_hex="#CCCCCC",
    cloud_height=300.0,
    cloud_thickness=32.0,
    cloud_cell_size=32.0,

    snow_particle_density=0.1,
    chain=(
        ("medium_cloud", 0.15, 1.00, 1.00, 1.00),
        ("sun_shower", 0.00, 1.00, 1.00, 1.00),
        ("light_snow", 0.50, 0.00, 0.00, 0.00),
    ),
)

OVERCAST_LIGHT_SNOW = WeatherState(
    name="overcast_light_snow",
    day_sky_hex="#BCC7D4",
    dawn_sky_hex="#CBC0D6",

    night_sky_hex="#000000",
    sky_mode="custom_palette",
    sky_sunset_strength=0.0,
    cloud_density=0.6,
    cloud_color_hex="#A7ADC9",
    cloud_shadow_hex="#A7ADC9",
    cloud_height=300.0,
    cloud_thickness=128.0,
    cloud_cell_size=32.0,
    snow_particle_density=0.3,
    chain=(
        ("overcast", 0.15, 1.00, 1.00, 1.00),
        ("overcast_snow", 0.25, 0.00, 0.00, 0.00),
        ("overcast_light_rain", 0.00, 1.00, 1.00, 1.00),
        ("light_snow", 0.10, 0.00, 0.00, 0.00),
    ),
)

OVERCAST_SNOW = WeatherState(
    name="overcast_snow",
    day_sky_hex="#9EACBD",
    dawn_sky_hex="#CBC0D6",

    night_sky_hex="#000000",
    sky_mode="custom_palette",
    sky_sunset_strength=0.0,
    cloud_density=0.6,
    cloud_color_hex="#848CB0",
    cloud_shadow_hex="#848CB0",
    cloud_height=280.0,
    cloud_thickness=128.0,
    cloud_cell_size=32.0,
    snow_particle_density=0.65,
    chain=(
        ("overcast_rain", 0.00, 1.00, 1.00, 1.00),
        ("overcast_light_snow", 0.15, 0.00, 0.00, 0.00),
        ("overcast_heavy_snow", 0.15, 0.00, 0.00, 0.00),
    ),
)

OVERCAST_HEAVY_SNOW = WeatherState(
    name="overcast_heavy_snow",
    day_sky_hex="#8596AB",
    dawn_sky_hex="#CBC0D6",

    night_sky_hex="#000000",
    sky_mode="custom_palette",
    sky_sunset_strength=0.0,
    cloud_density=0.6,
    cloud_color_hex="#6F7694",
    cloud_shadow_hex="#6F7694",
    cloud_height=260.0,
    cloud_thickness=128.0,
    cloud_cell_size=32.0,
    snow_particle_density=0.95,
    chain=(
        ("overcast_rain", 0.00, 1.00, 1.00, 1.00),
        ("overcast_heavy_rain", 0.00, 1.00, 1.00, 1.00),
        ("thunderstorm", 0.00, 0.00, 0.00, 1.00),
        ("overcast_snow", 0.15, 0.00, 0.00, 0.00),
        ("snowstorm", 0.05, 0.00, 0.00, 0.00),
    ),
)

LIGHT_RAIN = WeatherState(
    name="light_rain",
    day_sky_hex="#91CDF9",
    dawn_sky_hex="#9EADFF",
    night_sky_hex="#000000",
    sky_mode="custom_palette",
    cloud_density=0.5,
    cloud_color_hex="#D6D6D6",
    cloud_shadow_hex="#D6D6D6",
    cloud_height=300.0,
    cloud_thickness=64.0,
    cloud_cell_size=32.0,
    rain_particle_density=0.3,
    chain=(
        ("sun_shower", 0.00, 0.25, 0.50, 0.50),
        ("overcast_light_rain", 0.00, 0.50, 0.25, 0.12),
        ("overcast", 0.10, 0.20, 0.30, 0.40),
        ("light_snow", 1.00, 0.00, 0.00, 0.00),
    ),
)

SUN_SHOWER = WeatherState(
    name="sun_shower",
    day_sky_hex="#A5D4F6",
    dawn_sky_hex="#9EADFF",
    night_sky_hex="#000000",
    sky_mode="custom_palette",
    cloud_density=0.4,
    cloud_color_hex="#FFFFFF",
    cloud_shadow_hex="#CCCCCC",
    cloud_height=300.0,
    cloud_thickness=32.0,
    cloud_cell_size=32.0,

    rain_particle_density=0.1,
    chain=(
        ("medium_cloud", 0.25, 0.25, 0.50, 0.75),
        ("light_rain", 0.00, 0.50, 0.50, 0.05),
        ("snow_flurry", 1.00, 0.00, 0.00, 0.00),
    ),
)

OVERCAST_LIGHT_RAIN = WeatherState(
    name="overcast_light_rain",
    day_sky_hex="#979AA1",
    dawn_sky_hex="#CBC0D6",
    night_sky_hex="#000000",
    sky_mode="custom_palette",
    sky_sunset_strength=0.0,
    cloud_density=0.6,
    cloud_color_hex="#5D5F69",
    cloud_shadow_hex="#5D5F69",
    cloud_height=300.0,
    cloud_thickness=128.0,
    cloud_cell_size=32.0,
    rain_particle_density=0.3,
    chain=(
        ("light_rain", 0.01, 0.25, 0.50, 0.75),
        ("overcast", 0.50, 0.50, 0.50, 0.75),
        ("overcast_rain", 0.01, 0.30, 0.20, 0.50),
        ("overcast_light_snow", 0.25, 0.00, 0.00, 0.00),
    ),
)

OVERCAST_RAIN = WeatherState(
    name="overcast_rain",
    day_sky_hex="#777D89",
    dawn_sky_hex="#CBC0D6",
    night_sky_hex="#000000",
    sky_mode="custom_palette",
    sky_sunset_strength=0.0,
    cloud_density=0.6,
    cloud_color_hex="#5D5F69",
    cloud_shadow_hex="#5D5F69",
    cloud_height=280.0,
    cloud_thickness=128.0,
    cloud_cell_size=32.0,
    rain_particle_density=0.65,
    chain=(
        ("overcast_light_rain", 0.01, 0.30, 0.40, 0.75),
        ("overcast_heavy_rain", 0.01, 0.20, 0.10, 0.50),
        ("overcast_snow", 0.50, 0.00, 0.00, 0.00),
    ),
)

OVERCAST_HEAVY_RAIN = WeatherState(
    name="overcast_heavy_rain",
    day_sky_hex="#656D7C",
    dawn_sky_hex="#CBC0D6",
    night_sky_hex="#000000",
    sky_mode="custom_palette",
    sky_sunset_strength=0.0,
    cloud_density=0.6,
    cloud_color_hex="#494B54",
    cloud_shadow_hex="#494B54",
    cloud_height=260.0,
    cloud_thickness=128.0,
    cloud_cell_size=32.0,
    rain_particle_density=0.95,
    chain=(
        ("overcast_rain", 0.00, 0.75, 0.75, 0.85),
        ("overcast_heavy_snow", 1.00, 0.00, 0.00, 0.00),
        ("thunderstorm", 0.00, 0.05, 0.25, 0.50),
    ),
)

THUNDERSTORM = WeatherState(
    name="thunderstorm",
    day_sky_hex="#4E5160",
    dawn_sky_hex="#CBC0D6",
    night_sky_hex="#000000",
    sky_mode="custom_palette",
    sky_sunset_strength=0.0,
    cloud_density=0.6,
    cloud_color_hex="#393B42",
    cloud_shadow_hex="#393B42",
    cloud_height=260.0,
    cloud_thickness=128.0,
    cloud_cell_size=32.0,
    rain_particle_density=0.95,

    lightning_intensity=0.001,
    chain=(
        ("overcast_heavy_rain", 0.05, 0.50, 0.50, 0.50),
        ("superstorm", 0.00, 0.00, 0.00, 0.10),
        ("snowstorm", 1.00, 0.00, 0.00, 0.00),
    ),
)

SUPERSTORM = WeatherState(
    name="superstorm",
    day_sky_hex="#40434F",
    dawn_sky_hex="#CBC0D6",
    night_sky_hex="#000000",
    sky_mode="custom_palette",
    sky_sunset_strength=0.0,
    cloud_density=0.6,
    cloud_color_hex="#2E3036",
    cloud_shadow_hex="#2E3036",
    cloud_height=260.0,
    cloud_thickness=128.0,
    cloud_cell_size=32.0,
    rain_particle_density=1.0,

    lightning_intensity=0.003,
    chain=(
        ("thunderstorm", 0.00, 1.00, 1.00, 1.00),
        ("snowstorm", 1.00, 0.00, 0.00, 0.00),
    ),
)

SNOWSTORM = WeatherState(
    name="snowstorm",
    day_sky_hex="#62758D",
    dawn_sky_hex="#CBC0D6",
    night_sky_hex="#000000",
    sky_mode="custom_palette",
    sky_sunset_strength=0.0,
    cloud_density=0.6,
    cloud_color_hex="#656A83",
    cloud_shadow_hex="#656A83",
    cloud_height=260.0,
    cloud_thickness=148.0,
    cloud_cell_size=32.0,
    snow_particle_density=1.0,

    lightning_intensity=0.0003,

    damage_per_second=1.0,
    chain=(
        ("overcast_heavy_snow", 0.15, 1.00, 1.00, 1.00),
    ),
)

LIGHT_HAZE = WeatherState(
    name="light_haze",
    day_sky_hex="#DAEDFB",

    dawn_sky_hex="#DAACFB",
    night_sky_hex="#000000",
    sky_mode="custom_palette",
    cloud_density=0.1,
    cloud_color_hex="#FFFFFF",
    cloud_shadow_hex="#FFFFFF",
    cloud_height=300.0,
    cloud_thickness=4.0,
    cloud_cell_size=32.0,
    fog_color_hex="#DAEDFB",
    fog_distance=120.0,
    chain=(
        ("clear", 1.00, 0.85, 0.40, 0.10),
        ("haze", 0.00, 0.00, 0.00, 0.25),
    ),
)

HAZE = WeatherState(
    name="haze",
    day_sky_hex="#F4DFBE",
    dawn_sky_hex="#F9A09C",
    night_sky_hex="#000000",
    sky_mode="custom_palette",
    sky_sunset_strength=0.0,
    cloud_density=0.4,
    cloud_color_hex="#DDC194",
    cloud_shadow_hex="#DDC194",
    cloud_height=300.0,
    cloud_thickness=64.0,
    cloud_cell_size=32.0,
    fog_color_hex="#F4DFBE",
    fog_distance=40.0,
    chain=(
        ("light_haze", 1.00, 0.95, 0.50, 0.10),
        ("duststorm", 0.00, 0.00, 0.00, 0.20),
    ),
)

DUSTSTORM = WeatherState(
    name="duststorm",
    day_sky_hex="#F4DFBE",
    dawn_sky_hex="#F9A09C",
    night_sky_hex="#000000",
    sky_mode="custom_palette",
    sky_sunset_strength=0.0,
    cloud_density=0.6,
    cloud_color_hex="#AC9673",
    cloud_shadow_hex="#AC9673",
    cloud_height=260.0,
    cloud_thickness=180.0,
    cloud_cell_size=32.0,
    fog_color_hex="#AC9673",
    fog_distance=18.0,
    dust_particle_density=0.95,
    damage_per_second=1.0,
    lightning_intensity=0.0003,
    chain=(
        ("haze", 1.00, 1.00, 0.97, 0.35),
    ),
)

GLOBO_WEATHERS: tuple[WeatherState, ...] = (
    CLEAR,
    LIGHT_CLOUD,
    MEDIUM_CLOUD,
    OVERCAST,
    FOG,
    LIGHT_SNOW,
    SNOW_FLURRY,
    OVERCAST_LIGHT_SNOW,
    OVERCAST_SNOW,
    OVERCAST_HEAVY_SNOW,
    LIGHT_RAIN,
    SUN_SHOWER,
    OVERCAST_LIGHT_RAIN,
    OVERCAST_RAIN,
    OVERCAST_HEAVY_RAIN,
    THUNDERSTORM,
    SUPERSTORM,
    SNOWSTORM,
    LIGHT_HAZE,
    HAZE,
    DUSTSTORM,
)

# Gameplay weather classes for rain, snow, and damaging storms.
# Lighter precipitation states (light_rain, sun_shower, light_snow, snow_flurry,
# overcast_light_*) still render particles but do not trigger rain/snow/damage
# survival effects.
GAMEPLAY_RAIN_WEATHERS: frozenset[str] = frozenset({
    "overcast_rain",
    "overcast_heavy_rain",
    "thunderstorm",
    "superstorm",
})
GAMEPLAY_SNOW_WEATHERS: frozenset[str] = frozenset({
    "overcast_snow",
    "overcast_heavy_snow",
    "snowstorm",
})
GAMEPLAY_DAMAGE_WEATHERS: frozenset[str] = frozenset({
    "duststorm",
    "snowstorm",
})


def get_weather(name: str) -> WeatherState:
    """Return the `WeatherState` with the given `name` or raise ValueError."""
    for w in GLOBO_WEATHERS:
        if w.name == name:
            return w
    known = ", ".join(w.name for w in GLOBO_WEATHERS)
    raise ValueError(f"unknown weather {name!r}; known states: {known}")

__all__ = [
    "CLEAR",
    "DUSTSTORM",
    "FOG",
    "GAMEPLAY_DAMAGE_WEATHERS",
    "GAMEPLAY_RAIN_WEATHERS",
    "GAMEPLAY_SNOW_WEATHERS",
    "GLOBO_WEATHERS",
    "HAZE",
    "LIGHT_CLOUD",
    "LIGHT_HAZE",
    "LIGHT_RAIN",
    "LIGHT_SNOW",
    "MEDIUM_CLOUD",
    "OVERCAST",
    "OVERCAST_HEAVY_RAIN",
    "OVERCAST_HEAVY_SNOW",
    "OVERCAST_LIGHT_RAIN",
    "OVERCAST_LIGHT_SNOW",
    "OVERCAST_RAIN",
    "OVERCAST_SNOW",
    "SNOWSTORM",
    "SNOW_FLURRY",
    "SUN_SHOWER",
    "SUPERSTORM",
    "THUNDERSTORM",
    "WeatherState",
    "get_weather",
]
