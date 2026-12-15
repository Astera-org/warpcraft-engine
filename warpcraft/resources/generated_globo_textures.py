from __future__ import annotations

# Original pixel art for Globo's main-mod textures.
#
# The Globo game's own plant sprites, HUD icons and glowing blocks have
# unverified redistribution rights, so public builds paint their own versions
# here: the same subjects and palettes (a speckled egg, a red bed, a thorn
# bush, a cluster of golden mushrooms, a glowing ember...) drawn from
# geometric primitives. No third-party pixels are read or sampled. An asset
# pack that provides the original PNGs still overrides every slot.
#
# File map:
#   PixelCanvas            clipped RGBA drawing primitives in pixel units
#   _paint_*               one painter per texture slot
#   GLOBO_TEXTURE_PAINTERS slot name -> (canvas size, painter)
#   generate_globo_texture entry point used by generated_visuals.py
#
# Painted originals were 128x128 sprites, so their stand-ins use a 32x32
# canvas; the 16x16 pixel-art originals keep 16x16. Each painter receives a
# generator seeded from the slot key, so a texture is identical in every
# process and on every device.
from collections.abc import Callable
import hashlib
import math

import numpy as np

Color = tuple[int, int, int, int]


def rgb(hex_color: str, alpha: int = 255) -> Color:
    value = hex_color.lstrip("#")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16), alpha)


def shade(color: Color, factor: float) -> Color:
    return (*(int(np.clip(channel * factor, 0, 255)) for channel in color[:3]), color[3])


class PixelCanvas:
    """A square RGBA image whose primitives clip silently at the border."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.rgba = np.zeros((size, size, 4), dtype=np.uint8)

    def plot(self, x: float, y: float, color: Color) -> None:
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < self.size and 0 <= iy < self.size:
            self.rgba[iy, ix] = color

    def line(self, x0: float, y0: float, x1: float, y1: float, color: Color, width: float = 1.0) -> None:
        # Dense sampling along the segment is simpler than Bresenham and
        # supports fractional widths for tapering stems.
        steps = max(1, int(math.ceil(max(abs(x1 - x0), abs(y1 - y0)) * 2)))
        radius = max(0.0, (width - 1.0) / 2.0)
        for i in range(steps + 1):
            t = i / steps
            x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            if radius == 0.0:
                self.plot(x, y, color)
            else:
                self.ellipse(x, y, radius, radius, color)

    def polyline(self, points: list[tuple[float, float]], color: Color, width: float = 1.0) -> None:
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            self.line(x0, y0, x1, y1, color, width)

    def ellipse(self, cx: float, cy: float, rx: float, ry: float, color: Color) -> None:
        y, x = np.indices((self.size, self.size))
        inside = ((x - cx) / max(rx, 0.5)) ** 2 + ((y - cy) / max(ry, 0.5)) ** 2 <= 1.0
        self.rgba[inside] = color

    def polygon(self, points: list[tuple[float, float]], color: Color) -> None:
        # Even-odd fill sampled at pixel centres.
        y, x = np.indices((self.size, self.size)) + 0.0
        inside = np.zeros((self.size, self.size), dtype=bool)
        for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]):
            crosses = (y0 > y) != (y1 > y)
            edge_x = x0 + (y - y0) * (x1 - x0) / ((y1 - y0) or 1e-9)
            inside ^= crosses & (x < edge_x)
        self.rgba[inside] = color

    def leaf(self, x0: float, y0: float, x1: float, y1: float, half_width: float,
             body: Color, rib: Color | None = None) -> None:
        # A leaf is a lens around its midrib: widest in the middle, pointed at
        # both ends. The optional rib colour draws the vein over the body.
        y, x = np.indices((self.size, self.size))
        dx, dy = x1 - x0, y1 - y0
        length_sq = max(dx * dx + dy * dy, 1e-6)
        t = ((x - x0) * dx + (y - y0) * dy) / length_sq
        distance = np.abs((x - x0) * dy - (y - y0) * dx) / math.sqrt(length_sq)
        inside = (t >= 0.0) & (t <= 1.0) & (distance <= half_width * np.sin(np.pi * np.clip(t, 0, 1)) + 0.35)
        self.rgba[inside] = body
        if rib is not None:
            self.line(x0, y0, x0 + dx * 0.85, y0 + dy * 0.85, rib)

    def outline(self, color: Color) -> None:
        """Darken the opaque pixels that touch transparency, like hand-drawn sprites."""
        opaque = self.rgba[..., 3] > 0
        padded = np.pad(opaque, 1, constant_values=False)
        neighbours_clear = (~padded[:-2, 1:-1]) | (~padded[2:, 1:-1]) | (~padded[1:-1, :-2]) | (~padded[1:-1, 2:])
        self.rgba[opaque & neighbours_clear] = color

    def speckle(self, rng: np.random.Generator, colors: list[Color], probability: float) -> None:
        """Recolour a random share of opaque pixels, for texture within a shape."""
        opaque = self.rgba[..., 3] > 0
        pick = opaque & (rng.random(opaque.shape) < probability)
        choice = rng.integers(len(colors), size=opaque.shape)
        for index, color in enumerate(colors):
            self.rgba[pick & (choice == index)] = color


# ---------------------------------------------------------------------------
# HUD icons
# ---------------------------------------------------------------------------

def _egg(canvas: PixelCanvas) -> None:
    # A lit ovoid: narrower above its centre, shaded from a light at the upper
    # left in four tones, with a darker rim.
    tones = [rgb("#f6ecd2"), rgb("#e6d5ae"), rgb("#cdb98c"), rgb("#a9946a")]
    cx, cy = 7.5, 8.5
    for y in range(canvas.size):
        for x in range(canvas.size):
            ry = 6.4
            rx = 4.2 if y < cy else 4.9
            nx, ny = (x - cx) / rx, (y - cy) / ry
            if nx * nx + ny * ny > 1.0:
                continue
            light = -0.55 * nx - 0.7 * ny
            tone = 0 if light > 0.45 else 1 if light > -0.05 else 2 if light > -0.5 else 3
            canvas.plot(x, y, tones[tone])
    canvas.outline(rgb("#6f5d3f"))
    canvas.plot(5, 5, rgb("#fffaf0"))
    canvas.plot(5, 6, rgb("#fffaf0"))


def _paint_lay_egg(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    _egg(canvas)


def _paint_lay_egg_disabled(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # The same egg under a red "not available" ring and bar.
    _egg(canvas)
    red = rgb("#d42020")
    y, x = np.indices((canvas.size, canvas.size))
    radius = np.hypot(x - 7.5, y - 7.5)
    canvas.rgba[(radius >= 6.0) & (radius <= 7.6)] = red
    canvas.line(3.0, 3.0, 12.0, 12.0, red, width=2.0)


def _paint_sleep(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # A bed seen from above one corner: a red blanket over a mattress block,
    # a white pillow at the head and short wooden legs.
    wood = rgb("#6b4220")
    for x, top, bottom in [(1, 9, 12), (7, 12, 15), (14, 8, 11)]:
        canvas.line(x, top, x, bottom, wood)
    canvas.polygon([(0.5, 6.5), (8.5, 2.0), (15.5, 5.5), (7.5, 10.5)], rgb("#b52326"))
    canvas.polygon([(0.5, 6.5), (7.5, 10.5), (7.5, 13.5), (0.5, 9.5)], rgb("#7d1417"))
    canvas.polygon([(7.5, 10.5), (15.5, 5.5), (15.5, 8.5), (7.5, 13.5)], rgb("#981b1e"))
    canvas.line(2, 7, 8, 3, rgb("#d2423f"))
    canvas.polygon([(9.0, 3.6), (12.4, 2.2), (15.0, 4.6), (11.8, 6.2)], rgb("#f4f4f4"))
    canvas.line(12, 6, 15, 5, rgb("#c4c4cc"))
    canvas.outline(rgb("#3a1410"))


# ---------------------------------------------------------------------------
# Solid blocks
# ---------------------------------------------------------------------------

def _paint_glow_stone(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # A bright yellow stone with a darker bevelled rim and lighter flecks.
    size = canvas.size
    canvas.rgba[...] = rgb("#f2d21b")
    canvas.speckle(rng, [rgb("#f8e04a"), rgb("#e9c712"), rgb("#fbe86e")], 0.35)
    rim = rgb("#c9a40b")
    canvas.rgba[0, :] = canvas.rgba[-1, :] = rim
    canvas.rgba[:, 0] = canvas.rgba[:, -1] = rim
    inner = rgb("#dcb810")
    canvas.rgba[1, 1:size - 1] = canvas.rgba[size - 2, 1:size - 1] = inner
    canvas.rgba[1:size - 1, 1] = canvas.rgba[1:size - 1, size - 2] = inner


def _paint_ember(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # Cooling lava rock: dark crust plates separated by glowing cracks. Each
    # pixel belongs to its nearest seed; pixels near a plate border glow.
    size = canvas.size
    seeds = rng.random((18, 2)) * size
    y, x = np.indices((size, size))
    # Wrap the distance so the texture tiles across neighbouring block faces.
    dx = np.abs(x[None] - seeds[:, 0, None, None])
    dy = np.abs(y[None] - seeds[:, 1, None, None])
    distance = np.hypot(np.minimum(dx, size - dx), np.minimum(dy, size - dy))
    ordered = np.sort(distance, axis=0)
    border = ordered[1] - ordered[0]
    canvas.rgba[...] = rgb("#2b0c07")
    canvas.speckle(rng, [rgb("#41120a"), rgb("#1c0805"), rgb("#5a1a0c")], 0.45)
    canvas.rgba[border < 1.2] = rgb("#7e170a")
    canvas.rgba[border < 0.75] = rgb("#e8540f")
    canvas.rgba[border < 0.3] = rgb("#ffcf40")


# ---------------------------------------------------------------------------
# Plant sprites (drawn as crossed billboards)
# ---------------------------------------------------------------------------

def _paint_brambles(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # Arching green canes carrying clusters of dark red leaves.
    cane = rgb("#2f6b2a")
    for start in (3, 7, 11, 14):
        canvas.polyline([(start, 15), (start - 1, 10), (start + 1, 5), (start, 1)], cane)
    for _ in range(16):
        cx, cy = rng.integers(1, 15), rng.integers(1, 14)
        canvas.ellipse(cx, cy, 1.0, 0.8, rgb("#7a1e24"))
        canvas.plot(cx, cy, rgb("#a83238"))
    canvas.speckle(rng, [rgb("#3f8a35")], 0.12)


def _thorn_bush(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    greens = [rgb("#2e6b25"), rgb("#3f8a30"), rgb("#53a03a"), rgb("#24561d")]
    y, x = np.indices((canvas.size, canvas.size))
    body = (((x - 7.5) / 7.2) ** 2 + ((y - 9.0) / 7.0) ** 2) < 1.0
    ragged = rng.random(body.shape) < 0.82
    pick = rng.integers(len(greens), size=body.shape)
    for index, color in enumerate(greens):
        canvas.rgba[body & ragged & (pick == index)] = color
    for _ in range(10):
        canvas.plot(rng.integers(1, 15), rng.integers(3, 15), rgb("#8fbf5a"))


def _paint_thorns_1(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    _thorn_bush(canvas, rng)


def _paint_thorns_3(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # The fruiting thorn bush: the same bush with red berries.
    _thorn_bush(canvas, rng)
    for _ in range(9):
        bx, by = rng.integers(2, 14), rng.integers(4, 15)
        canvas.plot(bx, by, rgb("#d81f2a"))
        canvas.plot(bx + 1, by, rgb("#ff4a4a"))


def _paint_potato_plant(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # A low leafy clump; the tubers show at the soil line.
    for x0 in range(0, 16, 3):
        top = rng.integers(7, 10)
        canvas.leaf(x0 + 1, 14, x0 + rng.integers(-1, 3), top, 1.6, rgb("#3d8a45"), rgb("#2b6633"))
    canvas.speckle(rng, [rgb("#57a85b"), rgb("#2f7039")], 0.2)
    for tx in (2, 6, 10, 13):
        canvas.line(tx, 15, tx + 1, 15, rgb("#9c3b45"))
        canvas.plot(tx, 14, rgb("#b8505a"))


def _paint_flame(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # Tongues of fire: each column burns to a random height, hotter near its
    # base. Gaps between tongues stay transparent.
    size = canvas.size
    heights = np.clip(np.convolve(rng.integers(5, 15, size=size + 2), [0.25, 0.5, 0.25], mode="valid"), 3, 15)
    for x in range(size):
        height = int(heights[x])
        for depth in range(height):
            y = size - 1 - depth
            heat = depth / max(height, 1)
            color = rgb("#ffe066") if heat < 0.35 else rgb("#ffa21f") if heat < 0.65 else rgb("#e8521a") if heat < 0.9 else rgb("#b02a0c")
            canvas.plot(x, y, color)
    for _ in range(6):
        canvas.plot(rng.integers(0, size), rng.integers(0, 5), rgb("#e8521a", 200))


def _paint_barley(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # A clump of long arching blades, some ripening at the tips.
    size = canvas.size
    blades = [rgb("#5f9a2e"), rgb("#7cb83f"), rgb("#94c95a"), rgb("#4b7f24")]
    for _ in range(26):
        base_x = size / 2 + rng.normal(0, size / 7)
        top_x = base_x + rng.normal(0, size / 5)
        top_y = rng.integers(1, size // 3)
        bend = rng.normal(0, size / 10)
        canvas.polyline([(base_x, size - 1), ((base_x + top_x) / 2 + bend, size * 0.5), (top_x, top_y)],
                        blades[rng.integers(len(blades))])
        if rng.random() < 0.3:
            canvas.line(top_x, top_y, top_x, top_y + 2, rgb("#d8cf7a"))


def _paint_balloo_hyce_plant(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # Long, lobed blue-green leaves arching out from dark stems.
    stem = rgb("#1d3f2e")
    leaf_body, leaf_light, rib = rgb("#2a8264"), rgb("#5cc79e"), rgb("#134a37")
    for (x1, y1), (cx, cy) in [((3, 10), (8, 22)), ((10, 3), (12, 16)), ((22, 2), (19, 15)),
                               ((30, 9), (24, 21)), ((1, 20), (8, 27)), ((31, 19), (25, 27))]:
        canvas.polyline([(16, 31), (cx, cy), ((cx + x1) / 2, (cy + y1) / 2)], stem, width=1.5)
        canvas.leaf(cx, cy, x1, y1, 2.8, leaf_body, rib)
        canvas.leaf((cx + x1) / 2, (cy + y1) / 2, x1 + (x1 - cx) * 0.25, y1 + (y1 - cy) * 0.25 - 1, 1.6, leaf_light)
    canvas.speckle(rng, [rgb("#3aa07e")], 0.15)


def _paint_coffee(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # A purple-leaved shrub on thin dark stems.
    stem = rgb("#3a2342")
    tips = [(6, 6), (11, 2), (17, 4), (24, 3), (28, 9), (4, 14), (27, 16)]
    for tip in tips:
        canvas.polyline([(16, 31), (16 + (tip[0] - 16) * 0.4, 20), tip], stem)
    purples = [rgb("#6c5fc6"), rgb("#8d7fe0"), rgb("#5144a3"), rgb("#a99af0")]
    for _ in range(40):
        tip = tips[rng.integers(len(tips))]
        t = rng.random()
        x = 16 + (tip[0] - 16) * (0.3 + 0.7 * t) + rng.normal(0, 1.2)
        y = 31 + (tip[1] - 31) * (0.3 + 0.7 * t) + rng.normal(0, 1.2)
        canvas.leaf(x, y, x + rng.normal(0, 2.5), y - rng.uniform(1.5, 3.5), 1.4, purples[rng.integers(len(purples))])


def _paint_dawn_cactus(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # A pale green columnar cactus with two raised arms, ribbed and spined,
    # small red fruit and pebbles at its foot.
    body, light, dark = rgb("#7fae7a"), rgb("#a6d09b"), rgb("#5d8a60")
    canvas.ellipse(16, 28, 7, 2.2, rgb("#b9ad8f"))
    canvas.polygon([(19, 18), (23, 18), (23, 9), (24.5, 7.5), (26, 9), (26, 21), (19, 21)], body)
    canvas.polygon([(13, 22), (9, 22), (9, 14), (8, 12.5), (6.5, 14), (6.5, 25), (13, 25)], body)
    canvas.line(24, 9, 24, 19, light)
    canvas.line(7, 14, 7, 24, dark)
    canvas.polygon([(13, 28), (13, 7), (14.5, 4), (17.5, 4), (19, 7), (19, 28)], body)
    canvas.line(14, 6, 14, 27, light)
    canvas.line(16, 5, 16, 27, rgb("#93c08a"))
    canvas.line(18, 6, 18, 27, dark)
    canvas.speckle(rng, [rgb("#e8f0d0")], 0.06)
    canvas.outline(rgb("#3f6343"))
    for fx, fy in [(15, 10), (18, 15), (16, 20), (25, 12), (8, 18)]:
        canvas.plot(fx, fy, rgb("#d0303a"))
    for px in (10, 13, 19, 22):
        canvas.plot(px, 29, rgb("#8c8070"))


def _paint_descor(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # A small twisted tree: a dark trunk and a light green crown with pink
    # blossom.
    trunk = rgb("#3e3326")
    canvas.polyline([(16, 31), (14, 25), (18, 19), (15, 13)], trunk, width=2.0)
    canvas.line(15, 18, 9, 12, trunk)
    canvas.line(17, 16, 23, 11, trunk)
    for _ in range(26):
        canvas.ellipse(rng.normal(16, 6), rng.normal(9, 3.5), 1.6, 1.3, [rgb("#5a8f3c"), rgb("#79ad52")][rng.integers(2)])
    for _ in range(14):
        canvas.plot(rng.normal(16, 6.5), rng.normal(9, 4), rgb("#e7a3b8"))


def _paint_goldcap(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # A dense cluster of golden shelf mushrooms on twisting blue stems.
    canvas.ellipse(16, 30, 13, 1.6, rgb("#5b4a2c"))
    caps = [(7, 9, 5.5), (17, 5, 6.5), (26, 10, 5.0), (11, 16, 5.0), (22, 17, 5.5), (6, 22, 4.0), (16, 23, 4.5), (26, 23, 3.5)]
    for cx, cy, _ in caps:
        canvas.polyline([(cx, cy), (cx + rng.normal(0, 1.5), (cy + 30) / 2), (16 + (cx - 16) * 0.3, 30)], rgb("#2f4f9a"), width=2.0)
    for cx, cy, r in caps:
        canvas.ellipse(cx, cy + 1.2, r, r * 0.33, rgb("#7a4a0c"))
        canvas.ellipse(cx, cy, r, r * 0.42, rgb("#efb11a"))
        canvas.line(cx - r * 0.7, cy - 1, cx + r * 0.1, cy - 1, rgb("#ffdc62"))
        canvas.plot(cx + r * 0.5, cy, rgb("#c98510"))


def _paint_grib_weed(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # Dead, dried stalks twisting out of a tangled root.
    browns = [rgb("#6b5a3a"), rgb("#857049"), rgb("#4d4029")]
    for _ in range(9):
        points = [(16 + rng.normal(0, 2), 31)]
        x, y = points[0]
        for _ in range(6):
            x += rng.normal(0, 2.2)
            y -= rng.uniform(3, 5)
            points.append((x, y))
        canvas.polyline(points, browns[rng.integers(len(browns))])
    canvas.ellipse(16, 29, 5, 2, rgb("#4d4029"))


def _paint_gumboline(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # A pink, crumpled gum mass filling the whole sprite: fine folds from a
    # few summed waves, plus grain.
    size = canvas.size
    y, x = np.indices((size, size))
    folds = np.zeros((size, size))
    for _ in range(6):
        angle, frequency, phase = rng.uniform(0, np.pi), rng.uniform(0.6, 1.3), rng.uniform(0, 2 * np.pi)
        folds += np.sin((x * np.cos(angle) + y * np.sin(angle)) * frequency + phase)
    canvas.rgba[...] = rgb("#ef9fc0")
    canvas.rgba[folds > 1.2] = rgb("#dd75a3")
    canvas.rgba[folds > 2.4] = rgb("#c4508a")
    canvas.rgba[folds < -1.4] = rgb("#f9c9dc")
    canvas.speckle(rng, [rgb("#f6b4cf"), rgb("#e488b0")], 0.18)


def _paint_moon_berry(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # A dark-leaved plant topped by pale, glowing cyan blossoms.
    for (x0, y0, x1, y1) in [(16, 31, 5, 20), (16, 31, 27, 19), (15, 30, 9, 25), (17, 30, 25, 26)]:
        canvas.leaf(x0, y0, x1, y1, 3.0, rgb("#245a3a"), rgb("#173d27"))
    for tip in [(9, 9), (16, 5), (23, 8), (13, 13), (20, 13)]:
        canvas.line(16, 26, tip[0], tip[1] + 2, rgb("#2d6b44"))
        for angle in np.linspace(0, 2 * np.pi, 6, endpoint=False):
            canvas.line(tip[0], tip[1], tip[0] + 2.6 * np.cos(angle), tip[1] + 2.6 * np.sin(angle), rgb("#9ff2ee"))
        canvas.plot(tip[0], tip[1], rgb("#ffffff"))


def _paint_papaya(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # A tall green stalk with broad leaves alternating up its length.
    stalk = rgb("#4f8f2a")
    canvas.polyline([(15, 31), (16, 22), (14, 13), (17, 2)], stalk, width=2.0)
    for index, y in enumerate(range(27, 3, -5)):
        side = 1 if index % 2 == 0 else -1
        canvas.leaf(15.5, y, 15.5 + side * 10, y - 6, 2.6, rgb("#6dbb3a"), rgb("#3f7a22"))
    canvas.speckle(rng, [rgb("#8fd357")], 0.1)


def _paint_pulse_blossom(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # A dormant pulse blossom: a closed orange bud above a rosette of leaves.
    _pulse_blossom_leaves(canvas)
    canvas.line(16, 26, 16, 12, rgb("#3a7d2a"), width=1.5)
    canvas.ellipse(16, 9, 4.5, 4.5, rgb("#e8901c"))
    canvas.ellipse(15, 8, 2.5, 2.5, rgb("#ffc23d"))
    for dx in (-3, 0, 3):
        canvas.line(16 + dx * 0.5, 5, 16 + dx, 13, rgb("#a8540f"))
    canvas.outline(rgb("#2a2a14"))


def _paint_pulse_blossom_on(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # The active pulse blossom: an open yellow flower with an orange heart.
    _pulse_blossom_leaves(canvas)
    canvas.line(16, 26, 16, 14, rgb("#3a7d2a"), width=1.5)
    for angle in np.linspace(0, 2 * np.pi, 14, endpoint=False):
        canvas.leaf(16, 10, 16 + 9 * np.cos(angle), 10 + 8 * np.sin(angle), 1.6, rgb("#ffd21f"))
    canvas.ellipse(16, 10, 3.2, 3.0, rgb("#d0690e"))
    canvas.ellipse(15, 9, 1.4, 1.2, rgb("#f59a2a"))
    canvas.outline(rgb("#3a2a0a"))


def _pulse_blossom_leaves(canvas: PixelCanvas) -> None:
    for (x0, y0, x1, y1) in [(16, 29, 4, 24), (16, 29, 28, 24), (15, 28, 7, 31), (17, 28, 26, 31), (16, 27, 16, 20)]:
        canvas.leaf(x0, y0, x1, y1, 3.2, rgb("#4caa2e"), rgb("#2f7a1c"))


def _paint_sea_beans(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # A seafloor cluster of dark stalks ending in teal, blue-tipped pods.
    for base_x in (3, 7, 10, 14, 18, 21, 25, 29):
        height = rng.integers(8, 18)
        top_x, top_y = base_x + rng.normal(0, 1.5), 31 - height
        canvas.line(base_x, 31, top_x, top_y + 2, rgb("#33382a"), width=1.2)
        canvas.leaf(top_x, top_y + 3, top_x, top_y - 4, 1.9, rgb("#3c9a96"))
        canvas.leaf(top_x, top_y - 1, top_x, top_y - 4, 1.0, rgb("#86dcea"))
        canvas.plot(top_x, top_y - 4, rgb("#2d63c8"))
    canvas.ellipse(16, 31, 14, 1.0, rgb("#4d5a3a"))


def _paint_sumac(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # A bare, branching grey twig hung with clusters of pink-red berries.
    twig = rgb("#4a4650")
    canvas.polyline([(15, 31), (16, 22), (13, 14), (15, 5)], twig, width=1.5)
    branches = [((16, 22), (24, 14)), ((14, 16), (6, 9)), ((14, 12), (22, 5)), ((16, 25), (7, 20))]
    for start, end in branches:
        canvas.line(*start, *end, twig)
    for _, (ex, ey) in branches + [((0, 0), (15, 4))]:
        for _ in range(9):
            bx, by = ex + rng.normal(0, 1.8), ey + rng.normal(0, 1.5)
            canvas.ellipse(bx, by, 0.9, 0.9, rgb("#c23a52"))
            canvas.plot(bx - 0.4, by - 0.4, rgb("#f07a90"))


def _paint_sun_berry(canvas: PixelCanvas, rng: np.random.Generator) -> None:
    # A golden, glowing lotus: layered amber petals around a bright centre.
    for angle in np.linspace(np.pi * 1.05, np.pi * 1.95, 7):
        canvas.leaf(16, 19, 16 + 13 * np.cos(angle), 19 + 13 * np.sin(angle), 3.0, rgb("#d9861c"), rgb("#9c4f0c"))
    for angle in np.linspace(np.pi * 1.2, np.pi * 1.8, 5):
        canvas.leaf(16, 19, 16 + 9 * np.cos(angle), 19 + 9 * np.sin(angle), 2.4, rgb("#f6b23a"))
    canvas.ellipse(16, 18, 3.0, 2.4, rgb("#fff0a0"))
    canvas.line(16, 21, 15, 31, rgb("#7a4a14"), width=1.2)
    canvas.speckle(rng, [rgb("#ffd36a")], 0.08)


# Slot name -> (canvas size, painter). Sizes follow the originals' style:
# 16 for pixel-art icons, blocks and bushes, 32 for painted plant sprites.
GLOBO_TEXTURE_PAINTERS: dict[str, tuple[int, Callable[[PixelCanvas, np.random.Generator], None]]] = {
    "lay_egg": (16, _paint_lay_egg),
    "lay_egg_disabled": (16, _paint_lay_egg_disabled),
    "sleep": (16, _paint_sleep),
    "glow_stone": (16, _paint_glow_stone),
    "ember": (32, _paint_ember),
    "flame": (16, _paint_flame),
    "brambles": (16, _paint_brambles),
    "thorns_1": (16, _paint_thorns_1),
    "thorns_3": (16, _paint_thorns_3),
    "potato_plant": (16, _paint_potato_plant),
    "barley": (32, _paint_barley),
    "balloo_hyce_plant": (32, _paint_balloo_hyce_plant),
    "coffee": (32, _paint_coffee),
    "dawn_cactus": (32, _paint_dawn_cactus),
    "descor": (32, _paint_descor),
    "goldcap": (32, _paint_goldcap),
    "grib_weed": (32, _paint_grib_weed),
    "gumboline": (32, _paint_gumboline),
    "moon_berry": (32, _paint_moon_berry),
    "papaya": (32, _paint_papaya),
    "pulse_blossom": (32, _paint_pulse_blossom),
    "pulse_blossom_on": (32, _paint_pulse_blossom_on),
    "sea_beans": (32, _paint_sea_beans),
    "sumac": (32, _paint_sumac),
    "sun_berry": (32, _paint_sun_berry),
}


def generate_globo_texture(key: str, name: str) -> np.ndarray:
    size, painter = GLOBO_TEXTURE_PAINTERS[name]
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    canvas = PixelCanvas(size)
    painter(canvas, np.random.default_rng(seed))
    return canvas.rgba
