from __future__ import annotations

import warp as wp

from warpcraft.engine.kernel_components import FrameTargets
from .blocks import BLOCK_EGG, BLOCK_SLEEP

from warpcraft.resources import ResourceId

# Number of visible hotbar slots.
HOTBAR_NUM_SLOTS: int = 4

HOTBAR_SLOT_EGG:    int = 2
HOTBAR_SLOT_SLEEP:  int = 3

# Slots 0..HOTBAR_NUM_LOOT_SLOTS-1 are loot slots; the rest are special items.
HOTBAR_NUM_LOOT_SLOTS: int = 2

# Hotbar visual geometry — baseline values at render_width = 512.
# All pixel sizes scale linearly with render_width so the bar looks
# the same across 256, 512, 1024 renders.
_HOTBAR_SLOT_PX:        int = 40  # slot outer side at 512px
_HOTBAR_BORDER_PX:      int = 2   # border thickness at 512px
_HOTBAR_GAP_PX:         int = 4   # gap between adjacent slots at 512px
_HOTBAR_MARGIN_Y:       int = 6   # gap between bar bottom and frame bottom at 512px
_HOTBAR_REF_W:          int = 512  # reference render_width for the baseline values above
_HOTBAR_MIN_DIGIT_SLOT: int = 8   # slots smaller than this skip human-readable digits (below ~128x128)


@wp.struct
class HotbarRenderConfig:
    # All geometry is resolved in Python at env creation time so the kernel
    # reads pre-computed values instead of repeating the arithmetic per thread.
    slot_size:     int    # px per slot
    border:        int    # border ring thickness in px (full-resolution mode)
    stride:        int    # slot_size + gap between adjacent slots
    bar_x0:        int    # hotbar left edge (inclusive)
    bar_x1:        int    # hotbar right edge (exclusive)
    bar_y0:        int    # hotbar top edge (inclusive)
    bar_y1:        int    # hotbar bottom edge (exclusive)
    icon_uv_lo:    float  # icon UV start  (0.0 normal; 0.25 small-slot crop)
    icon_uv_range: float  # icon UV extent (1.0 normal; 0.5  small-slot crop)
    small_mode:    int    # 0 = full border + digits; 1 = dot indicator only


def make_hotbar_render_config(render_width: int, render_height: int, num_slots: int) -> HotbarRenderConfig:
    slot_size  = _HOTBAR_SLOT_PX  * render_width // _HOTBAR_REF_W
    border     = max(1, _HOTBAR_BORDER_PX * render_width // _HOTBAR_REF_W)
    gap        = max(1, _HOTBAR_GAP_PX    * render_width // _HOTBAR_REF_W)
    margin_bot = max(2, _HOTBAR_MARGIN_Y  * render_width // _HOTBAR_REF_W)
    total_w    = num_slots * slot_size + (num_slots - 1) * gap
    bar_x0     = (render_width  - total_w) // 2
    bar_y0     =  render_height - slot_size - margin_bot
    small      =  slot_size < _HOTBAR_MIN_DIGIT_SLOT

    cfg = HotbarRenderConfig()
    cfg.slot_size     = slot_size
    cfg.border        = border
    cfg.stride        = slot_size + gap
    cfg.bar_x0        = bar_x0
    cfg.bar_x1        = bar_x0 + total_w
    cfg.bar_y0        = bar_y0
    cfg.bar_y1        = bar_y0 + slot_size
    cfg.icon_uv_lo    = float(0.25) if small else float(0.0)
    cfg.icon_uv_range = float(0.5)  if small else float(1.0)
    cfg.small_mode    = 1 if small else 0
    return cfg


@wp.kernel
def build_hotbar_slots_kernel(
    loot_block_id:  wp.array2d(dtype=wp.int32),  # [num_worlds, num_loot_slots]
    hotbar_slots:   wp.array2d(dtype=wp.int32),  # [num_worlds, num_slots]
    num_slots:      int,
    num_loot_slots: int,
) -> None:
    # One thread per world.
    # Last 2 slots are pinned: slot[-2] = BLOCK_EGG, slot[-1] = BLOCK_SLEEP.
    # First num_loot_slots slots mirror loot_block_id directly.
    world    = wp.tid()
    num_free = num_slots - 2

    for i in range(num_free):
        if i < num_loot_slots:
            hotbar_slots[world, i] = loot_block_id[world, i]
        else:
            hotbar_slots[world, i] = 0

    hotbar_slots[world, num_free]     = BLOCK_EGG
    hotbar_slots[world, num_free + 1] = BLOCK_SLEEP


# 3×5 pixel font for digits 0-9.  Each glyph is a 15-bit int; bit index =
# row*3+col (row 0 = top, col 0 = left).  Set bit → pixel is lit.
@wp.func
def _hotbar_digit_glyph(d: int) -> int:
    if d == 0: return 31599
    if d == 1: return 29850
    if d == 2: return 29671
    if d == 3: return 31143
    if d == 4: return 18925
    if d == 5: return 31183
    if d == 6: return 31695
    if d == 7: return 18727
    if d == 8: return 31727
    return 31215  # 9


@wp.func
def _hotbar_digit_pixel(d: int, row: int, col: int) -> int:
    return (_hotbar_digit_glyph(d) >> (row * 3 + col)) & 1


@wp.kernel
def render_hotbar_kernel(
    frame:                FrameTargets,
    selected_hotbar_slot: wp.array(dtype=wp.int32),   # [num_worlds] slot index 0-3
    hotbar_slots:         wp.array2d(dtype=wp.int32),  # [num_worlds, num_slots]
    num_slots:            int,
    icon_atlas:           wp.Texture2D,
    num_icon_entries:     int,
    egg_icon:             wp.Texture2D,
    egg_disabled_icon:    wp.Texture2D,
    egg_available:        wp.array(dtype=wp.int32),    # [num_worlds] 1=can lay, 0=cannot
    sleep_icon:           wp.Texture2D,
    hcfg:                 HotbarRenderConfig,
    loot_count:           wp.array2d(dtype=wp.int32),  # [num_worlds, num_loot_slots]
) -> None:
    # One thread per (world, screen-y, screen-x).  Draws the horizontal
    # hotbar at the bottom-centre of the frame.  Pixels outside the hotbar
    # area return immediately so almost all threads in the dim are early-out.
    world, py, px = wp.tid()

    # Cull pixels outside the bar rectangle using pre-computed bounds.
    if px < hcfg.bar_x0 or px >= hcfg.bar_x1:
        return
    if py < hcfg.bar_y0 or py >= hcfg.bar_y1:
        return

    # Which slot does this pixel belong to?
    rel_x        = px - hcfg.bar_x0
    slot_idx     = rel_x // hcfg.stride
    slot_local_x = rel_x - slot_idx * hcfg.stride
    slot_local_y = py - hcfg.bar_y0

    if slot_idx < 0 or slot_idx >= num_slots:
        return
    if slot_local_x >= hcfg.slot_size:
        return  # pixel is in the gap between two slots

    block_id = hotbar_slots[world, slot_idx]

    # ── Border / selection indicator ─────────────────────────────────────────
    # The count-encoding pixel (bottom-right) is excluded from the border so
    # it always carries the machine-readable count regardless of selection.
    is_count_pixel = slot_local_x == hcfg.slot_size - 1 and slot_local_y == hcfg.slot_size - 1
    if slot_idx == selected_hotbar_slot[world] and not is_count_pixel:
        # small_mode: single red pixel at top-left corner (below ~128x128).
        # full  mode: red border ring, matching Globo's `stat_major` colour.
        if hcfg.small_mode != 0:
            in_selection = slot_local_x == 0 and slot_local_y == 0
        else:
            in_selection = (
                slot_local_x < hcfg.border
                or slot_local_x >= hcfg.slot_size - hcfg.border
                or slot_local_y < hcfg.border
                or slot_local_y >= hcfg.slot_size - hcfg.border
            )
        if in_selection:
            frame.rgba[world, py, px, 0] = wp.uint8(223)
            frame.rgba[world, py, px, 1] = wp.uint8(0)
            frame.rgba[world, py, px, 2] = wp.uint8(0)
            return

    # ── Slot interior ────────────────────────────────────────────────────────
    # Semi-transparent dark background — blend 60 % opaque black over the
    # existing world pixel, matching Luanti's hotbar slot style.
    world_r  = float(frame.rgba[world, py, px, 0])
    world_g  = float(frame.rgba[world, py, px, 1])
    world_b  = float(frame.rgba[world, py, px, 2])
    bg_alpha = float(0.6)
    frame.rgba[world, py, px, 0] = wp.uint8(world_r * (1.0 - bg_alpha))
    frame.rgba[world, py, px, 1] = wp.uint8(world_g * (1.0 - bg_alpha))
    frame.rgba[world, py, px, 2] = wp.uint8(world_b * (1.0 - bg_alpha))

    if block_id <= 0 or block_id >= num_icon_entries:
        return

    # ── Icon region ──────────────────────────────────────────────────────────
    # icon_uv_lo / icon_uv_range encode the crop pre-computed in Python:
    #   full mode : lo=0.0, range=1.0  (whole texture)
    #   small mode: lo=0.25, range=0.5 (central 50% — avoids transparent edges
    #               that nearest-filter would sample at 2×2 slot size)
    uv_u = hcfg.icon_uv_lo + float(slot_local_x) / float(hcfg.slot_size) * hcfg.icon_uv_range
    uv_v = hcfg.icon_uv_lo + float(slot_local_y) / float(hcfg.slot_size) * hcfg.icon_uv_range

    # Pinned action slots use generated icons or the selected asset pack overrides.
    color4 = wp.vec4f(0.0, 0.0, 0.0, 0.0)
    if block_id == BLOCK_EGG:
        if egg_available[world] > 0:
            color4 = wp.texture_sample(egg_icon,          wp.vec2f(uv_u, uv_v), dtype=wp.vec4f)
        else:
            color4 = wp.texture_sample(egg_disabled_icon, wp.vec2f(uv_u, uv_v), dtype=wp.vec4f)
    else:
        if block_id == BLOCK_SLEEP:
            color4 = wp.texture_sample(sleep_icon, wp.vec2f(uv_u, uv_v), dtype=wp.vec4f)
        else:
            atlas_v = (float(block_id) + uv_v) / float(num_icon_entries)
            color4  = wp.texture_sample(icon_atlas, wp.vec2f(uv_u, atlas_v), dtype=wp.vec4f)

    if color4[3] >= 0.3:
        frame.rgba[world, py, px, 0] = wp.uint8(color4[0] * 255.0)
        frame.rgba[world, py, px, 1] = wp.uint8(color4[1] * 255.0)
        frame.rgba[world, py, px, 2] = wp.uint8(color4[2] * 255.0)

    # ── Stack count overlay ──────────────────────────────────────────────────
    # Sleep slot has no count.  Egg slot uses egg_available (how many can be
    # laid), not inventory.  All other slots use inventory.
    if block_id != BLOCK_SLEEP:
        count = int(0)
        if block_id == BLOCK_EGG:
            count = egg_available[world]
        elif slot_idx < loot_count.shape[1]:
            count = loot_count[world, slot_idx]

        # Bottom-right pixel encodes count for CNN readability at any resolution.
        # Base is green; red channel grows with count: (R=count, G=255, B=0).
        # This is an absolute item count, clamped to the byte range. Keep that
        # observation contract even when different items have different stack
        # capacities; normalizing it would change existing policy inputs.
        if is_count_pixel:
            frame.rgba[world, py, px, 0] = wp.uint8(wp.min(count, 255))
            frame.rgba[world, py, px, 1] = wp.uint8(255)
            frame.rgba[world, py, px, 2] = wp.uint8(0)

        # The digits skip the count pixel: the shadow pass, offset one
        # digit-scale step, used to paint some digits over it.
        if count > 1 and hcfg.small_mode == 0 and not is_count_pixel:
            digit_scale  = wp.max(1, hcfg.slot_size // 20)
            dw           = 3 * digit_scale
            dh           = 5 * digit_scale
            dgap         = digit_scale
            dmargin      = wp.max(1, digit_scale)
            d0c          = count % 10
            d1c          = (count // 10) % 10
            d2c          = (count // 100) % 10
            num_digits   = int(1)
            if count >= 10:
                num_digits = 2
            if count >= 100:
                num_digits = 3
            total_text_w = num_digits * dw + (num_digits - 1) * dgap
            text_x0      = hcfg.slot_size - total_text_w - dmargin
            text_y0      = hcfg.slot_size - dh - dmargin

            # Shadow pass — dark offset one digit_scale step down-right.
            sx = slot_local_x - digit_scale
            sy = slot_local_y - digit_scale
            if sx >= text_x0 and sy >= text_y0 and sx < text_x0 + total_text_w and sy < text_y0 + dh:
                stx  = sx - text_x0
                sty  = sy - text_y0
                s_di = stx // (dw + dgap)
                s_lx = stx - s_di * (dw + dgap)
                if s_lx < dw and s_di < num_digits:
                    s_row = sty // digit_scale
                    s_col = s_lx // digit_scale
                    sd    = d0c
                    if num_digits == 2 and s_di == 0:
                        sd = d1c
                    if num_digits == 3:
                        if s_di == 0:
                            sd = d2c
                        elif s_di == 1:
                            sd = d1c
                    if _hotbar_digit_pixel(sd, s_row, s_col) != 0:
                        frame.rgba[world, py, px, 0] = wp.uint8(0)
                        frame.rgba[world, py, px, 1] = wp.uint8(0)
                        frame.rgba[world, py, px, 2] = wp.uint8(0)

            # White text pass.
            if slot_local_x >= text_x0 and slot_local_y >= text_y0 and slot_local_x < text_x0 + total_text_w and slot_local_y < text_y0 + dh:
                tx   = slot_local_x - text_x0
                ty   = slot_local_y - text_y0
                t_di = tx // (dw + dgap)
                t_lx = tx - t_di * (dw + dgap)
                if t_lx < dw and t_di < num_digits:
                    t_row = ty // digit_scale
                    t_col = t_lx // digit_scale
                    td    = d0c
                    if num_digits == 2 and t_di == 0:
                        td = d1c
                    if num_digits == 3:
                        if t_di == 0:
                            td = d2c
                        elif t_di == 1:
                            td = d1c
                    if _hotbar_digit_pixel(td, t_row, t_col) != 0:
                        frame.rgba[world, py, px, 0] = wp.uint8(255)
                        frame.rgba[world, py, px, 1] = wp.uint8(255)
                        frame.rgba[world, py, px, 2] = wp.uint8(255)


def init_hotbar_slots(num_worlds: int, device: str) -> wp.array:
    """Allocate the per-world hotbar slot buffer on `device`."""
    return wp.zeros((num_worlds, HOTBAR_NUM_SLOTS), dtype=wp.int32, device=device)


def load_hotbar_item_icons(device: str) -> "tuple[wp.Texture2D, wp.Texture2D, wp.Texture2D]":
    """Upload generated HUD icons or the selected pack's PNG overrides."""

    def _tex(filename: str) -> wp.Texture2D:
        from warpcraft.resources.asset_directory import load_visual_texture, resolve_asset_directory

        pixels = load_visual_texture(ResourceId("warpcraft.env.globo", f"main/textures/{filename}"),
                                     resolve_asset_directory())
        return wp.Texture2D(
            data=pixels,
            filter_mode=0,
            address_mode=1,
            normalized_coords=True,
            device=device,
        )

    return _tex("lay_egg.png"), _tex("lay_egg_disabled.png"), _tex("sleep.png")


def apply_globo_hotbar(env) -> None:
    """Build per-world hotbar slot contents from inventory, then draw the HUD.

    Must be called after all 3-D render passes so the HUD paints on top.
    """
    wp.launch(
        build_hotbar_slots_kernel,
        dim=env.num_worlds,
        inputs=[
            env._loot_block_id_wp,
            env._hotbar_slots_wp,
            int(HOTBAR_NUM_SLOTS),
            int(env._loot_block_id.shape[1]),
        ],
        device=env.device,
    )

    import torch as _torch
    cfg = env.config
    h = (env.player.hunger - float(cfg.egg_hunger_min)).clamp(min=0.0)
    e = (env.player.energy - float(cfg.egg_energy_min)).clamp(min=0.0)
    # ceil: first egg needs hunger > min (no cost headroom required up front).
    egg_available_t = _torch.minimum(
        _torch.ceil(h / float(cfg.egg_hunger_cost)).to(dtype=_torch.int32),
        _torch.ceil(e / float(cfg.egg_energy_cost)).to(dtype=_torch.int32),
    )
    egg_available_wp = wp.from_torch(egg_available_t, dtype=wp.int32)

    wp.launch(
        render_hotbar_kernel,
        dim=(env.num_worlds, env.render_height, env.render_width),
        inputs=[
            env._cached_frame,
            env._selected_hotbar_slot_wp,
            env._hotbar_slots_wp,
            int(HOTBAR_NUM_SLOTS),
            env._dropped_items.icon_atlas,
            int(env._dropped_items.icon_num_entries),
            env._egg_icon_tex,
            env._egg_disabled_icon_tex,
            egg_available_wp,
            env._sleep_icon_tex,
            env._hotbar_render_config,
            env._loot_count_wp,
        ],
        device=env.device,
    )


__all__ = [
    "HotbarRenderConfig",
    "make_hotbar_render_config",
    "build_hotbar_slots_kernel",
    "render_hotbar_kernel",
    "init_hotbar_slots",
    "load_hotbar_item_icons",
    "apply_globo_hotbar",
    "HOTBAR_NUM_SLOTS",
]
