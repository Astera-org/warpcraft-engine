from __future__ import annotations

from warpcraft.engine.constants import BLOCK_DIRT
from warpcraft.engine.contracts import ActionChannel
from warpcraft.env.globo import GloboConfig, GloboInventoryAction, create_globo
from warpcraft.env.globo.hud_kernels import HOTBAR_NUM_SLOTS, make_hotbar_render_config
from warpcraft.utils.action_tensor_contract import clear_actions

# Resolution for pixel-level HUD tests.  Must be large enough that
# slot_size = 40 * _W // 512 ≥ 20 so digit_scale ≥ 1 and the 3×5 glyph
# fits inside the slot interior.
_RENDER_W = 256
_RENDER_H = 256


def _small_globo(*, render_width: int = 32, render_height: int = 32):
    return create_globo(
        config=GloboConfig(
            world_seed=0,
            world_size=(64, 64, 64),
            world_shape=(64, 64, 64),
            weather_dynamic=False,
        ),
        num_worlds=1,
        auto_reset=False,
        exec_mode=0,
        render_width=render_width,
        render_height=render_height,
    )


def _slot_interior(render_w: int, render_h: int, slot_idx: int) -> tuple[int, int, int, int]:
    """Return (x0, x1, y0, y1) pixel bounds of a hotbar slot's interior
    (border stripped) at the given render size.  Mirrors the geometry
    from render_hotbar_kernel so the test stays consistent with the kernel."""
    slot_size  = 40 * render_w // 512
    border     = max(1, 2 * render_w // 512)
    gap        = max(1, 4 * render_w // 512)
    margin_bot = max(2, 6 * render_w // 512)
    total_w    = 4 * slot_size + 3 * gap
    bar_x0     = (render_w - total_w) // 2
    bar_y0     = render_h - slot_size - margin_bot
    x0 = bar_x0 + slot_idx * (slot_size + gap) + border
    x1 = bar_x0 + slot_idx * (slot_size + gap) + slot_size - border
    y0 = bar_y0 + border
    y1 = bar_y0 + slot_size - border
    return x0, x1, y0, y1


# ---------------------------------------------------------------------------
# Selected hotbar slot tracking
# ---------------------------------------------------------------------------

def test_hotbar_selected_slot_defaults_to_zero():
    """After env creation the active hotbar slot is index 0 (first loot slot),
    not the egg slot that was previously the default."""
    env = _small_globo()
    try:
        assert int(env._selected_hotbar_slot[0].item()) == 0
    finally:
        env.close()


def test_hotbar_slot_selection_actions_update_index():
    """Each SELECT_* inventory action routes _selected_hotbar_slot to the
    correct slot index after the step kernel runs."""
    env = _small_globo()
    try:
        cases = [
            (GloboInventoryAction.SELECT_EGG,         2),
            (GloboInventoryAction.SELECT_SLEEP,        3),
            (GloboInventoryAction.SELECT_LOOT_SLOT_0,  0),
            (GloboInventoryAction.SELECT_LOOT_SLOT_1,  1),
        ]
        for action, expected_idx in cases:
            clear_actions(env.episode.action)
            env.episode.action[0, int(ActionChannel.CRAFT)] = int(action)
            env.step()
            got = int(env._selected_hotbar_slot[0].item())
            assert got == expected_idx, (
                f"{action.name}: expected slot index {expected_idx}, got {got}"
            )
    finally:
        env.close()


def test_hotbar_slot_index_resets_to_zero_on_episode_reset():
    """Episode reset returns _selected_hotbar_slot to 0 regardless of what
    was selected before the reset."""
    env = _small_globo()
    try:
        clear_actions(env.episode.action)
        env.episode.action[0, int(ActionChannel.CRAFT)] = int(GloboInventoryAction.SELECT_SLEEP)
        env.step()
        assert int(env._selected_hotbar_slot[0].item()) == 3

        env.episode.reset[0] = 1
        env.reset_pending_worlds()
        assert int(env._selected_hotbar_slot[0].item()) == 0
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Stack count overlay — pixel tests
# ---------------------------------------------------------------------------

def test_hotbar_count_overlay_renders_white_pixels_for_stack():
    """With inventory count > 1 the rendered frame gains white count-digit pixels
    in the slot interior that are absent when count == 1.

    The slot background is a 60 % black blend, so pure white (255,255,255)
    in the interior can only come from the count overlay, not from the
    world behind the bar.
    """
    env = _small_globo(render_width=_RENDER_W, render_height=_RENDER_H)
    try:
        # Baseline: single item — count overlay must not render.
        env._loot_block_id[0, 0] = BLOCK_DIRT
        env._loot_count[0, 0] = 1
        clear_actions(env.episode.action)
        env.step()
        env.render()

        x0, x1, y0, y1 = _slot_interior(_RENDER_W, _RENDER_H, slot_idx=0)
        baseline = env.frame.rgba[0, y0:y1, x0:x1, :3].clone()

        # Count = 5: overlay should paint white digit pixels into the slot.
        env._loot_count[0, 0] = 5
        env.render(force=True)
        with_count = env.frame.rgba[0, y0:y1, x0:x1, :3]

        baseline_white   = (baseline[:, :, 0] == 255) & (baseline[:, :, 1] == 255) & (baseline[:, :, 2] == 255)
        with_count_white = (with_count[:, :, 0] == 255) & (with_count[:, :, 1] == 255) & (with_count[:, :, 2] == 255)
        new_white = with_count_white & ~baseline_white

        assert new_white.any(), (
            "No new white pixels appeared in slot 0 interior when inventory count went "
            "from 1 to 5 — count overlay may not be rendering"
        )
    finally:
        env.close()


def test_hotbar_egg_count_uses_ceil_not_floor():
    """Egg available count is ceil((hunger-min)/cost), matching the web viewer.

    At (hunger-min) = 4.5 * cost the floor formula gives 4 and the ceil
    formula gives 5.  When the result is ≥ 2 the count overlay must render
    white digit pixels on the egg slot; if the old floor formula were used,
    the count would be 4 here instead of 5 — but both ≥ 2, so this test
    would still pass.  The critical case is (hunger-min) = 0.5 * cost:
    floor = 0 (overlay suppressed), ceil = 1 (still no overlay since
    count=1 is the threshold).  Use 1.5*cost: floor = 1 (no overlay),
    ceil = 2 (overlay renders) — that directly catches the off-by-one.
    """
    env = _small_globo(render_width=_RENDER_W, render_height=_RENDER_H)
    try:
        cfg = env.config
        clear_actions(env.episode.action)
        env.step()

        x0, x1, y0, y1 = _slot_interior(_RENDER_W, _RENDER_H, slot_idx=2)  # egg slot = index 2

        # Baseline: barely 1 egg available (count=1) — no overlay.
        env.player.hunger[0] = float(cfg.egg_hunger_min) + 0.1 * float(cfg.egg_hunger_cost)
        env.player.energy[0] = float(cfg.egg_energy_min) + 10.0 * float(cfg.egg_energy_cost)
        env.render(force=True)
        baseline = env.frame.rgba[0, y0:y1, x0:x1, :3].clone()

        # (hunger-min) = 1.5 * cost → floor = 1 (no overlay), ceil = 2 (overlay).
        env.player.hunger[0] = float(cfg.egg_hunger_min) + 1.5 * float(cfg.egg_hunger_cost)
        env.render(force=True)
        with_count = env.frame.rgba[0, y0:y1, x0:x1, :3]

        baseline_white   = (baseline[:, :, 0] == 255) & (baseline[:, :, 1] == 255) & (baseline[:, :, 2] == 255)
        with_count_white = (with_count[:, :, 0] == 255) & (with_count[:, :, 1] == 255) & (with_count[:, :, 2] == 255)
        new_white = with_count_white & ~baseline_white

        assert new_white.any(), (
            "No new white digit pixels on egg slot when available count should be 2 "
            "(hunger-min = 1.5*cost, ceil=2 but floor=1) — "
            "egg_available may be using floor instead of ceil"
        )
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Small-resolution mode (32×32) — CNN-readable pixel encoding
# ---------------------------------------------------------------------------

def _slot_tl(cfg, slot_idx: int) -> tuple[int, int]:
    """Top-left pixel of a hotbar slot."""
    return cfg.bar_x0 + slot_idx * cfg.stride, cfg.bar_y0


def _slot_br(cfg, slot_idx: int) -> tuple[int, int]:
    """Bottom-right pixel of a hotbar slot (count-encoding pixel)."""
    return cfg.bar_x0 + slot_idx * cfg.stride + cfg.slot_size - 1, cfg.bar_y1 - 1


def test_hotbar_small_resolution_selected_slot_single_red_pixel():
    """At 32×32 the selected slot is marked by a single red pixel at its
    top-left corner.  Non-selected slots must not have that red pixel.
    Switching the active slot must move the indicator."""
    env = _small_globo(render_width=32, render_height=32)
    try:
        cfg = make_hotbar_render_config(32, 32, HOTBAR_NUM_SLOTS)
        assert cfg.small_mode == 1, "32×32 should activate small_mode"

        # Give the first loot slot something to display.
        env._loot_block_id[0, 0] = BLOCK_DIRT
        env._loot_count[0, 0] = 3
        clear_actions(env.episode.action)
        env.step()
        env.render()

        rgba = env.frame.rgba[0].cpu()

        def is_red(x: int, y: int) -> bool:
            r, g, b = rgba[y, x, 0].item(), rgba[y, x, 1].item(), rgba[y, x, 2].item()
            return r == 223 and g == 0 and b == 0

        # Default selected slot is 0.
        x0, y0 = _slot_tl(cfg, 0)
        assert is_red(x0, y0), "top-left of slot 0 should be red when it is selected"

        for other in range(1, HOTBAR_NUM_SLOTS):
            xo, yo = _slot_tl(cfg, other)
            assert not is_red(xo, yo), f"top-left of slot {other} should not be red (not selected)"

        # Switch active slot to the egg slot (index 2).
        env.episode.action[0, int(ActionChannel.CRAFT)] = int(GloboInventoryAction.SELECT_EGG)
        env.step()
        env.render()
        rgba = env.frame.rgba[0].cpu()

        x2, y2 = _slot_tl(cfg, 2)
        assert is_red(x2, y2), "top-left of slot 2 should be red after selecting egg slot"
        assert not is_red(x0, y0), "top-left of slot 0 should no longer be red"
    finally:
        env.close()


def test_hotbar_small_resolution_count_pixel_encodes_inventory():
    """At 32×32 the bottom-right pixel of each non-empty non-sleep slot
    carries (R=count, G=255, B=0).  The test verifies the encoding for
    several counts and confirms the green base channel is always 255."""
    env = _small_globo(render_width=32, render_height=32)
    try:
        cfg = make_hotbar_render_config(32, 32, HOTBAR_NUM_SLOTS)

        env._loot_block_id[0, 0] = BLOCK_DIRT
        for count in (1, 5, 42):
            env._loot_count[0, 0] = count
            clear_actions(env.episode.action)
            env.step()
            env.render()

            rgba = env.frame.rgba[0].cpu()
            bx, by = _slot_br(cfg, 0)
            r = rgba[by, bx, 0].item()
            g = rgba[by, bx, 1].item()
            b = rgba[by, bx, 2].item()

            assert g == 255, f"count={count}: G channel of count pixel must be 255, got {g}"
            assert b == 0,   f"count={count}: B channel of count pixel must be 0, got {b}"
            assert r == count, (
                f"count={count}: R channel of count pixel should equal count, got {r}"
            )
    finally:
        env.close()


def test_hotbar_small_resolution_sleep_slot_has_no_count_pixel():
    """The sleep slot (index 3) never gets a count-encoding pixel
    because sleep is not a stackable item."""
    env = _small_globo(render_width=32, render_height=32)
    try:
        cfg = make_hotbar_render_config(32, 32, HOTBAR_NUM_SLOTS)
        clear_actions(env.episode.action)
        env.step()
        env.render()

        rgba = env.frame.rgba[0].cpu()
        bx, by = _slot_br(cfg, 3)  # sleep slot is always index 3
        g = rgba[by, bx, 1].item()

        assert g != 255, (
            f"sleep slot bottom-right pixel has G=255 — count-encoding pixel "
            f"should not be written for the sleep slot"
        )
    finally:
        env.close()


def test_hotbar_count_pixel_survives_drawn_digits():
    """Above small mode the slot also draws its count as digits with a dark
    shadow. The bottom-right count pixel must still read (R=count, G=255,
    B=0) for every count; the shadow used to paint over it for some digits."""
    env = _small_globo(render_width=_RENDER_W, render_height=_RENDER_H)
    try:
        cfg = make_hotbar_render_config(_RENDER_W, _RENDER_H, HOTBAR_NUM_SLOTS)
        assert cfg.small_mode == 0
        env._loot_block_id[0, 0] = BLOCK_DIRT
        bx, by = _slot_br(cfg, 0)
        wrong = []
        for count in range(2, 100):
            env._loot_count[0, 0] = count
            env.render(force=True)
            pixel = tuple(int(v) for v in env.frame.rgba[0, by, bx, :3].cpu())
            if pixel != (count, 255, 0):
                wrong.append((count, pixel))
        assert not wrong, wrong[:5]
    finally:
        env.close()
