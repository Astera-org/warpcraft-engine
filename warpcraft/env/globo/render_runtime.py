from __future__ import annotations

# Globo presentation passes over the engine voxel frame.
# Pass order is explicit: mobs, vegetation, weather, items and HUD. Each
# function uses the live environment's render state. The presentation state
# owns the clean voxel frame used to redraw overlays without reraycasting.
from dataclasses import dataclass
import torch
import warp as wp
import os
from warpcraft.engine.execution_stream import on_execution_stream
from warpcraft.engine.world_selection import copy_world_rows, world_mask


_GLOBO_DISABLE_MOB_OVERLAY = bool(int(os.environ.get("GLOBO_DISABLE_MOB_OVERLAY", "0")))
_GLOBO_DISABLE_SUBMERGED_FLORA = bool(int(os.environ.get("GLOBO_DISABLE_SUBMERGED_FLORA", "0")))
_GLOBO_DISABLE_CLOUD_OVERLAY = bool(int(os.environ.get("GLOBO_DISABLE_CLOUD_OVERLAY", "0")))


@dataclass(frozen=True)
class GloboPresentationState:
    voxel_rgba: torch.Tensor
    voxel_depth: torch.Tensor

    @classmethod
    def allocate(cls, frame):
        return cls(torch.zeros_like(frame.rgba), torch.full_like(frame.depth, float("inf")))


def render_overlay(self, dirty_worlds) -> None:
    mask = world_mask(dirty_worlds, self.num_worlds)
    copy_world_rows(self.presentation.voxel_rgba, self.frame.rgba, mask)
    copy_world_rows(self.presentation.voxel_depth, self.frame.depth, mask)


def render_view_overlay(self, dirty_worlds) -> None:
    # Independent cameras draw the voxel scene without updating the player's
    # clean-frame cache or applying the player-only presentation passes.
    pass


@on_execution_stream
def render(self, *, force: bool = False) -> None:
    from warpcraft.engine.runtime_api import Environment
    Environment.render(self, force=force)
    self.frame.rgba.copy_(self.presentation.voxel_rgba)
    self.frame.depth.copy_(self.presentation.voxel_depth)
    # Explicit diagnostic gates disable these standalone presentation passes.
    # Defaults keep all passes enabled. These switches isolate pass costs and
    # change the image; normal correctness and performance comparisons keep
    # them unset. Submerged flora is drawn by its own pass over the frame:
    # the engine's fused window render draws it with a different water tint,
    # so Globo does not use it.
    if self._mob_render_count > 0 and not _GLOBO_DISABLE_MOB_OVERLAY:
        self._apply_mob_overlay()
    if self._submerged_flora_overlay_count > 0 and not _GLOBO_DISABLE_SUBMERGED_FLORA:
        self._apply_submerged_flora_overlay()
    # Weather selection remains on device. Inactive passes return in their
    # kernels; Python never reads back the current weather to choose launches.
    if not _GLOBO_DISABLE_CLOUD_OVERLAY:
        self._apply_weather_cloud_overlay()
    self._apply_weather_snow()
    self._apply_weather_rain()
    self._apply_weather_dust()
    self._apply_weather_lightning()
    from warpcraft.engine.crack_overlay_kernels import apply_crack_overlay
    from warpcraft.engine.item_render_kernels import apply_dropped_items_overlay
    apply_crack_overlay(self, self.block_breaking, self.crack_texture)
    apply_dropped_items_overlay(self, self._cached_camera, self._cached_frame, self._cached_step_count_wp)
    self._apply_weather_fog()
    from .hud_kernels import apply_globo_hotbar
    apply_globo_hotbar(self)


def _update_camera_submerged_mask(self) -> None:
    """Record whether each world's eye sits inside a drownable voxel."""
    from .weather_kernels import update_camera_submerged_mask_kernel
    wp.launch(
        update_camera_submerged_mask_kernel,
        dim=(self.num_worlds,),
        inputs=[
            self._cached_world_storage,
            self._cached_sliding,
            self._cached_geometry,
            self._cached_player_pos_wp,
            float(self.movement.eye_height),
            self._cached_materials.is_drownable,
            self._camera_submerged_mask_wp,
        ],
        device=self.device,
    )


def _apply_weather_cloud_overlay(self) -> None:
    from .weather_kernels import apply_cloud_overlay_kernel
    from warpcraft.engine.render_pipeline import get_day_night_lighting
    self._update_camera_submerged_mask()
    wp.launch(
        apply_cloud_overlay_kernel,
        dim=(self.num_worlds, self.render_height, self.render_width),
        inputs=[
            self._cached_camera,
            self._cached_frame,
            get_day_night_lighting(self),
            self._camera_submerged_mask_wp,
            self._cached_sliding,
            self.render_width, self.render_height,
            self.camera_plane_w, self.camera_plane_h,
            self.climate.tick.weather,
        ],
        device=self.device,
    )


def _apply_submerged_flora_overlay(self) -> None:
    from .submerged_flora_kernels import apply_submerged_flora_overlay_kernel
    from warpcraft.engine.render_pipeline import get_day_night_lighting
    from warpcraft.engine.grid_types import make_grid_shape, make_window_voxel_view

    submerged_window = make_window_voxel_view(
        voxels=self._submerged_flora_window_wp,
        sliding_enabled=self.bindings.sliding.sliding_enabled,
        ring_base_px=self.bindings.sliding.ring_base_px,
        ring_base_py=self.bindings.sliding.ring_base_py,
    )
    shape = make_grid_shape(self.window_x, self.window_y, self.window_z)

    wp.launch(
        apply_submerged_flora_overlay_kernel,
        dim=(self.num_worlds, self.render_height, self.render_width),
        inputs=[
            submerged_window,
            shape,
            self._cached_camera,
            self._cached_frame,
            get_day_night_lighting(self),
            self.bindings.materials.xcross_texture_atlas,
            self.bindings.materials.xcross_texture_index,
            self.bindings.materials.num_xcross_textures,
            self.bindings.materials.light_emission,
            self.bindings.materials.drawtype,
            self.bindings.materials.block_alpha,
            self.render_width,
            self.render_height,
            self.camera_plane_w,
            self.camera_plane_h,
            int(self.lighting_mode),
        ],
        device=self.device,
    )


def _apply_weather_fog(self) -> None:
    # Launch `apply_weather_fog_kernel` over every rendered pixel.
    # The kernel reads `frame.depth` (MISS_DEPTH for sky pixels) to
    # drive a linear fade toward `fog_color * brightness` — one
    # rule that fogs distant terrain AND paints the sky dome in a
    # single pass.  See `apply_weather_fog_kernel` in weather_kernels.py for the
    # per-pixel math.
    from .weather_kernels import apply_weather_fog_kernel
    from warpcraft.engine.render_pipeline import get_day_night_lighting
    wp.launch(
        apply_weather_fog_kernel,
        dim=(self.num_worlds, self.render_height, self.render_width),
        inputs=[
            self._cached_frame,
            get_day_night_lighting(self),
            self.climate.tick.weather,
        ],
        device=self.device,
    )


def _apply_weather_lightning(self) -> None:
    from .weather_kernels import apply_weather_lightning_kernel
    wp.launch(
        apply_weather_lightning_kernel,
        dim=(self.num_worlds, self.render_height, self.render_width),
        inputs=[
            self._cached_frame,
            self._lightning_flash_active_wp,
        ],
        device=self.device,
    )


def _apply_weather_snow(self) -> None:
    # Launch the generic `apply_weather_particles_kernel` with the
    # snowflake atlas, snow's fall speed, and the snow hash salt.
    # Particle atlases are generated or loaded once during construction.
    self._launch_weather_particles(
        atlas_wp=self._snowflake_atlas_wp,
        num_frames=3,
        particle_kind=0,
        fall_speed=self._SNOW_FALL_SPEED,
        hash_salt=self._SNOW_HASH_SALT,
    )


def _apply_weather_rain(self) -> None:
    # Same kernel as snow but with the raindrop atlas, ~5× faster
    # fall speed, and a distinct hash salt so the per-slot RNG
    # places drops in different XY positions than the snow pass
    # would for the same `(world, slot)` pair.
    self._launch_weather_particles(
        atlas_wp=self._raindrop_atlas_wp,
        num_frames=4,
        particle_kind=1,
        fall_speed=self._RAIN_FALL_SPEED,
        hash_salt=self._RAIN_HASH_SALT,
    )


def _apply_weather_dust(self) -> None:
    # Dust uses four fixed crops from its generated or overridden atlas
    # with a slow fall speed. Its distinct salt changes slot positions
    # relative to rain and snow; hash collisions are still possible.
    self._launch_weather_particles(
        atlas_wp=self._dust_atlas_wp,
        num_frames=4,
        particle_kind=2,
        fall_speed=self._DUST_FALL_SPEED,
        hash_salt=self._DUST_HASH_SALT,
    )


def _launch_weather_particles(
    self,
    *,
    atlas_wp,
    num_frames: int,
    particle_kind: int,
    fall_speed: float,
    hash_salt: int,
) -> None:
    # Weather changes select an uploaded atlas without touching the filesystem.
    from .weather_kernels import apply_weather_particles_kernel
    from warpcraft.engine.render_pipeline import get_day_night_lighting
    wp.launch(
        apply_weather_particles_kernel,
        dim=(self.num_worlds, self._max_weather_particles),
        inputs=[
            self._cached_camera,
            self._cached_frame,
            get_day_night_lighting(self),
            self._time_of_day_wp,
            atlas_wp,
            int(num_frames),
            self.render_width, self.render_height,
            self.camera_plane_w, self.camera_plane_h,
            float(self.config.day_length_seconds),
            self.climate.tick.weather,
            particle_kind,
            float(fall_speed),
            int(hash_salt),
        ],
        device=self.device,
    )


def _apply_mob_overlay(self) -> None:
    from warpcraft.engine.mobs.render_kernels import render_damage_vignette_kernel, render_mob_overlay

    render_mob_overlay(
        self, tiles=self._tile_bins, mob_storage=self._cached_mob_storage,
        camera=self._cached_camera, frame=self._cached_frame,
        world_mask=self.all_worlds_mask, mob_count=self._mob_render_count, mesh=self._mob_mesh,
    )

    wp.launch(
        render_damage_vignette_kernel,
        dim=(self.num_worlds, self.render_height, self.render_width),
        inputs=[
            self._cached_frame_rgba_wp, self._damage_flash_wp,
            self.render_width, self.render_height,
        ],
        device=self.device, block_dim=128,
    )


def initialize_presentation_art(self) -> None:
    from .hud_kernels import init_hotbar_slots, load_hotbar_item_icons, make_hotbar_render_config, HOTBAR_NUM_SLOTS
    self._hotbar_slots_wp = init_hotbar_slots(self.num_worlds, self.device)
    self._egg_icon_tex, self._egg_disabled_icon_tex, self._sleep_icon_tex = load_hotbar_item_icons(self.device)
    self._hotbar_render_config = make_hotbar_render_config(self.render_width, self.render_height, HOTBAR_NUM_SLOTS)
    self._selected_hotbar_slot = torch.zeros(self.num_worlds, dtype=torch.int32, device=self.torch_device)
    self._selected_hotbar_slot_wp = wp.from_torch(self._selected_hotbar_slot, dtype=wp.int32)

    # Fix all particle art at construction, including inactive weather.
    # Later weather transitions only select already-uploaded device views.
    from .weather_particles import load_snowflake_atlas, load_raindrop_atlas, load_dust_atlas
    from .weather_kernels import MAX_WEATHER_PARTICLES
    self._snowflake_atlas_wp = wp.from_numpy(load_snowflake_atlas(), dtype=wp.uint8, device=self.device)
    self._raindrop_atlas_wp = wp.from_numpy(load_raindrop_atlas(), dtype=wp.uint8, device=self.device)
    self._dust_atlas_wp = wp.from_numpy(load_dust_atlas(), dtype=wp.uint8, device=self.device)
    self._max_weather_particles = int(MAX_WEATHER_PARTICLES)
