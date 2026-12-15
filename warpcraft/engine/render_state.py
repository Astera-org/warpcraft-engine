# Own render storage and expose shared views for camera, lighting and frames.
# These records follow the environment's CPU or CUDA execution device.

from __future__ import annotations

from dataclasses import dataclass

import torch
import warp as wp


@dataclass(frozen=True)
class ViewCameraState:
    # Pose table for `render_views`: one camera per world, window-local, read
    # through the same CameraInput packet the player camera uses.
    pos: torch.Tensor       # [N, 3] float32 eye position (no eye-height offset)
    yaw: torch.Tensor       # [N] float32
    pitch: torch.Tensor     # [N] float32

    @classmethod
    def allocate(cls, *, num_worlds: int, device: torch.device) -> "ViewCameraState":
        return cls(
            pos=torch.zeros((num_worlds, 3), dtype=torch.float32, device=device),
            yaw=torch.zeros((num_worlds,), dtype=torch.float32, device=device),
            pitch=torch.zeros((num_worlds,), dtype=torch.float32, device=device),
        )

    def to_warp(self):
        return dict(
            pos=wp.from_torch(self.pos, dtype=wp.float32),
            yaw=wp.from_torch(self.yaw, dtype=wp.float32),
            pitch=wp.from_torch(self.pitch, dtype=wp.float32),
        )


@dataclass(frozen=True)
class CameraState:
    eye: torch.Tensor       # [N, 3] float32
    forward: torch.Tensor   # [N, 3] float32
    right: torch.Tensor     # [N, 3] float32
    up: torch.Tensor        # [N, 3] float32, screen-down axis: cross(forward, right)

    @classmethod
    def allocate(cls, *, num_worlds: int, device: torch.device) -> "CameraState":
        return cls(
            eye=torch.zeros((num_worlds, 3), dtype=torch.float32, device=device),
            forward=torch.tensor([[0., 1., 0.]], dtype=torch.float32, device=device).expand(num_worlds, 3).clone(),
            right=torch.tensor([[1., 0., 0.]], dtype=torch.float32, device=device).expand(num_worlds, 3).clone(),
            up=torch.tensor([[0., 0., -1.]], dtype=torch.float32, device=device).expand(num_worlds, 3).clone(),
        )

    def to_warp(self):
        return dict(
            eye=wp.from_torch(self.eye, dtype=wp.float32),
            forward=wp.from_torch(self.forward, dtype=wp.float32),
            right=wp.from_torch(self.right, dtype=wp.float32),
            up=wp.from_torch(self.up, dtype=wp.float32),
        )


@dataclass(frozen=True)
class RenderMaterialState:
    texture_atlas: wp.Texture2D         # device texture atlas for cube faces
    face_texture_index: torch.Tensor    # [B, 6] int32 — which atlas slot per block face
    num_textures: int                   # CPU int — count of textures in atlas
    drawtype: torch.Tensor              # [B] uint8 — CUBE / XCROSS / TRANSPARENT / NODEBOX
    xcross_texture_atlas: wp.Texture2D  # device texture atlas for cross-shaped blocks
    xcross_texture_index: torch.Tensor  # [B] int32 — which xcross atlas slot per block
    num_xcross_textures: int            # CPU int
    aabb_min: torch.Tensor              # [B, 3] float32 — cell-local lower corner for DRAWTYPE_NODEBOX blocks
    aabb_max: torch.Tensor              # [B, 3] float32 — cell-local upper corner for DRAWTYPE_NODEBOX blocks
    collision_solid: torch.Tensor       # [B] uint8 — 1 = blocks movement
    pushable: torch.Tensor              # [B] uint8 — 1 = player can push
    gravity_affected: torch.Tensor      # [B] uint8 — 1 = falls when unsupported
    light_emission: torch.Tensor        # [B] uint8 — light level emitted (0-15)
    block_alpha: torch.Tensor           # [B] float32 — per-block opacity (0.0-1.0, 1.0=opaque)
    is_drownable: torch.Tensor          # [B] uint8 — 1 = liquid that causes drowning/swimming
    liquid_drag: torch.Tensor           # [B] float32 — Luanti `liquid_viscosity` port (1/sec); 0 = not a liquid for vertical physics
    replaceable: torch.Tensor           # [B] uint8 — 1 = block placement replaces this cell instead of being deflected adjacent
    damage_per_second: torch.Tensor     # [B] uint8 — Luanti `damage_per_second`; HP/sec the engine bleeds while the player AABB overlaps this block
    climbable: torch.Tensor             # [B] uint8 — Luanti `climbable`; 1 = player can climb vertically through this block like a ladder
    food_for_grazing: torch.Tensor      # [B] uint8 — 1 = herbivore can eat this cell.  Ports Luanti `group:spreading`/`group:flora` membership
    floor_attached: torch.Tensor        # [B] uint8 — Luanti `attached_node=1`; enforced only by Globo's break path
    flammable_level: torch.Tensor       # [B] uint8 — Luanti `groups.flammable` (0-100); used by the fire-spread kernel
    drop_item_id: torch.Tensor          # [B] uint8 — block/item ID that drops when this block is broken; 0 = nothing drops
    mine_level: torch.Tensor            # [B] uint8 — 0 = indestructible, 1 = hand-breakable, 2+ = tool tiers
    loot_stack_max: torch.Tensor        # [B] uint8 — max items of this block per loot slot; 0 = not a loot item
    break_ticks_needed: torch.Tensor    # [B] uint8 — ticks of continuous BREAK_BLOCK to break; 0 = instant
    spawn_passable: torch.Tensor        # [B] uint8 — 1 = top-down spawn search passes through this block (leaves, canopies, plantlike flora)

    def to_warp(self):
        return dict(
            texture_atlas=self.texture_atlas,
            face_texture_index=wp.from_torch(self.face_texture_index, dtype=wp.int32),
            num_textures=self.num_textures,
            drawtype=wp.from_torch(self.drawtype, dtype=wp.uint8),
            xcross_texture_atlas=self.xcross_texture_atlas,
            xcross_texture_index=wp.from_torch(self.xcross_texture_index, dtype=wp.int32),
            num_xcross_textures=self.num_xcross_textures,
            aabb_min=wp.from_torch(self.aabb_min, dtype=wp.float32),
            aabb_max=wp.from_torch(self.aabb_max, dtype=wp.float32),
            collision_solid=wp.from_torch(self.collision_solid, dtype=wp.uint8),
            pushable=wp.from_torch(self.pushable, dtype=wp.uint8),
            gravity_affected=wp.from_torch(self.gravity_affected, dtype=wp.uint8),
            light_emission=wp.from_torch(self.light_emission, dtype=wp.uint8),
            block_alpha=wp.from_torch(self.block_alpha, dtype=wp.float32),
            is_drownable=wp.from_torch(self.is_drownable, dtype=wp.uint8),
            liquid_drag=wp.from_torch(self.liquid_drag, dtype=wp.float32),
            replaceable=wp.from_torch(self.replaceable, dtype=wp.uint8),
            damage_per_second=wp.from_torch(self.damage_per_second, dtype=wp.uint8),
            climbable=wp.from_torch(self.climbable, dtype=wp.uint8),
            food_for_grazing=wp.from_torch(self.food_for_grazing, dtype=wp.uint8),
            floor_attached=wp.from_torch(self.floor_attached, dtype=wp.uint8),
            flammable_level=wp.from_torch(self.flammable_level, dtype=wp.uint8),
            drop_item_id=wp.from_torch(self.drop_item_id, dtype=wp.uint8),
            mine_level=wp.from_torch(self.mine_level, dtype=wp.uint8),
            loot_stack_max=wp.from_torch(self.loot_stack_max, dtype=wp.uint8),
            break_ticks_needed=wp.from_torch(self.break_ticks_needed, dtype=wp.uint8),
            spawn_passable=wp.from_torch(self.spawn_passable, dtype=wp.uint8),
        )


@dataclass(frozen=True)
class FrameState:
    rgba: torch.Tensor              # [N, H, W, 4] uint8
    depth: torch.Tensor             # [N, H, W, 1] float32
    hit_block: torch.Tensor         # [N, H, W, 4] int32 — block id + voxel xyz
    hit_face: torch.Tensor          # [N, H, W, 1] int32 — optional hit face sidecar
    exit_distance: torch.Tensor     # [N, H, W, 1] float32 — deferred-shape retry scratch, valid only while depth holds sentinel
    deferred_shape_world: torch.Tensor      # [N] int32 — 1 if the main pass wrote any deferred-shape sentinel in this frame
    front_transparent_block: torch.Tensor   # [N, H, W] uint8 — first transparent block hit by the primary ray (0 if none)

    @classmethod
    def allocate(
        cls,
        *,
        num_worlds: int,
        render_height: int,
        render_width: int,
        device: torch.device,
        include_hit_face: bool = False,
        include_front_transparent: bool = False,
    ) -> "FrameState":
        hit_face_shape = (
            (num_worlds, render_height, render_width, 1)
            if include_hit_face
            else (1, 1, 1, 1)
        )
        front_transparent_shape = (
            (num_worlds, render_height, render_width)
            if include_front_transparent
            else (0, 0, 0)
        )
        return cls(
            rgba=torch.zeros((num_worlds, render_height, render_width, 4), dtype=torch.uint8, device=device),
            depth=torch.full((num_worlds, render_height, render_width, 1), float("inf"), dtype=torch.float32, device=device),
            hit_block=torch.zeros((num_worlds, render_height, render_width, 4), dtype=torch.int32, device=device),
            hit_face=torch.zeros(hit_face_shape, dtype=torch.int32, device=device),
            exit_distance=torch.full((num_worlds, render_height, render_width, 1), float("inf"), dtype=torch.float32, device=device),
            deferred_shape_world=torch.zeros((num_worlds,), dtype=torch.int32, device=device),
            front_transparent_block=torch.zeros(front_transparent_shape, dtype=torch.uint8, device=device),
        )

    def to_warp(self):
        return dict(
            rgba=wp.from_torch(self.rgba, dtype=wp.uint8),
            depth=wp.from_torch(self.depth, dtype=wp.float32),
            hit_block=wp.from_torch(self.hit_block, dtype=wp.int32),
            hit_face=wp.from_torch(self.hit_face, dtype=wp.int32),
            exit_distance=wp.from_torch(self.exit_distance, dtype=wp.float32),
            deferred_shape_world=wp.from_torch(self.deferred_shape_world, dtype=wp.int32),
            front_transparent_block=wp.from_torch(self.front_transparent_block, dtype=wp.uint8),
        )
