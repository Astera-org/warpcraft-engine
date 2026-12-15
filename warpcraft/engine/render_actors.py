from __future__ import annotations

# Presentation actors have poses and a mesh, but no inventory, AI or collision
# state. They composite into owned camera frames using the same triangle and
# texture rules as the engine's animated mobs. Authoring a mesh happens once;
# callers update pose tensors on device between frames.
from dataclasses import dataclass

import numpy as np
import torch
import warp as wp

from .camera_views import CameraFrames
from .execution_stream import on_execution_stream
from .kernel_components import CameraBasis
from .mobs.render_kernels import _compute_mob_mesh_color, _test_mob_mesh_hit
from .render_kernels import DayNightLighting, compute_camera_ray_direction
from .runtime_policy import LightingMode


class RenderMesh:
    """Triangle corners [T,3,3], UVs [T,3,2], and one RGBA8 texture.

    Coordinates are Z-up with the model facing +Y; actor yaw uses the same
    clockwise convention as player yaw. Geometry and texture are owned copies.
    """

    def __init__(self, world, vertices: np.ndarray, uv: np.ndarray, texture: np.ndarray):
        vertices = np.asarray(vertices, dtype=np.float32)
        uv = np.asarray(uv, dtype=np.float32)
        texture = np.asarray(texture)
        if vertices.ndim != 3 or vertices.shape[1:] != (3, 3) or len(vertices) == 0:
            raise ValueError("render mesh vertices must be non-empty [T,3,3]")
        if uv.shape != (len(vertices), 3, 2) or not np.isfinite(vertices).all() or not np.isfinite(uv).all():
            raise ValueError("render mesh requires finite vertices and matching [T,3,2] UVs")
        if texture.ndim != 3 or texture.shape[2] != 4 or min(texture.shape[:2]) == 0 or texture.dtype != np.uint8:
            raise ValueError("render mesh texture must be non-empty RGBA uint8")
        self.vertices = torch.tensor(vertices, device=world.torch_device)
        self.uv = torch.tensor(uv, device=world.torch_device)
        self.texture = wp.Texture2D(data=np.array(texture, order="C", copy=True), filter_mode=0,
                                   address_mode=1, normalized_coords=True, device=world.device)
        self.triangle_count = len(vertices)
        self.center_z = float((vertices[..., 2].min() + vertices[..., 2].max()) * .5)
        radius = vertices.copy()
        radius[..., 2] -= self.center_z
        self.radius_squared = float(np.square(radius).sum(axis=-1).max()) * 1.05


@dataclass(frozen=True)
class RenderActors:
    mesh: RenderMesh
    position: torch.Tensor      # [A,3] global feet/model-origin coordinates
    yaw: torch.Tensor           # [A] radians, clockwise from +Y
    world_indices: torch.Tensor # [A] int64


@wp.struct
class ActorRenderInputs:
    position: wp.array(dtype=wp.vec3)
    yaw: wp.array(dtype=wp.float32)
    worlds: wp.array(dtype=wp.int64)
    view_worlds: wp.array(dtype=wp.int64)
    vertices: wp.array3d(dtype=wp.float32)
    uv: wp.array3d(dtype=wp.float32)
    texture: wp.Texture2D
    triangles: int
    radius_squared: float
    center_z: float


@wp.kernel(enable_backward=False)
def render_actors_kernel(actors: ActorRenderInputs, camera: CameraBasis,
                         lighting: DayNightLighting, mode: int, plane_w: float, plane_h: float,
                         rgba: wp.array4d(dtype=wp.uint8), depth: wp.array4d(dtype=wp.float32)):
    view, y, x = wp.tid()
    world = int(actors.view_worlds[view])
    ray = compute_camera_ray_direction(camera, view, y, x, rgba.shape[2], rgba.shape[1], plane_w, plane_h)
    eye = wp.vec3(camera.eye[view, 0], camera.eye[view, 1], camera.eye[view, 2])
    distance = depth[view, y, x, 0]
    for actor in range(actors.yaw.shape[0]):
        if actors.worlds[actor] != actors.view_worlds[view]:
            continue
        position = actors.position[actor]
        yaw = -actors.yaw[actor]
        hit = _test_mob_mesh_hit(eye[0], eye[1], eye[2], ray[0], ray[1], ray[2],
            position[0], position[1], position[2], yaw, distance, actors.triangles,
            actors.radius_squared, actors.center_z, actors.vertices, 0, 0)
        if hit[1] > 0.0 and hit[0] < distance:
            color = _compute_mob_mesh_color(actors.texture, 1, 0, int(hit[1]) - 1,
                actors.vertices, actors.uv, hit[2], hit[3], yaw, 0,
                lighting.brightness[world], lighting.ambient[world], lighting.tint_r[world],
                lighting.tint_g[world], lighting.tint_b[world], mode)
            rgba[view, y, x, 0] = wp.uint8(color[0] * 255.0)
            rgba[view, y, x, 1] = wp.uint8(color[1] * 255.0)
            rgba[view, y, x, 2] = wp.uint8(color[2] * 255.0)
            rgba[view, y, x, 3] = wp.uint8(255)
            distance = hit[0]
    depth[view, y, x, 0] = distance


@on_execution_stream
def render_actors(world, frames: CameraFrames, actors: RenderActors, *, lighting_mode: LightingMode = LightingMode.LIT) -> None:
    """Depth-test render-only mesh instances into owned frames, leaving simulation intact."""
    from .render_pipeline import get_day_night_lighting

    count = int(actors.yaw.numel())
    values = ((actors.position, (count, 3), torch.float32), (actors.yaw, (count,), torch.float32),
              (actors.world_indices, (count,), torch.int64))
    for value, shape, dtype in values:
        if value.device != world.torch_device or tuple(value.shape) != shape or value.dtype != dtype:
            raise ValueError("actor poses must be matching device float32 tensors with int64 world indices")
    if actors.mesh.vertices.device != world.torch_device:
        raise ValueError("render mesh belongs to a different device")
    if not bool(torch.isfinite(actors.position).all() & torch.isfinite(actors.yaw).all()
                & (actors.world_indices >= 0).all() & (actors.world_indices < world.num_worlds).all()):
        raise ValueError("actor poses must be finite with valid world indices")
    views = int(frames.world_indices.numel())
    frame_fields = ((frames.rgba, (views, world.render_height, world.render_width, 4), torch.uint8),
                    (frames.depth, (views, world.render_height, world.render_width, 1), torch.float32),
                    (frames.cameras.eye, (views, 3), torch.float32), (frames.cameras.yaw, (views,), torch.float32),
                    (frames.cameras.pitch, (views,), torch.float32), (frames.world_indices, (views,), torch.int64))
    if any(value.device != world.torch_device or tuple(value.shape) != shape or value.dtype != dtype
           for value, shape, dtype in frame_fields):
        raise ValueError("camera frames must match the runtime device and image dimensions")
    if not bool((frames.world_indices >= 0).all() & (frames.world_indices < world.num_worlds).all()
                & torch.isfinite(frames.cameras.eye).all() & torch.isfinite(frames.cameras.yaw).all()
                & torch.isfinite(frames.cameras.pitch).all()):
        raise ValueError("camera frames require finite cameras and valid world indices")
    if not count or not int(frames.world_indices.numel()):
        return
    yaw, pitch = frames.cameras.yaw, frames.cameras.pitch
    forward = torch.stack((torch.sin(yaw) * torch.cos(pitch), torch.cos(yaw) * torch.cos(pitch), torch.sin(pitch)), dim=1)
    right = torch.stack((torch.cos(yaw), -torch.sin(yaw), torch.zeros_like(yaw)), dim=1)
    up = torch.linalg.cross(forward, right)
    camera = CameraBasis()
    camera.eye = wp.from_torch(frames.cameras.eye.contiguous())
    camera.forward = wp.from_torch(forward.contiguous())
    camera.right = wp.from_torch(right.contiguous())
    camera.up = wp.from_torch(up.contiguous())
    inputs = ActorRenderInputs()
    inputs.position = wp.from_torch(actors.position.contiguous(), dtype=wp.vec3)
    inputs.yaw = wp.from_torch(actors.yaw.contiguous())
    inputs.worlds = wp.from_torch(actors.world_indices.contiguous())
    inputs.view_worlds = wp.from_torch(frames.world_indices.contiguous())
    inputs.vertices = wp.from_torch(actors.mesh.vertices)
    inputs.uv = wp.from_torch(actors.mesh.uv)
    inputs.texture = actors.mesh.texture
    inputs.triangles = actors.mesh.triangle_count
    inputs.radius_squared = actors.mesh.radius_squared
    inputs.center_z = actors.mesh.center_z
    wp.launch(render_actors_kernel, dim=frames.rgba.shape[:3], inputs=[inputs, camera,
        get_day_night_lighting(world), int(lighting_mode), world.camera_plane_w, world.camera_plane_h,
        wp.from_torch(frames.rgba), wp.from_torch(frames.depth)], device=world.device)
