from __future__ import annotations

# Build one camera basis per selected world before casting its pixel rays.
# Angle approximations shift every ray from that camera and can move grazing
# intersections outside the committed depth tolerance. Keep this small launch
# in a precise-math module so the pixel shader's compilation policy cannot
# change the camera geometry. Evaluate trigonometry in float64, then round into
# the float32 basis once: CPU and CUDA float32 sine can differ by one ULP even
# with fast math disabled, which is enough to perturb grazing intersections.
import warp as wp

from .kernel_components import CameraBasis, CameraInput

wp.set_module_options({"fast_math": False})


@wp.kernel
def build_camera_basis_kernel(
    world_indices: wp.array(dtype=wp.int32),
    camera_input: CameraInput,
    camera: CameraBasis,
    camera_eye_height: float,
    camera_forward_offset: float,
):
    world = int(world_indices[wp.tid()])
    if world < 0:
        return
    yaw = camera_input.yaw[world]
    pitch = camera_input.pitch[world]
    sin_yaw = float(wp.sin(wp.float64(yaw)))
    cos_yaw = float(wp.cos(wp.float64(yaw)))
    sin_pitch = float(wp.sin(wp.float64(pitch)))
    cos_pitch = float(wp.cos(wp.float64(pitch)))
    eye_x = camera_input.pos[world, 0]
    eye_y = camera_input.pos[world, 1]
    eye_z = camera_input.pos[world, 2] + camera_eye_height
    eye_x += sin_yaw * camera_forward_offset
    eye_y += cos_yaw * camera_forward_offset
    forward = wp.vec3(
        sin_yaw * cos_pitch,
        cos_yaw * cos_pitch,
        sin_pitch,
    )
    right = wp.vec3(cos_yaw, -sin_yaw, 0.0)
    # The `up` field holds the screen-down axis, (0, 0, -1) at a level pose:
    # image rows increase downward, and ray construction adds row * up.
    up = wp.cross(forward, right)
    camera.eye[world, 0] = eye_x
    camera.eye[world, 1] = eye_y
    camera.eye[world, 2] = eye_z
    camera.forward[world, 0] = forward[0]
    camera.forward[world, 1] = forward[1]
    camera.forward[world, 2] = forward[2]
    camera.right[world, 0] = right[0]
    camera.right[world, 1] = right[1]
    camera.right[world, 2] = right[2]
    camera.up[world, 0] = up[0]
    camera.up[world, 1] = up[1]
    camera.up[world, 2] = up[2]
