from __future__ import annotations

from warpcraft.engine.execution_stream import on_execution_stream

# Reset-time reconstruction of source-backed worlds.
#
# Big picture:
#   A true episode reset is stronger than an ordinary page refill. It must wipe
#   sliding-window offsets, persistent edit bookkeeping, and placement
#   provenance, then rebuild the active world from the authoritative source.
#
# The state this file cares about:
#   sliding bookkeeping   = origin, ring bases, pending shifts
#   persistent edits      = overlay count/hash state
#   world storage         = live voxels and placed-mask tensors
#   terrain provider      = stored source or environment generator
#
# Lecture outline:
#   reset request
#         |
#         v
#   clear reset-side bookkeeping
#         |
#         v
#   rebuild active world from source backend

import torch


# Rebuild selected worlds through the environment's terrain provider.
@on_execution_stream
def fill_worlds_from_source(environment, world_indices: list[int]) -> None:
    if len(world_indices) == 0:
        return

    idx = torch.as_tensor(world_indices, dtype=torch.long, device=environment.torch_device)
    environment.terrain.fill_windows(environment, idx)


# Clear reset-side bookkeeping and then rebuild worlds from source.
#
# A pristine source-backed reset means more than copying voxels back in. The
# page ring, pending shifts, and persistent edit overlay all need to return to
# their initial meaning too.
#
# Batched tensor indexing avoids per-world GPU→CPU syncs. All assignments use
# a long index tensor to write all worlds in one fused operation per field.
@on_execution_stream
def prepare_source_backed_worlds_for_reset(environment, world_indices: list[int]) -> None:
    if len(world_indices) == 0:
        return

    idx = torch.as_tensor(world_indices, dtype=torch.long, device=environment.torch_device)

    environment.sliding.window_origin_x[idx] = environment.initial_window_origin_x
    environment.sliding.window_origin_y[idx] = environment.initial_window_origin_y
    environment.sliding.ring_base_px[idx] = 0
    environment.sliding.ring_base_py[idx] = 0
    environment.sliding.pending_shift_dx_page[idx] = 0
    environment.sliding.pending_shift_dy_page[idx] = 0
    environment.world.edit_count[idx] = 0
    if environment.world.edit_hash_slot.shape[1] > 0:
        environment.world.edit_hash_slot[idx] = -1

    environment.terrain.fill_windows(environment, idx)
    environment.world.placed_mask[idx] = 0



# Copy selected windows in parallel, with origins and selection kept on device.
def _fill_worlds_from_dense_source(environment, world_indices) -> None:
    import warp as wp

    from .refill_kernels import refill_full_windows_kernel
    from .runtime_api import (
        build_runtime_sliding_component,
        build_runtime_world_geometry_component,
        build_runtime_world_storage_component,
    )

    idx = torch.as_tensor(world_indices, dtype=torch.int32, device=environment.torch_device)
    if idx.numel() == 0:
        return
    wp.launch(
        refill_full_windows_kernel,
        dim=(int(idx.numel()), environment.window_x, environment.window_y, environment.window_z),
        inputs=[wp.from_torch(idx, dtype=wp.int32),
                build_runtime_world_storage_component(environment),
                build_runtime_sliding_component(environment),
                build_runtime_world_geometry_component(environment)],
        device=environment.device,
    )
