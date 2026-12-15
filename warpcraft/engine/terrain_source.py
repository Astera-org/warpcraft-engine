from __future__ import annotations

# Terrain reconstruction has two concrete implementations: copy the stored
# source, or ask the environment's procedural generator. Reset/recenter and
# page refill use the same provider, so lighting cannot disable terrain work.
from dataclasses import dataclass
from typing import Callable, ClassVar, TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    import warp as wp

    from .kernel_components import SlidingWindowState, WorldLayout, WorldStorage


@dataclass(frozen=True)
class WindowRefillInputs:
    axis: int
    world_indices: torch.Tensor
    world_indices_wp: wp.array
    storage: WorldStorage
    sliding: SlidingWindowState
    geometry: WorldLayout


@dataclass
class DenseSourceTerrain:
    refill_indices: wp.array
    refill_count: wp.array
    max_refill_threads: int
    is_generated: ClassVar[bool] = False

    @classmethod
    def allocate(cls, environment):
        import warp as wp
        device = wp.get_device(environment.device)
        # Four blocks per SM provide enough independent work without scaling
        # the empty launch grid with the environment's world capacity.
        threads = (device.sm_count * 4 * 128 if device.is_cuda else
                   environment.num_worlds * environment.window_x * environment.window_y * environment.window_z)
        return cls(wp.empty(environment.num_worlds, dtype=wp.int32, device=device),
                   wp.zeros(1, dtype=wp.int32, device=device), threads)

    def fill_windows(self, environment, world_indices) -> None:
        from .reset_pipeline import _fill_worlds_from_dense_source

        _fill_worlds_from_dense_source(environment, world_indices)

    def refill_slabs(self, environment, request: WindowRefillInputs) -> None:
        import warp as wp
        from .refill_kernels import refill_shifted_worlds_kernel
        from .selected_cells import compact_selected_worlds_kernel
        from .window_refill import _refill_launch_dim

        self.refill_count.zero_()
        wp.launch(compact_selected_worlds_kernel, dim=request.world_indices.numel(),
                  inputs=[request.world_indices_wp, self.refill_indices, self.refill_count],
                  device=environment.device)
        launch_shape = _refill_launch_dim(environment, request.world_indices.numel(), axis=request.axis)
        threads = min(self.max_refill_threads, launch_shape[0]*launch_shape[1]*launch_shape[2]*launch_shape[3])
        wp.launch(
            refill_shifted_worlds_kernel,
            dim=threads,
            inputs=[self.refill_indices, self.refill_count, request.storage,
                    request.sliding, request.geometry, threads, request.axis],
            device=environment.device,
            block_dim=128,
        )
        environment.after_window_refill(request)


@dataclass(frozen=True)
class GeneratedTerrain:
    generate_windows: Callable[[torch.Tensor], None]
    is_generated: ClassVar[bool] = True

    def fill_windows(self, environment, world_indices) -> None:
        self.generate_windows(world_indices)

    def refill_slabs(self, environment, request: WindowRefillInputs) -> None:
        environment.after_window_refill(request)
