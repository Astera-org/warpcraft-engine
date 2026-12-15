from __future__ import annotations

# A voxel pass needs parallel cell work even when only a few worlds changed.
# Compact IDs and a device-owned count let a bounded grid visit those cells
# without scheduling every sentinel-padded world slab. Keep cell arithmetic
# 64-bit: 4,096 windows at 64 x 64 x 256 contain 2^32 cells.
from dataclasses import dataclass
import math

import warp as wp


@wp.kernel
def compact_selected_worlds_kernel(indices: wp.array(dtype=wp.int32),
                                  selected: wp.array(dtype=wp.int32),
                                  count: wp.array(dtype=wp.int32)):
    world = indices[wp.tid()]
    if world >= 0:
        slot = wp.atomic_add(count, 0, 1)
        selected[slot] = world


@wp.struct
class SelectedCellWork:
    worlds: wp.array(dtype=wp.int32)
    count: wp.array(dtype=wp.int32)
    shape: wp.vec3i
    stride: int


@wp.func
def selected_cell_count(work: SelectedCellWork) -> wp.int64:
    return wp.int64(work.count[0]) * wp.int64(work.shape[0]) * wp.int64(work.shape[1]) * wp.int64(work.shape[2])


@wp.func
def selected_cell(work: SelectedCellWork, index: wp.int64) -> wp.vec4i:
    z = int(index % wp.int64(work.shape[2]))
    xy = index // wp.int64(work.shape[2])
    y = int(xy % wp.int64(work.shape[1]))
    xw = xy // wp.int64(work.shape[1])
    x = int(xw % wp.int64(work.shape[0]))
    world = work.worlds[int(xw // wp.int64(work.shape[0]))]
    return wp.vec4i(world, x, y, z)


@dataclass
class SelectedWorldCells:
    worlds: wp.array
    count: wp.array
    max_threads: int

    @classmethod
    def allocate(cls, capacity: int, device):
        device = wp.get_device(str(device))
        # The CPU grid scales with world capacity; CUDA launches enough blocks
        # per SM to keep Hopper/Ampere SMs saturated and load-balanced across
        # variable-work columns.
        threads = device.sm_count * 32 * 128 if device.is_cuda else capacity
        return cls(wp.empty(capacity,dtype=wp.int32,device=device),
                   wp.zeros(1,dtype=wp.int32,device=device),threads)

    def select(self, indices: wp.array) -> None:
        self.count.zero_()
        wp.launch(compact_selected_worlds_kernel,dim=indices.shape[0],
                  inputs=[indices,self.worlds,self.count],device=self.worlds.device)

    def packet(self, shape: tuple[int,int,int]) -> SelectedCellWork:
        work = SelectedCellWork()
        work.worlds,work.count = self.worlds,self.count
        work.shape = wp.vec3i(*shape)
        work.stride = min(self.max_threads,self.worlds.shape[0]*math.prod(shape))
        return work

    def launch(self, kernel, shape: tuple[int,int,int], inputs: list) -> None:
        work = self.packet(shape)
        wp.launch(kernel,dim=work.stride,inputs=[work,*inputs],
                  device=self.worlds.device,block_dim=128)
