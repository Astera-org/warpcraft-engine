from __future__ import annotations

# A live work list has fixed capacity: each slot contains a selected world ID
# or the inactive sentinel -1. Chunked lists can hold IDs beyond their slot
# numbers. Kernels reject the sentinel before reading world storage. This
# keeps selection and launch decisions on device while preserving stable world
# order and permitting empty batches without dynamic-size tensor compaction.
from dataclasses import dataclass

import torch
import warp as wp
from .kernel_components import EpisodeState, make_episode_state


@wp.kernel
def select_worlds_kernel(mask: wp.array(dtype=wp.bool),
                         indices: wp.array(dtype=wp.int32),
                         any_selected: wp.array(dtype=wp.int32)):
    world = wp.tid()
    indices[world] = -1
    if mask[world]:
        indices[world] = world
        wp.atomic_max(any_selected, 0, 1)


@wp.kernel
def select_pending_resets_kernel(episode: EpisodeState, auto_reset: int,
                                mask: wp.array(dtype=wp.bool), indices: wp.array(dtype=wp.int32),
                                any_selected: wp.array(dtype=wp.int32)):
    world = wp.tid()
    selected = episode.reset[world] != 0 or (auto_reset != 0 and episode.done[world] != 0)
    mask[world] = selected
    indices[world] = -1
    if selected:
        indices[world] = world
        wp.atomic_max(any_selected,0,1)


@wp.kernel
def select_world_batch_kernel(source: wp.array(dtype=wp.int32), start: int,
                              mask: wp.array(dtype=wp.bool), indices: wp.array(dtype=wp.int32),
                              any_selected: wp.array(dtype=wp.int32)):
    slot = wp.tid()
    world = int(-1)
    if start + slot < source.shape[0]:
        world = source[start + slot]
    indices[slot] = world
    mask[slot] = world >= 0
    if world >= 0:
        wp.atomic_max(any_selected,0,1)


@wp.kernel
def advance_reset_epoch_kernel(any_selected: wp.array(dtype=wp.int32),
                               epoch: wp.array(dtype=wp.int32)):
    if any_selected[0] != 0:
        epoch[0] = wp.int32(wp.uint32(epoch[0]) + wp.uint32(1))


@wp.kernel
def advance_spawn_reset_seed_kernel(epoch: wp.array(dtype=wp.int32),
                                    seed: wp.array(dtype=wp.int32), base_seed: int):
    epoch[0] = wp.int32(wp.uint32(epoch[0]) + wp.uint32(1))
    seed[0] = wp.int32((wp.uint32(base_seed) * wp.uint32(2654435761)
                       + wp.uint32(epoch[0]) * wp.uint32(40503)) & wp.uint32(0x7fffffff))


@wp.kernel
def clear_selected_counts_kernel(indices: wp.array(dtype=wp.int32),
                                  counts: wp.array(dtype=wp.int32)):
    world = indices[wp.tid()]
    if world >= 0:
        counts[world] = 0


@wp.kernel
def clear_selected_flags_kernel(indices: wp.array(dtype=wp.int32), flags: wp.array(dtype=wp.uint8)):
    world = indices[wp.tid()]
    if world >= 0:
        flags[world] = wp.uint8(0)


@dataclass
class DeviceWorldSelection:
    mask: torch.Tensor
    indices: torch.Tensor
    indices_wp: wp.array
    any_selected: wp.array
    select_command: wp.Launch
    graph: object
    pending_auto_reset: bool

    @classmethod
    def allocate(cls, num_worlds: int, device):
        mask = torch.zeros(num_worlds, dtype=torch.bool, device=device)
        indices = torch.full((num_worlds,), -1, dtype=torch.int32, device=device)
        indices_wp = wp.from_torch(indices)
        any_selected = wp.zeros(1,dtype=wp.int32,device=str(device))
        # Capacity and pointers are owned for the selection's entire lifetime.
        # Pack their kernel arguments once instead of rebuilding them per step.
        command = wp.launch(select_worlds_kernel,dim=num_worlds,
            inputs=[wp.from_torch(mask),indices_wp,any_selected],device=str(device),record_cmd=True)
        return cls(mask,indices,indices_wp,any_selected,command,None,False)

    def select(self, mask: torch.Tensor) -> None:
        self.mask.copy_(mask)
        self.any_selected.zero_()
        self.select_command.launch()

    def select_batch(self, indices: torch.Tensor, start: int) -> None:
        self.any_selected.zero_()
        wp.launch(select_world_batch_kernel, dim=self.indices.numel(),
                  inputs=[wp.from_torch(indices), start, wp.from_torch(self.mask),
                          self.indices_wp,self.any_selected], device=self.indices_wp.device)

    def launch_pending_resets(self, episode_views, auto_reset: bool, work) -> None:
        # Reset selection and conditional reconstruction share one recorded
        # graph. Empty episodes then cost one submission, rather than rebuilding
        # a Torch mask and several launch arguments on every simulation step.
        # A changed caller policy invalidates its captured scalar argument.
        if self.pending_auto_reset != auto_reset:
            self.pending_auto_reset = auto_reset
            self.graph = None

        def select_pending():
            self.any_selected.zero_()
            wp.launch(select_pending_resets_kernel,dim=self.indices.numel(),
                inputs=[make_episode_state(episode_views),int(auto_reset),wp.from_torch(self.mask),
                        self.indices_wp,self.any_selected],device=self.indices_wp.device)

        if self.indices_wp.device.is_cpu:
            select_pending()
            self.launch(work)
        elif wp.get_stream(self.indices_wp.device).is_capturing:
            select_pending()
            wp.capture_if(self.any_selected,on_true=work)
        else:
            if self.graph is None:
                with wp.ScopedCapture(device=self.indices_wp.device) as capture:
                    select_pending()
                    wp.capture_if(self.any_selected,on_true=work)
                self.graph = capture.graph
            wp.capture_launch(self.graph)

    def launch(self, work) -> None:
        # CPU kernels use the same sentinel contract. CUDA records the actual
        # launch sequence once; its conditional node skips an empty workload
        # without reading the flag back to Python. Work must use persistent
        # arrays and Warp launches only, so captured pointers remain owned.
        if self.indices_wp.device.is_cpu:
            # This is a CPU array on the CPU backend, not a CUDA readback.
            if self.any_selected.numpy()[0] != 0:
                work()
        elif wp.get_stream(self.indices_wp.device).is_capturing:
            # Inline the conditional body into its parent. Launching a newly
            # recorded child graph would instantiate it during capture, which
            # CUDA forbids; its kernels load during the parent's capture.
            wp.capture_if(self.any_selected, on_true=work)
        else:
            # The first call records the graph, then replays it like any later
            # one, so the work never runs outside its condition and nothing
            # reads the flag back. Kernels load during the capture, which the
            # drivers conditional nodes need (CUDA 12.4+) support. An eager
            # warm-up run used to act on worlds even with none selected, and
            # waiting for a selection read the flag back every step until one
            # came.
            if self.graph is None:
                with wp.ScopedCapture(device=self.indices_wp.device) as capture:
                    wp.capture_if(self.any_selected, on_true=work)
                self.graph = capture.graph
            wp.capture_launch(self.graph)


def world_mask(indices: torch.Tensor, num_worlds: int) -> torch.Tensor:
    # Public camera/reset selections can have K rows; internal work lists have
    # fixed capacity with -1 padding. Integer addition makes inactive zero writes safe
    # even when world zero is selected in the same scatter.
    counts = torch.zeros(num_worlds, dtype=torch.int32, device=indices.device)
    counts.scatter_add_(0, indices.clamp_min(0).long(), (indices >= 0).to(torch.int32))
    return counts != 0


def fill_world_rows(target: torch.Tensor, mask: torch.Tensor, value) -> None:
    target.masked_fill_(mask.reshape((-1,) + (1,) * (target.ndim - 1)), value)


def copy_world_rows(target: torch.Tensor, source: torch.Tensor, mask: torch.Tensor) -> None:
    target.copy_(torch.where(mask.reshape((-1,) + (1,) * (target.ndim - 1)), source, target))

