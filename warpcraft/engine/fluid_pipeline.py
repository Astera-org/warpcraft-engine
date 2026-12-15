from __future__ import annotations

# Shared fluid-flood scratch and launch sequence.
#
# Environment interactions enqueue the broken cell. The engine detects its
# neighboring fluid, relaxes the bounded pocket, then records those writes in
# the persistent edit overlay. Owning scratch here keeps both terrain envs on
# exactly the same flood algorithm and capacity contract.
from dataclasses import dataclass

import torch
import warp as wp

from .runtime_packets import StandardStepInputs
from .world_selection import DeviceWorldSelection
from .selected_cells import SelectedWorldCells
from .fluid_frontier import FLOOD_COLUMN_COUNT, FLOOD_FILL_LIST_CAP, FluidFloodRequests, FluidFloodFrontier


@dataclass
class FluidFloodState:
    requests: FluidFloodRequests
    capacity: int
    selection: DeviceWorldSelection
    cells: SelectedWorldCells
    frontier: FluidFloodFrontier
    request_x: torch.Tensor
    request_x_wp: wp.array
    request_y: torch.Tensor
    request_y_wp: wp.array
    request_z: torch.Tensor
    request_z_wp: wp.array
    request_top_z: torch.Tensor
    request_top_z_wp: wp.array
    fluid: torch.Tensor
    fluid_wp: wp.array
    radius: torch.Tensor
    radius_wp: wp.array
    fill_count: torch.Tensor
    fill_count_wp: wp.array
    fill_list: torch.Tensor
    fill_list_wp: wp.array
    changed: torch.Tensor
    changed_wp: wp.array

    @classmethod
    def allocate(cls, *, num_worlds: int, window_z: int, device) -> FluidFloodState:
        capacity = int(FLOOD_FILL_LIST_CAP)
        arrays = {}
        for name in ("request_x", "request_y", "request_z", "request_top_z"):
            arrays[name] = torch.full((num_worlds,), -1, dtype=torch.int32, device=device)
        for name in ("fluid", "radius", "fill_count"):
            arrays[name] = torch.zeros((num_worlds,), dtype=torch.int32, device=device)
        arrays["fill_list"] = torch.zeros((num_worlds, capacity), dtype=torch.int32, device=device)
        arrays["changed"] = torch.zeros((1,), dtype=torch.int32, device=device)
        views = {name + "_wp": wp.from_torch(array, dtype=wp.int32) for name, array in arrays.items()}
        requests = FluidFloodRequests()
        requests.x, requests.y, requests.z, requests.top_z = (
            views[name + "_wp"] for name in ("request_x", "request_y", "request_z", "request_top_z"))
        frontier = FluidFloodFrontier()
        frontier.proposed = wp.empty((num_worlds,FLOOD_COLUMN_COUNT,window_z),dtype=wp.uint8,device=str(device))
        frontier.proposed_count = wp.empty((num_worlds,FLOOD_COLUMN_COUNT),dtype=wp.int32,device=str(device))
        frontier.commit_start = wp.empty((num_worlds,FLOOD_COLUMN_COUNT),dtype=wp.int32,device=str(device))
        frontier.commit_count = wp.empty((num_worlds,FLOOD_COLUMN_COUNT),dtype=wp.int32,device=str(device))
        return cls(capacity=capacity, selection=DeviceWorldSelection.allocate(num_worlds,device),
                   cells=SelectedWorldCells.allocate(num_worlds,device),frontier=frontier,
                   requests=requests, **arrays, **views)


# Resolve this step's flood requests for every world that broke a cell next
# to fluid. `inputs` are the caller's standard step packets (world storage,
# sliding window, layout); the environment supplies the world count and device.
def run_fluid_flood(environment, state: FluidFloodState, inputs: StandardStepInputs) -> None:
    from .fluid_frontier import (flood_seed_kernel,propose_flood_columns_kernel,admit_flood_columns_kernel,
                                 apply_flood_columns_kernel,flood_commit_kernel)

    context = inputs
    cap = state.capacity
    wp.launch(
        flood_seed_kernel,
        dim=environment.num_worlds,
        inputs=[
            context.world_storage,
            context.sliding_window,
            context.world_layout,
            state.request_x_wp,
            state.request_y_wp,
            state.request_z_wp,
            state.request_top_z_wp,
            state.fluid_wp,
            state.radius_wp,
            state.fill_count_wp,
        ],
        device=environment.device,
    )
    state.selection.select(state.fluid != 0)
    k = environment.num_worlds
    flood_list_wp = state.selection.indices_wp
    state.cells.select(flood_list_wp)

    def relax_and_commit():
        def relax_pass():
            state.changed_wp.zero_()
            state.cells.launch(propose_flood_columns_kernel,(FLOOD_COLUMN_COUNT,1,1),
                [context.world_storage,context.sliding_window,context.world_layout,
                 state.requests,state.fluid_wp,state.radius_wp,state.frontier])
            wp.launch(admit_flood_columns_kernel,dim=k,
                inputs=[flood_list_wp,state.frontier,state.fill_count_wp,state.changed_wp,cap],
                device=environment.device)
            state.cells.launch(apply_flood_columns_kernel,(FLOOD_COLUMN_COUNT,1,1),
                [context.world_storage,context.sliding_window,context.world_layout,
                 state.requests,state.fluid_wp,state.frontier,state.fill_list_wp])
        # A converged pocket cannot change on a later pass. Captured CUDA
        # checks convergence on device while retaining the same 64-pass bound.
        # On CUDA this runs inside the selection's graph capture, where its
        # kernels load on first use.
        state.changed_wp.fill_(1)
        for _ in range(64):
            if state.changed_wp.device.is_cuda and wp.get_stream(environment.device).is_capturing:
                wp.capture_if(state.changed_wp,on_true=relax_pass)
            else:
                relax_pass()
                if state.changed_wp.device.is_cpu and state.changed_wp.numpy()[0] == 0:
                    break
        wp.launch(flood_commit_kernel,dim=k,
            inputs=[context.world_storage,context.sliding_window,context.world_layout,
                    flood_list_wp,state.fluid_wp,state.fill_list_wp,state.fill_count_wp,cap],
            device=environment.device)

    state.selection.launch(relax_and_commit)
