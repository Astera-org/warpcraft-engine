from __future__ import annotations

# A generation batch reuses its region and intermediate fields. Keeping their
# addresses stable permits device-conditional CUDA execution, bounds reset
# memory independently of the environment batch and releases the workspace
# with its owning environment.
from dataclasses import dataclass

import warp as wp
from .terrain_packets import TerrainColumnState


@dataclass
class TerrainGenerationWorkspace:
    region: wp.array
    overlay: wp.array
    columns: TerrainColumnState
    height: wp.array
    seabed: wp.array
    stone_height: wp.array
    biome: wp.array
    prefeature_height: wp.array
    tree_record: wp.array
    tree_priority: wp.array

    @classmethod
    def allocate(cls, shape, feature_shape, num_tree_specs: int, device):
        count,x,y,z = shape
        columns = (count,x,y)
        def array(shape, dtype):
            return wp.zeros(shape, dtype=dtype, device=device)
        column_state = TerrainColumnState()
        column_state.surface_height = array(columns,wp.float32)
        column_state.river_height = array(columns,wp.float32)
        column_state.slope = array(columns,wp.float32)
        column_state.in_river = array(columns,wp.uint8)
        return cls(region=array(shape,wp.uint8), overlay=array(shape,wp.uint8),
                   columns=column_state, height=array(columns,wp.int32),
                   seabed=array(columns,wp.int32), stone_height=array(columns,wp.int32),
                   biome=array(columns,wp.uint8), prefeature_height=array(columns,wp.int32),
                   tree_record=array((count,num_tree_specs,x,y),wp.uint8),
                   tree_priority=array((count,*feature_shape,z),wp.int32))
