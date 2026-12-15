from __future__ import annotations

# Legacy collision keeps its CUDA rounding.
#
# The legacy resolve moves each axis to position + velocity * dt and then
# tests that end pose. NVRTC used one fused multiply-add for this sum when
# the reference trajectories were recorded. Once the swept branch joined
# the same function, the compiler shared velocity * dt across both branches
# and rounded the legacy x coordinate twice, which moved those trajectories by
# a float32 step that long walks amplify into different paths. The resolve now
# spells the fused form out on CUDA. This test walks thousands of worlds
# through open floor on the real CUDA step pipeline and checks every step's x
# and y against a correctly rounded fused multiply-add. The CPU build rounds
# the product and the sum separately, as it always has; that is the host
# compiler's choice, so it is not pinned here.
from fractions import Fraction

import numpy as np
import pytest
import torch

from warpcraft.engine.constants import BLOCK_STONE, SIMULATION_DT
from warpcraft.engine.contracts import ActionChannel, LocomotionAction
from warpcraft.engine.player_position import set_player_position
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.runtime_policy import MovementConfig
from warpcraft.engine.source_world import SourceWorld
from warpcraft.utils.action_tensor_contract import clear_actions

WORLDS = 4096
STEPS = 30


def _fused_multiply_add_float32(a: np.ndarray, b: np.float32, c: np.ndarray) -> np.ndarray:
    """a * b + c rounded once to float32 (round to nearest, ties to even), elementwise."""
    a64, c64 = a.astype(np.float64), c.astype(np.float64)
    # A product of two float32 values is exact in float64, so `total` is the
    # exact sum rounded once to float64. Rounding it again to float32 gives the
    # single-rounding result unless `total` landed exactly on a float32
    # midpoint; those rare entries are settled with exact rationals.
    total = a64 * np.float64(b) + c64
    result = total.astype(np.float32)
    away = np.where(total > result, np.float32(np.inf), np.float32(-np.inf)).astype(np.float32)
    neighbour = np.nextafter(result, away)
    on_midpoint = total == (result.astype(np.float64) + neighbour.astype(np.float64)) / 2.0
    for index in zip(*np.nonzero(on_midpoint)):
        exact = Fraction(float(a64[index])) * Fraction(float(b)) + Fraction(float(c64[index]))
        candidates = (result[index], neighbour[index])
        result[index] = min(
            candidates,
            key=lambda value: (abs(Fraction(float(value)) - exact), int(np.float32(value).view(np.uint32)) & 1),
        )
    return result


def test_cuda_legacy_movement_advances_each_axis_by_one_fused_multiply_add() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    rng = np.random.default_rng(171)
    voxels = np.zeros((64, 64, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    environment = create_world(
        source_world=SourceWorld(voxels=voxels),
        world_shape=voxels.shape,
        num_worlds=WORLDS,
        exec_mode=1,
        auto_reset=False,
        render_width=8,
        render_height=8,
        movement=MovementConfig(),
    )
    try:
        start = np.stack(
            [rng.uniform(24.0, 40.0, WORLDS), rng.uniform(24.0, 40.0, WORLDS), np.ones(WORLDS)], axis=1,
        ).astype(np.float32)
        set_player_position(environment, pos=start, yaw=rng.uniform(-np.pi, np.pi, WORLDS).astype(np.float32))
        environment.player.on_ground.fill_(1)
        clear_actions(environment.episode.action)
        environment.episode.action[:, int(ActionChannel.LOCOMOTION)] = int(LocomotionAction.FORWARD)
        dt = np.float32(SIMULATION_DT)
        fused_mismatches = 0
        rounding_matters = 0
        for _ in range(STEPS):
            before = environment.player.pos[:, :2].cpu().numpy()
            environment.step()
            after = environment.player.pos[:, :2].cpu().numpy()
            velocity = environment.player.vel[:, :2].cpu().numpy()
            fused = _fused_multiply_add_float32(velocity, dt, before)
            rounded_twice = velocity * dt + before
            fused_mismatches += int(np.count_nonzero(after != fused))
            rounding_matters += int(np.count_nonzero(rounded_twice != fused))
        assert fused_mismatches == 0
        # The walk must reach sums where rounding twice differs, or it could
        # not tell the two roundings apart.
        assert rounding_matters > 0
    finally:
        environment.close()
