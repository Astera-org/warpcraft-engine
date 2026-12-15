from __future__ import annotations

# Diamond trainer lanes share one motor setup and visual-option contract.
# Algorithm-specific defaults stay in each trainer's config.
import math

from warpcraft.engine.constants import BLOCK_CRAFTING_TABLE, BLOCK_FURNACE


DIAMOND_WORKSTATION_TARGETS = {
    "crafting_table": BLOCK_CRAFTING_TABLE,
    "furnace": BLOCK_FURNACE,
}
DIAMOND_MOVE_SPEED = 12.951
DIAMOND_LOOK_DELTA_DEG = 15.0
MINECRAFT_TEXTURE_HELP = (
    "Select the legacy Minecraft texture layout for a user-supplied Diamond "
    "asset pack. Missing textures use generated defaults."
)
CAVE_LIGHT_GAMMA_HELP = (
    "Minecraft lightmap gamma applied to Diamond cave-light levels. 0.0 and 1.0 "
    "keep the default lightmap. Any other value g blends each light level toward "
    "Minecraft's brightened curve by g: 0.5 goes halfway, values just below 1.0 "
    "nearly all the way, and values above 1.0 past it, lifting cave shadows. "
    "Environments other than Diamond accept only 0.0 and 1.0."
)


def configure_cave_light_gamma(environment, gamma: float) -> None:
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError("cave-light gamma must be finite and non-negative")
    if hasattr(environment, "cave_light_gamma"):
        environment.cave_light_gamma = float(gamma)
        environment.invalidate_render()
    elif gamma not in (0.0, 1.0):
        raise ValueError("non-default cave-light gamma requires a Diamond environment")


# Seed every random source a training run draws from on the host and the
# device: Python, NumPy and Torch (all CUDA devices). The trainers' --seed
# used to be stored and never applied, so two runs with one seed differed.
def seed_training_run(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
