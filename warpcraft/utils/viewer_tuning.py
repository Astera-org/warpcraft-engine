from __future__ import annotations

# Viewer-only movement tuning.
#
# File map:
#   clone env movement config with smooth yaw and practical pitch targeting
#
# The web viewer should feel good to drive without mutating env defaults used
# by tests and benchmarks.
from dataclasses import replace


VIEWER_LOOK_DELTA_DEG = 1.0
VIEWER_PITCH_LOOK_DELTA_DEG = 1.0


def viewer_tuned_movement(movement):
    # Keep yaw and pitch smooth for browser control while preserving a separate
    # pitch knob from env-default movement settings.
    return replace(
        movement,
        look_delta_deg=VIEWER_LOOK_DELTA_DEG,
        pitch_look_delta_deg=VIEWER_PITCH_LOOK_DELTA_DEG,
    )
