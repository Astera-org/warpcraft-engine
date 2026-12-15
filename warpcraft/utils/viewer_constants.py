from __future__ import annotations


DEFAULT_TARGET_FPS = 128.0


def viewer_frame_interval_s(target_fps: float) -> float:
    return 1.0 / max(float(target_fps), 1.0)
