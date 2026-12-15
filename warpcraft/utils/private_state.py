from __future__ import annotations

# Per-user private directory for launcher logs, PID records and default
# outputs.
#
# A fixed name under /tmp is shared by every account on a machine: another
# user can create it first, plant a symlink there, or fill it, and the
# launcher would then write through it or stop on it. This directory lives in
# the user's home (`~/.cache/warpcraft`) and is kept at mode 0700. The H100
# launcher uses the same relative location on the remote host, expanded by
# the remote shell.
import os
from pathlib import Path

PRIVATE_STATE_RELATIVE_DIR = ".cache/warpcraft"


def private_state_dir() -> Path:
    path = Path.home() / PRIVATE_STATE_RELATIVE_DIR
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


__all__ = ["PRIVATE_STATE_RELATIVE_DIR", "private_state_dir"]
