# Vendored r2dreamer source (https://github.com/NM512/r2dreamer, MIT, see
# UPSTREAM_LICENSE). All upstream `import tools / networks / distributions /
# rssm / optim` were rewritten to relative imports so the package loads in
# isolation under `warpcraft.train.dreamerv3._vendored`.
#
# Local modifications extend imports, replay, training, model execution and
# checkpoint support. This is a maintained fork, not an unmodified snapshot.
# UPSTREAM_BASELINE.json pins the audited source baseline, and
# UPSTREAM_CHANGES.patch records every local source change from that baseline.
# The original import's exact revision is unknown; the audit does not infer it.
from . import buffer, distributions, dreamer, networks, rssm, tools, trainer
from .buffer import Buffer
from .dreamer import Dreamer
from .trainer import OnlineTrainer

__all__ = [
    "Buffer",
    "Dreamer",
    "OnlineTrainer",
    "buffer",
    "distributions",
    "dreamer",
    "networks",
    "rssm",
    "tools",
    "trainer",
]
