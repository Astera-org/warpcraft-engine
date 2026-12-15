from __future__ import annotations

# A viewer asks its provider for the current minimap and the layout revision.
# Providers own world-specific projection and styling. The viewer owns caching
# and transport, so extensions never write its private session fields.
from dataclasses import dataclass
from typing import Callable, TypeAlias


@dataclass(frozen=True)
class MinimapSnapshot:
    state: dict[str, object] | None
    revision: int


MinimapProvider: TypeAlias = Callable[[object, int], MinimapSnapshot]
