from __future__ import annotations

# The ordered list of kernel launches that make up one environment step.
#
# Big picture:
#   An env declares its own systems (usually one fused "step" kernel). Code
#   outside the env, such as a torus wrap, a portal seam or an elevator,
#   adds systems that must run before or after the env's own work. Each phase
#   is a band in `world.systems`:
#
#     BEFORE_STEP  ->  STEP (the env's own systems)  ->  AFTER_STEP
#
#   `add_system` inserts at the end of a system's band and `remove_system`
#   takes it out (an env's own systems too, if a caller asks); both drop any
#   recorded CUDA graph so the next step re-captures the new sequence. Change
#   the list only through these two: appending to `world.systems` directly, or
#   swapping an array a launch closure captured, leaves a stale graph. An
#   extension keeps the arrays it owns in its launch closure.
#
#   Where the bands sit in one `step()` (runtime_api.step_world):
#
#     1. before_step_systems() device input handling and simulation light cache
#     2. launch_systems         BEFORE_STEP -> STEP -> AFTER_STEP (graph-captured on CUDA)
#     3. apply_pending_window_refills
#     4. after_step_systems()   fluid, item, mob and climate effects outside the graph
#     5. reset_requested_worlds resolves terminal outputs after all gameplay damage
#
#   So AFTER_STEP runs after the env's movement but before the env hook,
#   window refills and resets.
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable


class SystemPhase(IntEnum):
    BEFORE_STEP = 0   # reads the previous step's state, prepares this one (e.g. pre-move snapshots)
    STEP = 1          # the env's own simulation systems
    AFTER_STEP = 2    # post-move corrections (wraps, seams, transitions)


@dataclass(frozen=True)
class System:
    """One named kernel-launch step.

    `launch(world)` is the entry point — typically a closure that
    captures the env's `wp.kernel` reference and an inputs builder, and
    calls `wp.launch(...)`.  Keeping it as a callable instead of a
    `(kernel, inputs)` pair means systems can launch *multiple* kernels
    if they need to (e.g. a reduction pass followed by a writeback),
    without changing this contract.

    `reads` / `writes` document component ownership. The runtime executes
    declaration order; it does not infer dependencies or enforce hazards
    from this metadata.

    `phase` places the system relative to the env's own systems (STEP);
    see `SystemPhase` and the module header.
    """

    name: str
    launch: Callable[[Any], None]
    reads: tuple[str, ...] = field(default_factory=tuple)
    writes: tuple[str, ...] = field(default_factory=tuple)
    phase: SystemPhase = SystemPhase.STEP


def _device_supports_capture(device: Any) -> bool:
    is_cuda = getattr(device, "is_cuda", None)
    if is_cuda is not None:
        return bool(is_cuda)
    return "cuda" in str(device).lower()


def _launch_eager(world: Any) -> None:
    for system in world.systems:
        system.launch(world)


def launch_systems(world: Any) -> None:
    """Fire every system in `world.systems`, in declaration order.

    An empty list launches no simulation systems. The runtime still performs
    its refill, environment post-step and reset phases around this sequence.

    On CUDA, `world.use_graph_capture` makes the first call warm the kernels,
    the second record and execute the graph, and later calls replay it.
    Changing systems through add/remove invalidates that recorded sequence,
    and a change to `world.step_graph_settings()` records it again.
    """
    if not world.use_graph_capture:
        _launch_eager(world)
        return

    device = world.device
    if not _device_supports_capture(device):
        _launch_eager(world)
        return

    import warp as wp

    state = getattr(world, "_systems_capture_state", None)
    if state is None:
        state = {"graph": None, "warmup_remaining": 1, "settings": None}
        world._systems_capture_state = state

    settings = world.step_graph_settings()
    if state["graph"] is not None and settings == state["settings"]:
        wp.capture_launch(state["graph"])
        return
    state["graph"] = None

    if state["warmup_remaining"] > 0:
        _launch_eager(world)
        state["warmup_remaining"] -= 1
        return

    wp.synchronize_stream(wp.get_stream(device))
    wp.capture_begin(device=device)
    try:
        _launch_eager(world)
    except Exception:
        wp.capture_end(device=device)
        raise
    graph = wp.capture_end(device=device)
    state["graph"] = graph
    state["settings"] = settings
    wp.capture_launch(graph)


def invalidate_graph_capture(world: Any) -> None:
    world._systems_capture_state = None


def add_system(world: Any, system: System) -> None:
    """Insert `system` at the end of its phase band and drop the captured graph."""
    if any(existing.name == system.name for existing in world.systems):
        raise ValueError(f"system {system.name!r} is already installed")
    insert_at = len(world.systems)
    for index, existing in enumerate(world.systems):
        if existing.phase > system.phase:
            insert_at = index
            break
    world.systems.insert(insert_at, system)
    invalidate_graph_capture(world)


def remove_system(world: Any, name: str) -> None:
    """Remove the named system and drop the captured graph."""
    remaining = [system for system in world.systems if system.name != name]
    if len(remaining) == len(world.systems):
        raise KeyError(f"system {name!r} is not installed")
    world.systems[:] = remaining
    invalidate_graph_capture(world)


__all__ = [
    "System",
    "SystemPhase",
    "add_system",
    "invalidate_graph_capture",
    "launch_systems",
    "remove_system",
]
