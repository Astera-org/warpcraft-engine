from __future__ import annotations

# Topology authors provide upright rigid seams; layout names and chart graphs
# remain outside the engine. Installation happens once before stepping. The
# shared device packet then drives movement, sweeps, rays and body probes.
from dataclasses import dataclass
import math

from .execution_stream import on_execution_stream


@dataclass(frozen=True)
class Portal:
    source: tuple[float, float, float]  # center of aperture's bottom edge, global
    normal: tuple[float, float]        # unit outward normal of the source chart
    target: tuple[float, float, float] # mapped source point, global
    yaw_rotation: float              # clockwise radians, same convention as player yaw
    half_width: float
    height: float
    framed: bool = True                # True: body box must fit aperture; False: cross on body center

    def __post_init__(self):
        if len(self.source) != 3 or len(self.target) != 3 or len(self.normal) != 2:
            raise ValueError("portals require XYZ points and an XY normal")
        values = (*self.source, *self.normal, *self.target, self.yaw_rotation, self.half_width, self.height)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("portal geometry must be finite")
        if not math.isclose(math.hypot(*self.normal), 1.0, abs_tol=1.0e-6):
            raise ValueError("portal normal must be a unit vector")
        if self.half_width <= 0 or self.height <= 0:
            raise ValueError("portal aperture dimensions must be positive")

    def reverse(self) -> Portal:
        c, s = math.cos(self.yaw_rotation), math.sin(self.yaw_rotation)
        x, y = self.normal
        return Portal(self.target, (-c * x - s * y, s * x - c * y), self.source,
                      -self.yaw_rotation, self.half_width, self.height, framed=self.framed)


def periodic_portals(*, x_min: float, x_max: float, y_min: float, y_max: float,
                     z_min: float, z_max: float, framed: bool = False) -> tuple[Portal, ...]:
    """Four directed translation seams around a rectangular, periodic XY chart.

    Defaults to `framed=False` so corners of the periodic rectangle do not
    behave like invisible doorframe posts.
    """
    if not x_min < x_max or not y_min < y_max or not z_min < z_max:
        raise ValueError("periodic bounds must have positive extents")
    x_mid, y_mid = .5 * (x_min + x_max), .5 * (y_min + y_max)
    x = Portal((x_max, y_mid, z_min), (1., 0.), (x_min, y_mid, z_min), 0., .5 * (y_max - y_min), z_max - z_min, framed=framed)
    y = Portal((x_mid, y_max, z_min), (0., 1.), (x_mid, y_min, z_min), 0., .5 * (x_max - x_min), z_max - z_min, framed=framed)
    return x, x.reverse(), y, y.reverse()


@on_execution_stream
def install_topology(world, portals: tuple[Portal, ...]) -> None:
    """Install upright rigid portals in a non-sliding, swept world.

    Framed portals (`Portal.framed=True`, the default) enforce conservative box
    clearance at seams and stop ambiguous vertex crossings. Frameless seams
    (`Portal.framed=False`, e.g. manifold chart cuts) cross on the body center
    and break vertex ties deterministically so agents do not snag at corners.
    Moves that cannot reach any portal use the ordinary swept resolver; moves
    near portals slide along walls and cap each travel at 64 transitions.
    Inverse portal pairs allow reversal from their planes; unpaired one-way
    gates own their outgoing boundary, so stacked gates cannot re-enter it.
    Render rays remain ordinary chart views, so presentations can draw seams.
    """
    import torch
    from .topology_state import PORTAL_CAPACITY
    from .system_list import invalidate_graph_capture

    world._require_open()
    if world.sliding_enabled_default or not world.movement.swept_collision:
        raise ValueError("topology requires non-sliding swept movement")
    if len(portals) > PORTAL_CAPACITY:
        raise ValueError(f"topology supports at most {PORTAL_CAPACITY} directed portals")
    state = world.world.topology
    count = len(portals)
    if count:
        offset = (world.initial_window_origin_x, world.initial_window_origin_y, world.window_origin_z)
        source = [[value - origin for value, origin in zip(portal.source, offset)] for portal in portals]
        target = [[value - origin for value, origin in zip(portal.target, offset)] for portal in portals]
        for portal, first, second in zip(portals, source, target):
            c, s = math.cos(portal.yaw_rotation), math.sin(portal.yaw_rotation)
            tangent = (-portal.normal[1], portal.normal[0])
            rotated = (c * tangent[0] + s * tangent[1], -s * tangent[0] + c * tangent[1])
            for point, edge in ((first, tangent), (second, rotated)):
                for sign in (-1, 1):
                    corner = (point[0] + sign * portal.half_width * edge[0],
                              point[1] + sign * portal.half_width * edge[1], point[2] + portal.height)
                    if (point[2] < 0 or any(value < -1e-5 or value > extent + 1e-5
                                          for value, extent in zip(corner, (world.window_x, world.window_y, world.window_z)))):
                        raise ValueError("portal apertures must lie inside the loaded window")
        # Boundary ownership is static geometry, not per-step player state.
        # A true inverse has the opposite mapped normal, unlike stacked
        # one-way gates that share the same outward direction.
        reversible = []
        for portal in portals:
            reverse = portal.reverse()
            reversible.append(int(any(
                all(math.isclose(a, b, rel_tol=0., abs_tol=1.e-6)
                    for a, b in zip((*reverse.source, *reverse.normal, *reverse.target,
                                     reverse.half_width, reverse.height),
                                    (*other.source, *other.normal, *other.target,
                                     other.half_width, other.height)))
                and reverse.framed == other.framed
                and abs(math.remainder(reverse.yaw_rotation - other.yaw_rotation, math.tau)) <= 1.e-6
                for other in portals
            )))
        authored = ((state.source, source), (state.target, target), (state.normal, [p.normal for p in portals]),
                    (state.rotation, [p.yaw_rotation for p in portals]),
                    (state.half_width, [p.half_width for p in portals]), (state.height, [p.height for p in portals]),
                    (state.reversible, reversible), (state.framed, [int(p.framed) for p in portals]))
        for destination, values in authored:
            destination[:count].copy_(torch.tensor(values, dtype=destination.dtype, device=world.torch_device))
    state.count.fill_(count)
    invalidate_graph_capture(world)
