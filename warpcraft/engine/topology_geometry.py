from __future__ import annotations

# One seam tracer serves movement, swept-body sensing and point rays. A portal
# maps an upright chart by a rigid yaw rotation and translation. Framed portals
# enforce aperture clearance on both sides with a pre-seam collar check;
# frameless manifold seams trigger on body center while still blocking solid
# overlaps at the destination.
import warp as wp
from .topology_state import TopologyPacket, MAX_PORTAL_CROSSINGS
from .collision_geometry import sweep_aabb_free_distance, is_aabb_overlapping_solid_nodebox_voxels, pack_player_bounds
from .grid_types import GridShape, WindowVoxelView
from .kernel_components import BlockRules

FLOAT32_EPSILON = wp.constant(2.0 ** -23)


@wp.struct
class PortalHit:
    index: int
    distance: float
    passable: int


@wp.func
def rotate_portal_vector(vector: wp.vec3, angle: float) -> wp.vec3:
    c = wp.cos(angle)
    s = wp.sin(angle)
    return wp.vec3(c * vector[0] + s * vector[1], -s * vector[0] + c * vector[1], vector[2])


@wp.func
def map_portal_point(topology: TopologyPacket, index: int, point: wp.vec3) -> wp.vec3:
    return topology.target[index] + rotate_portal_vector(point - topology.source[index], topology.rotation[index])


@wp.func
def _reversible_plane_epsilon(topology: TopologyPacket, index: int) -> float:
    source = topology.source[index]
    target = topology.target[index]
    scale = wp.max(1.0, wp.max(wp.abs(source[0]) + wp.abs(source[1]),
                               wp.abs(target[0]) + wp.abs(target[1])) + topology.half_width[index])
    return 8.0 * FLOAT32_EPSILON * scale


# Conservative check for whether any path inside the XY rectangle spanned by
# (0..delta_x, 0..delta_y) could reach a portal plane and aperture. When this
# returns 0, the ordinary swept movement resolver is guaranteed not to miss a
# seam and provides full Z->X->Y wall sliding without piece subdivision.
@wp.func
def move_may_reach_portal(topology: TopologyPacket, start: wp.vec3,
                          delta_x: float, delta_y: float, delta_z: float,
                          half_width: float, height: float, auto_step_height: float) -> int:
    z_min = wp.min(start[2], start[2] + delta_z)
    z_max = wp.max(start[2], start[2] + delta_z) + wp.max(0.0, auto_step_height)
    if delta_z <= 0.0:
        # Swept collision may snap a floor-sunk body up onto the supporting voxel face.
        z_max = z_max + 1.0
    delta_len = wp.sqrt(delta_x * delta_x + delta_y * delta_y)
    for index in range(topology.count[0]):
        source = topology.source[index]
        normal = topology.normal[index]
        if delta_x * normal[0] <= 0.0 and delta_y * normal[1] <= 0.0:
            continue
        if z_max < source[2] - height - 1.0e-4 or z_min > source[2] + topology.height[index] + 1.0e-4:
            continue
        d0 = (start[0] - source[0]) * normal[0] + (start[1] - source[1]) * normal[1]
        d_min = d0 + wp.min(0.0, delta_x * normal[0]) + wp.min(0.0, delta_y * normal[1])
        d_max = d0 + wp.max(0.0, delta_x * normal[0]) + wp.max(0.0, delta_y * normal[1])
        plane_eps = float(1.0e-4)
        if topology.reversible[index] != 0:
            plane_eps = wp.max(plane_eps, _reversible_plane_epsilon(topology, index))
        margin = float(0.0)
        if topology.framed[index] != 0:
            margin = half_width * (wp.abs(normal[0]) + wp.abs(normal[1]))
        if d_min > plane_eps or d_max < -margin - plane_eps:
            continue
        a0 = -(start[0] - source[0]) * normal[1] + (start[1] - source[1]) * normal[0]
        a_min = a0 + wp.min(0.0, -delta_x * normal[1]) + wp.min(0.0, delta_y * normal[0])
        a_max = a0 + wp.max(0.0, -delta_x * normal[1]) + wp.max(0.0, delta_y * normal[0])
        if topology.framed[index] != 0 and d0 <= plane_eps:
            delta_dot_n = delta_x * normal[0] + delta_y * normal[1]
            if delta_dot_n > 1.0e-6 * delta_len:
                t_plane = wp.max(0.0, -d0 / delta_dot_n)
                if t_plane <= 1.0 + (margin + plane_eps) / delta_dot_n:
                    a_plane = a0 + t_plane * (-delta_x * normal[1] + delta_y * normal[0])
                    a_min = wp.min(a_min, a_plane)
                    a_max = wp.max(a_max, a_plane)
            dx_dot_n = delta_x * normal[0]
            if dx_dot_n > 1.0e-6 * wp.abs(delta_x):
                t_x = wp.max(0.0, -d0 / dx_dot_n)
                if t_x <= 1.0 + (margin + plane_eps) / dx_dot_n:
                    a_x = a0 + t_x * (-delta_x * normal[1])
                    a_min = wp.min(a_min, a_x)
                    a_max = wp.max(a_max, a_x)
            dy_dot_n = delta_y * normal[1]
            if dy_dot_n > 1.0e-6 * wp.abs(delta_y):
                t_y = wp.max(0.0, -d0 / dy_dot_n)
                if t_y <= 1.0 + (margin + plane_eps) / dy_dot_n:
                    a_y = a0 + t_y * (delta_y * normal[0])
                    a_min = wp.min(a_min, a_y)
                    a_max = wp.max(a_max, a_y)
        aperture = topology.half_width[index] + margin + plane_eps
        if a_max >= -aperture and a_min <= aperture:
            return 1
    return 0


@wp.func
def nearest_portal(topology: TopologyPacket, start: wp.vec3, direction: wp.vec3,
                   limit: float, half_width: float, height: float) -> PortalHit:
    hit = PortalHit()
    hit.index = -1
    hit.distance = limit
    hit.passable = 1
    for index in range(topology.count[0]):
        source = topology.source[index]
        normal = topology.normal[index]
        framed = topology.framed[index]
        outside = (start[0] - source[0]) * normal[0] + (start[1] - source[1]) * normal[1]
        denominator = direction[0] * normal[0] + direction[1] * normal[1]
        # Inverse seams permit reversal at a target plane. One-way gates keep
        # that plane on the outgoing side, so a tick ending there cannot
        # immediately enter a coincident gate on the other elevator floor.
        incoming = outside < 0.0
        along_eps = float(1.0e-5)
        if topology.reversible[index] != 0:
            # Storing a mapped point and evaluating its inverse plane both
            # round in float32. Their error grows with either chart's local
            # coordinates and the aperture, rather than a fixed world-unit
            # epsilon. Reserve a small arithmetic budget without moving the
            # point or relaxing the boundary ownership of one-way gates.
            rev_eps = _reversible_plane_epsilon(topology, index)
            incoming = outside <= rev_eps
            along_eps = wp.max(along_eps, rev_eps)
        if incoming and denominator > 1.0e-6:
            distance = wp.max(0.0, -outside / denominator)
            # Framed doorways catch the leading side of a body before its
            # center crosses; frameless manifold seams trigger on body center.
            extent = float(0.0)
            if framed != 0:
                extent = half_width * (wp.abs(normal[0]) + wp.abs(normal[1]))
            if distance <= limit + extent / denominator:
                point = start + distance * direction
                along = -(point[0] - source[0]) * normal[1] + (point[1] - source[1]) * normal[0]
                z = point[2] - source[2]
                z_ok = z >= -height and z <= topology.height[index]
                if framed == 0:
                    z_ok = z >= -1.0e-5 and z <= topology.height[index] + 1.0e-5
                if wp.abs(along) <= topology.half_width[index] + along_eps and z_ok:
                    if hit.index < 0 or distance < hit.distance - 1.0e-5:
                        hit.index = index
                        hit.distance = distance
                        if framed != 0:
                            target_normal = rotate_portal_vector(wp.vec3(normal[0], normal[1], 0.0), topology.rotation[index])
                            tangent_extent = half_width * wp.max(wp.abs(normal[0]) + wp.abs(normal[1]),
                                                                wp.abs(target_normal[0]) + wp.abs(target_normal[1]))
                            hit.passable = int(wp.abs(along) + tangent_extent <= topology.half_width[index] + 1.0e-5
                                               and z >= -1.0e-5 and z + height <= topology.height[index] + 1.0e-5)
                        else:
                            hit.passable = 1
                    elif wp.abs(distance - hit.distance) <= 1.0e-5:
                        # Framed doorways treat a vertex tie as impassable;
                        # frameless seams prefer the strictly closer plane and
                        # break exact ties by index so corner crossings continue.
                        if framed != 0 or topology.framed[hit.index] != 0:
                            hit.passable = 0
                            if framed != 0 and topology.framed[hit.index] == 0:
                                hit.index = index
                                hit.distance = distance
                        elif distance < hit.distance:
                            hit.index = index
                            hit.distance = distance
    return hit


@wp.func
def sweep_box(window: WindowVoxelView, rules: BlockRules, world: int, shape: GridShape,
              feet: wp.vec3, direction: wp.vec3, distance: float, half_width: float, height: float) -> float:
    return sweep_aabb_free_distance(window, rules.collision_solid, rules.aabb_min, rules.aabb_max,
        world, shape, feet - wp.vec3(half_width, half_width, 0.0),
        feet + wp.vec3(half_width, half_width, height), direction, distance)


@wp.func
def portal_body_clearance(topology: TopologyPacket, seam: PortalHit,
                         window: WindowVoxelView, rules: BlockRules, world: int, shape: GridShape,
                         position: wp.vec3, direction: wp.vec3, limit: float,
                         half_width: float, height: float) -> float:
    normal = topology.normal[seam.index]
    denominator = direction[0] * normal[0] + direction[1] * normal[1]
    extent = half_width * (wp.abs(normal[0]) + wp.abs(normal[1]))
    collar_start = wp.max(0.0, seam.distance - extent / denominator)
    if seam.passable == 0:
        return wp.min(limit, collar_start)
    if collar_start >= limit:
        return limit
    target = map_portal_point(topology, seam.index, position + direction * collar_start)
    rotated = rotate_portal_vector(direction, topology.rotation[seam.index])
    free = sweep_box(window, rules, world, shape, target, rotated, limit - collar_start, half_width, height)
    return wp.min(limit, collar_start + free)


@wp.struct
class TopologyTravel:
    position: wp.vec3
    direction: wp.vec3
    distance: float
    yaw_delta: float
    blocked: int
    truncated: int


@wp.func
def sweep_topology(topology: TopologyPacket, window: WindowVoxelView, rules: BlockRules,
                   world: int, shape: GridShape, start: wp.vec3, direction: wp.vec3,
                   limit: float, half_width: float, height: float) -> TopologyTravel:
    travel = TopologyTravel()
    travel.position = start
    travel.direction = direction
    travel.distance = 0.0
    travel.yaw_delta = 0.0
    travel.blocked = 0
    travel.truncated = 0
    for _ in range(MAX_PORTAL_CROSSINGS):
        remaining = limit - travel.distance
        if remaining <= 1.0e-6:
            return travel
        seam = nearest_portal(topology, travel.position, travel.direction, remaining, half_width, height)
        segment = remaining
        if seam.index >= 0:
            segment = wp.min(segment, seam.distance)
        free = sweep_box(window, rules, world, shape, travel.position, travel.direction, segment, half_width, height)
        if seam.index >= 0 and topology.framed[seam.index] != 0:
            free = wp.min(free, portal_body_clearance(topology, seam, window, rules, world, shape,
                travel.position, travel.direction, segment, half_width, height))
        travel.position = travel.position + travel.direction * free
        travel.distance = travel.distance + free
        if free < segment - 1.0e-5:
            travel.blocked = 1
            return travel
        if seam.index < 0 or seam.distance > remaining:
            return travel
        if seam.passable == 0:
            travel.blocked = 1
            return travel
        target = map_portal_point(topology, seam.index, travel.position)
        if is_aabb_overlapping_solid_nodebox_voxels(window, rules.collision_solid, rules.aabb_min, rules.aabb_max,
            world, shape, pack_player_bounds(target[0], target[1], target[2], half_width, height)) != 0:
            if topology.framed[seam.index] == 0 and free > 0.0:
                # Keep a blocked frameless body strictly on the incoming side of
                # the seam plane so a follow-up slide or tick cannot pass through
                # a one-way portal that ended at outside == 0.
                normal = topology.normal[seam.index]
                denominator = travel.direction[0] * normal[0] + travel.direction[1] * normal[1]
                standoff = wp.max(1.0e-5, _reversible_plane_epsilon(topology, seam.index)) / wp.max(1.0e-6, denominator)
                step_back = wp.min(free, standoff)
                travel.position = travel.position - travel.direction * step_back
                travel.distance = travel.distance - step_back
            travel.blocked = 1
            return travel
        travel.position = target
        travel.direction = rotate_portal_vector(travel.direction, topology.rotation[seam.index])
        travel.yaw_delta = travel.yaw_delta + topology.rotation[seam.index]
    travel.blocked = 1
    travel.truncated = 1
    return travel
