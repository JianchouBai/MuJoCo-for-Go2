"""Warp kernels for pose-indexed MID360 rays and grouped geometry bounds."""
import warp as wp
from mujoco_lidar.core_warp.kernels import (
    compute_oriented_box_aabb, ray_mesh_distance, trace_geom,
)


@wp.struct
class Geometry:
    types: wp.array(dtype=wp.int32)
    groups: wp.array(dtype=wp.int32)
    sizes: wp.array(dtype=wp.vec3)
    mesh_indices: wp.array(dtype=wp.int32)
    meshes: wp.array(dtype=wp.uint64)
    centers: wp.array(dtype=wp.vec3)
    extents: wp.array(dtype=wp.vec3)


@wp.struct
class Scene:
    bvh: wp.uint64
    roots: wp.array(dtype=wp.int32)
    geom_ids: wp.array(dtype=wp.int32)
    # For each pose slot, one position and three rotation rows per geom.
    poses: wp.array2d(dtype=wp.vec3)
    has_environment: wp.int32


@wp.struct
class Beams:
    inline_angles: wp.array(dtype=wp.vec2)
    pattern_directions: wp.array(dtype=wp.vec3)
    pattern_offsets: wp.array(dtype=wp.int32)


@wp.func
def rotation(poses: wp.array2d(dtype=wp.vec3), row: int):
    return wp.matrix_from_rows(poses[row, 1], poses[row, 2], poses[row, 3])


@wp.kernel
def update_bounds(geom: Geometry, scene: Scene, lower: wp.array(dtype=wp.vec3),
                  upper: wp.array(dtype=wp.vec3)):
    flat = wp.tid()
    geom_id = scene.geom_ids[flat % scene.geom_ids.shape[0]]
    rot = rotation(scene.poses, flat)
    center = scene.poses[flat, 0] + rot * geom.centers[geom_id]
    low, high = compute_oriented_box_aabb(center, geom.extents[geom_id], rot)
    epsilon = wp.vec3(1.e-4)
    lower[flat] = low - epsilon
    upper[flat] = high + epsilon


@wp.kernel
def group_roots(bvh: wp.uint64, roots: wp.array(dtype=wp.int32)):
    slot = wp.tid()
    roots[slot] = wp.bvh_get_group_root(bvh, slot)


@wp.func
def candidate_distance(geom: Geometry, geom_id: int, center: wp.vec3, rot: wp.mat33,
                       origin: wp.vec3, direction: wp.vec3, cutoff: float):
    kind = geom.types[geom_id]
    if kind == 1 or kind == 7:
        mesh = geom.mesh_indices[geom_id]
        if mesh >= 0:
            return ray_mesh_distance(geom.meshes[mesh], origin, direction, center, rot, cutoff)
        return -1.0
    return trace_geom(kind, origin, direction, center, geom.sizes[geom_id], rot)


@wp.func
def nearest_hits(geom: Geometry, scene: Scene, slot: int, origin: wp.vec3,
                 direction: wp.vec3, previous: wp.vec2):
    # Channel 0 is robot, channel 1 is environment, matching MJCF groups.
    best = previous
    n = scene.geom_ids.shape[0]
    if n > 0:
        query = wp.bvh_query_ray(scene.bvh, origin, direction, scene.roots[slot])
        flat = int(0)
        while wp.bvh_query_next(query, flat):
            local = flat - slot * n
            if local < 0 or local >= n:
                continue
            geom_id = scene.geom_ids[local]
            group = geom.groups[geom_id]
            t = candidate_distance(geom, geom_id, scene.poses[flat, 0], rotation(scene.poses, flat),
                                   origin, direction, best[group])
            if t >= 0.0 and t < best[group]:
                best[group] = t
    return best


@wp.func
def beam_direction(angle: wp.vec2):
    cp = wp.cos(angle[1])
    return wp.vec3(cp * wp.cos(angle[0]), cp * wp.sin(angle[0]), wp.sin(angle[1]))


@wp.kernel
def build_directions(angles: wp.array(dtype=wp.vec2), directions: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    directions[i] = beam_direction(angles[i])


@wp.func
def firing_direction(beams: Beams, ray: int, slot: int):
    offset = beams.pattern_offsets[slot]
    if offset >= 0:
        return beams.pattern_directions[(offset + ray) % beams.pattern_directions.shape[0]]
    return beam_direction(beams.inline_angles[ray])


@wp.kernel
def trace_returns(geom: Geometry, fixed: Scene, moving: Scene,
                  sensors: wp.array2d(dtype=wp.vec3), beams: Beams,
                  slots: wp.array(dtype=wp.int32), minimum: float, cutoff: float,
                  output: wp.array(dtype=wp.vec4)):
    ray = wp.tid()
    slot = slots[ray]
    local_dir = firing_direction(beams, ray, slot)
    origin = sensors[slot, 0]
    direction = wp.normalize(rotation(sensors, slot) * local_dir)
    best = nearest_hits(geom, fixed, 0, origin, direction, wp.vec2(cutoff))
    # A closer environment hit can only reduce an already blind-range distance.
    if best[1] > 0.0 and best[1] >= minimum and (best[1] < cutoff or moving.has_environment != 0):
        best = nearest_hits(geom, moving, slot, origin, direction, best)
    result = wp.vec4(0.0, 0.0, 0.0, -1.0)
    if best[1] > 0.0 and best[1] >= minimum and best[1] < cutoff and best[0] > best[1]:
        xyz = best[1] * local_dir
        result = wp.vec4(xyz[0], xyz[1], xyz[2], best[1])
    output[ray] = result
