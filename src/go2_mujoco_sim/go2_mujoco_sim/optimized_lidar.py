"""Frame-batched MID360 raycasting with per-firing physics-step transforms."""
import numpy as np
import warp as wp
from mujoco_lidar.core_warp.mjlidar_warp import MjLidarWarp

from .optimized_kernels import Beams, Geometry, Scene, build_directions, group_roots, trace_returns, update_bounds


class _Transfer:
    """A fixed-size pinned staging array and its CUDA counterpart."""

    def __init__(self, shape, dtype, device):
        self.host = wp.empty(shape, dtype=dtype, device="cpu", pinned=True)
        self.values = self.host.numpy()
        self.gpu = wp.empty(shape, dtype=dtype, device=device)

    def upload(self, count):
        wp.copy(self.gpu, self.host, count=count)

    def download(self, count):
        wp.copy(self.host, self.gpu, count=count)


class _GeometryBatch:
    """One grouped BVH, with a compact list of visible geoms per pose slot."""

    def __init__(self, model, ids, capacity, device):
        self.ids = ids
        self.device = device
        self.scene = Scene()
        self.scene.roots = wp.full(capacity, -1, dtype=wp.int32, device=device)
        self.scene.geom_ids = wp.array(ids, dtype=wp.int32, device=device)
        self.scene.has_environment = int(np.any(model.geom_group[ids] == 1))
        total = capacity * len(ids)
        self.transforms = _Transfer((total, 4), wp.vec3, device)
        self.scene.poses = self.transforms.gpu
        self.groups = wp.array(np.repeat(np.arange(capacity, dtype=np.int32), len(ids)),
                               dtype=wp.int32, device=device)
        # Unused slots have valid empty bounds before their first capture.
        self.lower = wp.zeros(total, dtype=wp.vec3, device=device)
        self.upper = wp.zeros(total, dtype=wp.vec3, device=device)
        self.bvh = None

    def capture(self, data, slot):
        n = len(self.ids)
        rows = self.transforms.values[slot*n:(slot+1)*n]
        rows[:, 0] = data.geom_xpos[self.ids]
        rows[:, 1:] = data.geom_xmat[self.ids].reshape(n, 3, 3)

    def prepare(self, geom, used_slots):
        total = len(self.ids) * used_slots
        if not total:
            return
        self.transforms.upload(total * 4)
        wp.launch(update_bounds, dim=total, inputs=[geom, self.scene, self.lower, self.upper],
                  device=self.device)
        if self.bvh is None:
            self.bvh = wp.Bvh(self.lower, self.upper, groups=self.groups)
            self.scene.bvh = self.bvh.id
            # Refit preserves topology, so every ray reuses its pose group's root.
            if len(self.scene.roots) > 1:
                wp.launch(group_roots, dim=len(self.scene.roots),
                          inputs=[self.bvh.id, self.scene.roots], device=self.device)
        else:
            self.bvh.refit()


class OptimizedRaycaster:
    def __init__(self, model, minimum, maximum, count, max_poses):
        wp.init()
        if not wp.is_cuda_available():
            raise RuntimeError("GPU LiDAR requires a CUDA device. Check the NVIDIA driver "
                               "and device access, or select lidar_backend:=cpu.")
        self.device = wp.get_device("cuda:0")
        self.minimum = minimum
        self.maximum = maximum
        self.site_id = model.site("lidar").id

        # The pinned adapter builds the triangle meshes, heightfields and primitive
        # dimensions. Its per-step update and synchronous trace are used by legacy.
        visible_groups = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)
        self.assets = MjLidarWarp(model, maximum, visible_groups, device=self.device, use_bvh=False)
        geom = self.geometry = Geometry()
        geom.types = self.assets.geom_types
        geom.groups = wp.array(model.geom_group, dtype=wp.int32, device=self.device)
        geom.sizes = self.assets.geom_sizes
        geom.mesh_indices = self.assets.geom_mesh_ids
        geom.meshes = self.assets.mesh_ids
        centers = model.geom_aabb[:, :3].astype(np.float32)
        extents = model.geom_aabb[:, 3:].astype(np.float32)
        planes = model.geom_type == 0
        centers[planes] = 0
        # Match the pinned broad phase for finite and infinite MuJoCo planes.
        plane_xy = model.geom_size[planes, :2]
        extents[planes, :2] = np.where(plane_xy <= 0., 1000., plane_xy)
        extents[planes, 2] = .001
        geom.centers = wp.array(centers, dtype=wp.vec3, device=self.device)
        geom.extents = wp.array(extents, dtype=wp.vec3, device=self.device)

        # Welded children of the world can own static geometry. Mocap bodies
        # (and their welded descendants) must still be captured for each step.
        moving_body = np.zeros(model.nbody, dtype=bool)
        for body in range(1, model.nbody):
            moving_body[body] = (moving_body[model.body_parentid[body]] or
                                 model.body_jntnum[body] > 0 or model.body_mocapid[body] >= 0)
        moving = moving_body[model.geom_bodyid]
        visible = np.isin(model.geom_group, (0, 1))
        self.fixed = _GeometryBatch(model, np.flatnonzero(visible & ~moving), 1, self.device)
        self.moving = _GeometryBatch(model, np.flatnonzero(visible & moving), max_poses, self.device)
        self.sensors = _Transfer((max_poses, 4), wp.vec3, self.device)
        self.angles = _Transfer(count, wp.vec2, self.device)
        self.offsets = _Transfer(max_poses, wp.int32, self.device)
        self.beams = Beams()
        self.beams.pattern_directions = wp.empty(0, dtype=wp.vec3, device=self.device)
        self.cached_pattern = None
        self.slots = _Transfer(count, wp.int32, self.device)
        self.output = _Transfer(count, wp.vec4, self.device)
        self.reset()

    def reset(self):
        """Discard pending rays and resample fixed geometry after model pose edits."""
        self.nposes = 0
        self.nrays = 0
        self.fixed_dirty = True
        self.batch_pattern = None
        self.has_inline_angles = False

    def capture(self, data, angles, start, count):
        if not count:
            return
        slot = self.nposes
        end = self.nrays + count
        if slot >= len(self.sensors.values) or end > len(self.angles.values):
            raise ValueError("LiDAR capture exceeds the allocated frame or pose capacity")
        if self.fixed_dirty and slot == 0:
            self.fixed.capture(data, 0)
        self.moving.capture(data, slot)
        self.sensors.values[slot, 0] = data.site_xpos[self.site_id]
        self.sensors.values[slot, 1:] = data.site_xmat[self.site_id].reshape(3, 3)
        index = start % len(angles)
        # Read-only production beams keep their Warp-computed local directions on
        # device. A writable or second replacement pattern must be copied now.
        disk_pattern = isinstance(angles, np.memmap) and angles.mode == "r" and not angles.flags.writeable
        if disk_pattern and (self.batch_pattern is None or self.batch_pattern is angles):
            self.batch_pattern = angles
            self.offsets.values[slot] = (index - self.nrays) % len(angles)
        else:
            self.offsets.values[slot] = -1
            self.has_inline_angles = True
            if index + count <= len(angles):
                segment = angles[index:index + count]
            else:
                segment = angles[(index + np.arange(count)) % len(angles)]
            self.angles.values[self.nrays:end] = segment
        self.slots.values[self.nrays:end] = slot
        self.nrays = end
        self.nposes += 1

    def trace(self):
        if not self.nrays:
            return (np.empty((0, 3), np.float32), np.empty(0, np.intp), np.empty(0, np.float32))
        if self.fixed_dirty:
            self.fixed.prepare(self.geometry, 1)
            self.fixed_dirty = False
        self.moving.prepare(self.geometry, self.nposes)
        self.sensors.upload(self.nposes * 4)
        if self.batch_pattern is not None and self.cached_pattern is not self.batch_pattern:
            pattern = wp.array(self.batch_pattern, dtype=wp.vec2, device=self.device)
            self.beams.pattern_directions = wp.empty(len(pattern), dtype=wp.vec3, device=self.device)
            wp.launch(build_directions, dim=len(pattern), inputs=[pattern, self.beams.pattern_directions],
                      device=self.device)
            self.cached_pattern = self.batch_pattern
        if self.has_inline_angles:
            self.angles.upload(self.nrays)
        self.offsets.upload(self.nposes)
        self.beams.pattern_offsets = self.offsets.gpu
        self.beams.inline_angles = self.angles.gpu
        self.slots.upload(self.nrays)
        wp.launch(trace_returns, dim=self.nrays,
                  inputs=[self.geometry, self.fixed.scene, self.moving.scene, self.sensors.gpu,
                          self.beams, self.slots.gpu, self.minimum, self.maximum, self.output.gpu],
                  device=self.device)
        self.output.download(self.nrays)
        wp.synchronize_stream(self.device.stream)
        result = self.output.values[:self.nrays]
        indices = np.flatnonzero(result[:, 3] > 0.)
        hits = result[indices]
        self.nrays = 0
        self.nposes = 0
        self.batch_pattern = None
        self.has_inline_angles = False
        return hits[:, :3], indices, hits[:, 3]
