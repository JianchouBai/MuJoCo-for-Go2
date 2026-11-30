"""MID360 scene raycasting and simulation-time firing schedule."""
from dataclasses import dataclass

import numpy as np
from mujoco_lidar.core_cpu.mjlidar_cpu import MjLidarCPU

from .ros_interface import NANOSECONDS_PER_SECOND, STEP_NS, validate_step_ns


@dataclass(frozen=True)
class TimedScan:
    stamp_ns: int
    xyz: np.ndarray
    offset_ns: np.ndarray
    reflectivity: np.ndarray
    line: np.ndarray
    tag: np.ndarray
    pose_stamp_ns: np.ndarray  # Actual physics-step pose used for each return.


class Mid360:
    def __init__(self, model, pattern_path, point_rate, scan_hz, min_range, max_range,
                 range_noise_std=0., sensor_seed=0, step_ns=STEP_NS, backend="cpu", lidar_batch_ms=40):
        self.step_ns = validate_step_ns(step_ns)
        if not (np.isfinite([min_range, max_range]).all() and 0 <= min_range < max_range):
            raise ValueError("Expected finite ranges with 0 <= min_range < max_range")
        if not all(np.isfinite(n) and n > 0 and int(n) == n for n in (point_rate, scan_hz)):
            raise ValueError("Expected positive integer firing rate and scan frequency")
        if point_rate % scan_hz:
            raise ValueError("The firing rate must divide into complete scans")
        if scan_hz > NANOSECONDS_PER_SECOND // self.step_ns or point_rate > NANOSECONDS_PER_SECOND:
            raise ValueError("Frequencies exceed the physics step or nanosecond clock resolution")
        if not np.isfinite(range_noise_std) or range_noise_std < 0:
            raise ValueError("Range noise must be finite and nonnegative")
        self.rate = int(point_rate)
        self.count = int(point_rate // scan_hz)
        self.angles = np.load(pattern_path, mmap_mode="r", allow_pickle=False)
        if self.angles.ndim != 2 or self.angles.shape[1] != 2 or self.count > len(self.angles):
            raise ValueError("Invalid MID360 angle table or scan length")
        self.minimum = min_range
        self.maximum = max_range
        self.noise_std = range_noise_std
        self.seed = sensor_seed
        self._batched = None
        if backend == "gpu_optimized":
            if type(lidar_batch_ms) is not int or lidar_batch_ms <= 0:
                raise ValueError("lidar_batch_ms must be a positive integer")
            from .optimized_lidar import OptimizedRaycaster

            self._batch_ns = lidar_batch_ms * 1_000_000
            window_steps = (self._batch_ns + self.step_ns - 1) // self.step_ns
            # A scan straddling physics steps can include both partial endpoint steps.
            frame_step_fraction = int(scan_hz) * self.step_ns
            frame_steps = (NANOSECONDS_PER_SECOND + frame_step_fraction - 1) // frame_step_fraction + 1
            max_poses = min(self.count, window_steps, frame_steps)
            self._batched = OptimizedRaycaster(model, min_range, max_range, self.count, max_poses)
            self.device_name = self._batched.device.name
        else:
            if backend == "cpu":
                raycaster = MjLidarCPU
            elif backend == "gpu":
                from .gpu_lidar import build_gpu_raycaster
                raycaster = build_gpu_raycaster
            else:
                raise ValueError(f"Unknown LiDAR backend {backend!r}, choose gpu, gpu_optimized or cpu")
            # Robot meshes and housing occupy group 0, the world group 1.
            self.environment = raycaster(model, max_range, np.array([0, 1, 0, 0, 0, 0], dtype="u1"))
            self.robot = raycaster(model, max_range, np.array([1, 0, 0, 0, 0, 0], dtype="u1"))
            self.device_name = self.environment.device.name if backend == "gpu" else "CPU"
        self._xyz = np.empty((self.count, 3), dtype="<f4")
        self._pose_ns = np.empty(self.count, dtype=np.int64)
        self._ordinal = np.empty(self.count, dtype=np.int64)
        self.reset()

    def reset(self):
        self.cursor = 0
        self.emitted = 0
        self._last_stamp_ns = 0
        self._hits = 0
        self._pending_start = 0
        self._batch_deadline_ns = 0
        if self._batched is not None:
            self._batched.reset()
        self._rng = np.random.default_rng(self.seed)

    def _trace(self, data, start, count):
        index = start % len(self.angles)
        if index + count <= len(self.angles):
            angles = self.angles[index:index + count]
        else:
            angles = self.angles[(index + np.arange(count)) % len(self.angles)]
        pose = np.eye(4)
        pose[:3, 3] = data.site("lidar").xpos
        pose[:3, :3] = data.site("lidar").xmat.reshape(3, 3)
        theta, phi = angles.T
        self.environment.update(data)
        self.environment.trace_rays(pose, theta, phi)
        distance = self.environment.get_distances()
        valid = np.isfinite(distance) & (distance > 0) & (distance >= self.minimum) & (
            distance <= self.maximum)
        # A nearer robot hit suppresses the return even inside the blind zone.
        if valid.any():
            self.robot.update(data)
            self.robot.trace_rays(pose, theta[valid], phi[valid])
            blocked_at = self.robot.get_distances()
            valid[valid] = (blocked_at < 0) | (blocked_at > distance[valid])
        indices = np.flatnonzero(valid)
        xyz = self.environment.get_hit_points()[indices]
        return self._apply_noise(xyz, indices, distance[indices] if self.noise_std else None)

    def _apply_noise(self, xyz, indices, true_range):
        if self.noise_std:
            measured = true_range + self._rng.normal(0., self.noise_std, len(indices))
            keep = (measured > 0) & (measured >= self.minimum) & (measured <= self.maximum)
            xyz = xyz[keep] * (measured[keep] / true_range[keep])[:, None]
            indices = indices[keep]
        return np.ascontiguousarray(xyz, dtype="<f4"), indices

    def scan(self, data):
        if self._batched is None:
            xyz, _ = self._trace(data, self.cursor, self.count)
        else:
            # Offline callers may take a snapshot in the middle of a timed scan.
            self._flush_batch()
            self._batched.capture(data, self.angles, self.cursor, self.count)
            xyz, _ = self._apply_noise(*self._batched.trace())
        self.cursor = (self.cursor + self.count) % len(self.angles)
        return xyz

    def _complete_frame(self, frame_start):
        count = self._hits
        xyz = self._xyz[:count].copy()
        ordinal = self._ordinal[:count]
        # Divide the frame origin first to avoid multiplying absolute firing
        # numbers by 1e9 in int64 during long runs. Firing k (one-based) is
        # simulated at ceil(k * 1e9 / rate), within (start, end].
        origin_ns, remainder = divmod((frame_start + 1) * NANOSECONDS_PER_SECOND, self.rate)
        rel_ns = ((ordinal - frame_start) * NANOSECONDS_PER_SECOND + remainder + self.rate - 1) // self.rate
        first = int(rel_ns[0]) if count else int(remainder > 0)
        # Empirical intensity proxy: a half-strength return at 5 m, falling
        # with squared range, with no calibrated material/albedo model.
        intensity = np.rint(255. / (1. + np.sum(xyz * xyz, axis=1) / 25.)).astype(np.uint8)
        result = TimedScan(origin_ns + first, xyz, (rel_ns - first).astype(np.uint32),
                           intensity, (ordinal % 4).astype(np.uint8),
                           np.full(count, 0x10, dtype=np.uint8), self._pose_ns[ordinal - frame_start])
        self._hits = 0
        return result

    def _record(self, start, xyz, indices):
        out = slice(self._hits, self._hits + len(indices))
        self._xyz[out] = xyz
        self._ordinal[out] = start + indices
        self._hits += len(indices)

    def _flush_batch(self):
        if self._pending_start < self.emitted:
            xyz, indices = self._apply_noise(*self._batched.trace())
            self._record(self._pending_start, xyz, indices)
            self._pending_start = self.emitted

    def timed_scan(self, data, stamp_ns) -> TimedScan | None:
        """Trace this step's firings at its endpoint, splitting at scan boundaries."""
        if stamp_ns != self._last_stamp_ns + self.step_ns:
            raise ValueError("Timed scan requires each consecutive physics step")
        self._last_stamp_ns = stamp_ns
        due = stamp_ns * self.rate // NANOSECONDS_PER_SECOND
        frame = None
        while self.emitted < due:
            frame_start = self.emitted // self.count * self.count
            frame_end = frame_start + self.count
            end = min(due, frame_end)
            start = self.emitted
            count = end - start
            self._pose_ns[start - frame_start:end - frame_start] = stamp_ns
            if self._batched is None:
                self._record(start, *self._trace(data, start, count))
            else:
                if self._pending_start == start:
                    self._batch_deadline_ns = stamp_ns - self.step_ns + self._batch_ns
                self._batched.capture(data, self.angles, start, count)
            self.emitted = end
            if end == frame_end:
                if self._batched is not None:
                    self._flush_batch()
                frame = self._complete_frame(frame_start)
        # Even a step without firings can reach a pending window's deadline.
        if self._batched is not None and stamp_ns >= self._batch_deadline_ns:
            self._flush_batch()
        return frame
