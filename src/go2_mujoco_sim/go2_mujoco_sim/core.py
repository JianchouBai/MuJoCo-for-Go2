"""One Go2 physics model with the selected deployed policy and a 20 ms policy period."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .controller import Go2Controller
from .extensions import SiteSensors
from .lidar import Mid360, TimedScan
from .payload import add_payload, rpy_quat, vector3
from .physical_obstacles import PhysicalObstacles, add_obstacle_bodies
from .robot_collision import configure_robot_collisions
from .ros_interface import STEP_NS


def _set_spawn_pose(model, x, y, z, yaw):
    home = model.key("home").qpos
    for axis, value in enumerate((x, y, z)):
        if value is not None:
            if not np.isfinite(value):
                raise ValueError(f"spawn_{'xyz'[axis]} must be finite")
            home[axis] = value
    if yaw is not None:
        if not np.isfinite(yaw):
            raise ValueError("spawn_yaw must be finite")
        # Rotate about world Z so a custom home's roll and pitch survive the heading override.
        orientation = home[3:7].copy()
        w, qx, qy, qz = orientation
        heading = np.arctan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        half_turn = (yaw - heading) / 2
        turn = [np.cos(half_turn), 0., 0., np.sin(half_turn)]
        mujoco.mju_mulQuat(home[3:7], turn, orientation)


class Simulation:
    def __init__(self, assets: Path, world: Path, mount_xyz=None, mount_rpy=None, *,
                 point_rate=200000, scan_hz=10, min_range=0.1, max_range=70.0,
                 imu_offset=(.011, .02329, -.04412), imu_rpy=(0, 0, 0),
                 range_noise_std=0., sensor_seed=0, controller="default", lidar_backend="cpu",
                 lidar_batch_ms=40, payload_dir=None, obstacle_capacity=0, collision_profile="full",
                 spawn_x=None, spawn_y=None, spawn_z=None, spawn_yaw=None):
        assets = Path(assets).resolve()
        xml = ET.parse(world)
        include = xml.find("include[@file='models/unitree_go2/go2_mjx.xml']")
        if include is None:
            raise ValueError("World must include the fixed Go2 model")
        robot_path = assets / include.get("file")
        include.set("file", str(robot_path))
        for mesh in xml.findall("asset/mesh[@file]"):
            uri = mesh.get("file")
            if uri.startswith("package://"):
                from ament_index_python.packages import get_package_share_path

                package, path = uri.removeprefix("package://").split("/", 1)
                mesh.set("file", str(get_package_share_path(package) / path))
        if payload_dir is not None:
            add_payload(xml.getroot(), include, robot_path, payload_dir, mount_xyz, mount_rpy)
        spec = mujoco.MjSpec.from_string(ET.tostring(xml.getroot(), encoding="unicode"))
        site = spec.site("lidar")
        if payload_dir is None:
            position = vector3((.19, 0, .12) if mount_xyz is None else mount_xyz, "Mount XYZ")
            quat = rpy_quat((0, 0, 0) if mount_rpy is None else mount_rpy)
            site.pos, site.quat = position, quat
            mount_body = spec.body("base")
        else:
            position, quat = np.array(site.pos), np.array(site.quat)
            mount_body = spec.body("mid360")
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quat)
        if payload_dir is None:
            # Locate the stock proxy housing below the aperture in the mounted sensor frame.
            housing = dict(type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                           pos=position - 0.04 * rotation.reshape(3, 3)[:, 2], quat=quat,
                           size=[0.032, 0.026, 0])
            mount_body.add_geom(name="lidar_housing", **housing, group=0, contype=0, conaffinity=0,
                                mass=0, rgba=[0.22, 0.27, 0.32, 1])
        offset = np.asarray(imu_offset, dtype=float)
        imu_angles = np.asarray(imu_rpy, dtype=float)
        if offset.shape != (3,) or imu_angles.shape != (3,) or not np.isfinite([offset, imu_angles]).all():
            raise ValueError("IMU offset and RPY must each contain three finite numbers")
        relative_quat = np.empty(4)
        mujoco.mju_euler2Quat(relative_quat, imu_angles, "XYZ")
        imu_quat = np.empty(4)
        mujoco.mju_mulQuat(imu_quat, quat, relative_quat)
        mount_body.add_site(name="mid360_imu", pos=position + rotation.reshape(3, 3) @ offset,
                            quat=imu_quat, size=[.002, 0, 0])
        for name, kind in (("mid360_gyro", mujoco.mjtSensor.mjSENS_GYRO),
                           ("mid360_accel", mujoco.mjtSensor.mjSENS_ACCELEROMETER)):
            spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="mid360_imu")
        if obstacle_capacity:
            add_obstacle_bodies(spec, obstacle_capacity)
        configure_robot_collisions(spec, collision_profile)
        if payload_dir is None and collision_profile == "full":
            mount_body.add_geom(name="col_lidar_housing", **housing, group=3, contype=2,
                                conaffinity=1, mass=0)
        self.model = spec.compile()
        self._obstacles = ()
        self._apply_torque = None
        if controller == "default":
            if self.model.opt.timestep != 0.004:
                raise ValueError(f"Go2 default policy requires timestep 0.004 s, got {self.model.opt.timestep} s")
            self.controller = Go2Controller(self.model, assets / "examples/onnx/go2_policy.onnx")
            self.step_ns = STEP_NS
            self._first_update = 0
        elif controller == "terrain":
            from .terrain_controller import TerrainController, configure_terrain_model
            policy = assets / "go2_rl_lab/policy.onnx"
            if not policy.is_file():
                raise FileNotFoundError(f"Terrain policy missing: {policy}. Run python3 tools/terrain_policy/fetch.py")
            configure_terrain_model(self.model)
            self.controller = TerrainController(self.model, policy)
            self.step_ns = 5_000_000
            self._apply_torque = self.controller.apply
            self._first_update = 4
        else:
            raise ValueError(f"Unknown Go2 controller {controller!r}; choose default or terrain")
        _set_spawn_pose(self.model, spawn_x, spawn_y, spawn_z, spawn_yaw)
        self.physical_obstacles = (PhysicalObstacles(self.model, obstacle_capacity, max_range=max_range)
                                   if obstacle_capacity else None)
        self.decimation = 20_000_000 // self.step_ns
        self.data = mujoco.MjData(self.model)
        self.extensions = SiteSensors(self.model, self.step_ns)
        self.lidar = Mid360(self.model, assets / "src/mujoco_lidar/scan_mode/mid360.npy",
                            point_rate, scan_hz, min_range, max_range, range_noise_std, sensor_seed,
                            step_ns=self.step_ns, backend=lidar_backend, lidar_batch_ms=lidar_batch_ms)
        self.reset()

    def set_obstacles(self, obstacles):
        """Apply a complete editor layout on the physics thread, between steps."""
        layout = tuple(obstacles)
        if self.physical_obstacles is None:
            if layout:
                raise ValueError("Set obstacle_capacity when creating a simulation with editable obstacles")
            return
        self.physical_obstacles.apply(self.data, layout)
        self._obstacles = layout
        mujoco.mj_forward(self.model, self.data)

    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        if self.physical_obstacles is not None:
            self.physical_obstacles.apply(self.data, self._obstacles)
        self.controller.reset()
        self.lidar.reset()
        self.steps = 0
        mujoco.mj_forward(self.model, self.data)

        self._imu_time = 0
        self._imu_previous = self._imu_readings()
        self._next_imu_ns = 5_000_000
        self.extensions.reset()

    def step(self, command):
        command = np.asarray(command, dtype=np.float32)
        if command.shape != (3,) or not np.isfinite(command).all():
            raise ValueError("Go2 command must contain finite (vx, vy, wz)")
        if self.steps >= self._first_update and self.steps % self.decimation == 0:
            self.controller.update(self.data, command)
        if self._apply_torque is not None:
            self._apply_torque(self.data)
        mujoco.mj_step(self.model, self.data)
        # mj_step integrates qpos last. Refresh pose, BVHs and observations at the
        # new simulated time before a raycast, viewer sync or policy observation.
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        self.extensions.sample(self.data, self.steps)

    def scan(self):
        return self.lidar.scan(self.data)

    def timed_scan(self, stamp_ns: int) -> TimedScan | None:
        return self.lidar.timed_scan(self.data, stamp_ns)

    def _imu_readings(self):
        return np.stack((self.data.sensor("mid360_gyro").data, self.data.sensor("mid360_accel").data))

    def imu_sample(self, stamp_ns: int) -> tuple[int, np.ndarray, np.ndarray] | None:
        if stamp_ns != self._imu_time + self.step_ns:
            raise ValueError("IMU sampling requires each consecutive physics step")
        current = self._imu_readings()
        sample = None
        if self._next_imu_ns <= stamp_ns:
            fraction = (self._next_imu_ns - self._imu_time) / self.step_ns
            gyro, accel = self._imu_previous + fraction * (current - self._imu_previous)
            sample = self._next_imu_ns, gyro, accel
            self._next_imu_ns += 5_000_000
        self._imu_time = stamp_ns
        self._imu_previous = current
        return sample
