"""Run the Go2 physics loop and publish its ROS 2 interfaces."""

from array import array
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from threading import Event

import numpy as np
from ament_index_python.packages import get_package_share_path
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from numpy.random import SeedSequence
from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.impl.implementation_singleton import rclpy_implementation
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock as ClockMsg
from sensor_msgs.msg import Imu, JointState, PointCloud2, PointField
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from .commands import CommandControl
from .ros_interface import NANOSECONDS_PER_SECOND, SimulationTimeline, pack_xyz, wall_time_ns
from .state_messages import (
    ImuMeasurementModel, LIDAR_FRAME, joint_state_message, mount_transforms,
    odometry_message, time_message, truth_transform,
)


STATE_PERIOD_NS = NANOSECONDS_PER_SECOND // 50
COMMAND_DEPTH = 10
MAX_STEPS_PER_CALLBACK = 4
DISCARD_LAG_NS = NANOSECONDS_PER_SECOND // 4
ENVIRONMENT_GROUP = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
DOWN = np.array([0.0, 0.0, -1.0])


def world_path(name, installed_worlds):
    requested = Path(name).expanduser()
    if name in ('flat', 'building', 'factory', 'two_floor_stairs', 'factory_with_stairs'):
        return installed_worlds / f'{name}.xml'
    if requested.is_absolute() and requested.suffix == '.xml' and requested.is_file():
        return requested.resolve()
    raise ValueError(f'Unknown world {name!r}. Choose flat, building, factory, two_floor_stairs, factory_with_stairs '
                     'or an absolute MJCF .xml path.')


def terrain_clearance(model, data, origin):
    """Distance from base origin to the first environment surface vertically below it."""
    import mujoco

    distance = mujoco.mj_ray(model, data, origin, DOWN, ENVIRONMENT_GROUP, True, -1, None)
    return distance if distance >= 0 else float('inf')


def sensor_noise_seeds(seed):
    """Return separate, reproducible SeedSequences for LiDAR and IMU noise."""
    return SeedSequence(seed).spawn(2)


class SimulationNode(Node):
    def __init__(self):
        super().__init__('go2_mujoco_sim')
        defaults = {
            'assets': os.environ.get('GO2_MUJOCO_ASSETS', ''),
            'world': 'flat',
            'spawn_x': Parameter.Type.DOUBLE,
            'spawn_y': Parameter.Type.DOUBLE,
            'spawn_z': Parameter.Type.DOUBLE,
            'spawn_yaw': Parameter.Type.DOUBLE,
            'robot_model': 'assembly',
            'collision_profile': 'full',
            'lidar': 'mid360',
            'lidar_backend': 'gpu',
            'lidar_batch_ms': 40,
            'controller': 'default',
            'gui': False,
            'gui_fps': 30,
            'gui_shadows': False,
            'demo_forward': False,
            'max_vx': 1.0,
            'max_vy': 0.6,
            'max_wz': 1.0,
            'command_timeout_sec': 0.5,
            'mount_xyz': Parameter.Type.DOUBLE_ARRAY,
            'mount_rpy': Parameter.Type.DOUBLE_ARRAY,
            'point_rate': 200_000,
            'scan_hz': 10,
            'min_range': 0.1,
            'max_range': 70.0,
            'sensor_mode': 'timed',
            'imu_frame': 'imu_link',
            'imu_offset': [0.011, 0.02329, -0.04412],
            'imu_rpy': [0.0, 0.0, 0.0],
            'imu_accel_unit': 'mps2',
            'gyro_bias': [0.0, 0.0, 0.0],
            'accel_bias': [0.0, 0.0, 0.0],
            'gyro_noise_std': [0.0, 0.0, 0.0],
            'accel_noise_std': [0.0, 0.0, 0.0],
            'sensor_seed': 0,
            'range_noise_std': 0.0,
            'publish_sensor_tf': True,
            'environment_sensors': False,
            'publish_ground_truth_tf': False,
        }
        config = {
            name: self.declare_parameter(
                name, default, ParameterDescriptor(read_only=True)
            ).value
            for name, default in defaults.items()
        }
        if config['gui_fps'] <= 0:
            raise ValueError('gui_fps must be a positive integer')
        if config['lidar'] != 'mid360':
            raise ValueError(f"Unsupported LiDAR {config['lidar']!r}; choose mid360")
        if config['robot_model'] not in ('assembly', 'stock'):
            raise ValueError(f"Unknown robot_model {config['robot_model']!r}; choose assembly or stock")
        if not config['assets']:
            raise ValueError('Set GO2_MUJOCO_ASSETS or pass the assets launch argument')

        from .core import Simulation
        from .physical_obstacles import DEFAULT_OBSTACLE_CAPACITY

        self._sensor_mode = config['sensor_mode']
        if self._sensor_mode not in ('timed', 'snapshot'):
            raise ValueError('sensor_mode must be timed or snapshot')
        lidar_seed, imu_seed = sensor_noise_seeds(config['sensor_seed'])
        self._imu_model = ImuMeasurementModel(
            config['imu_frame'], config['imu_accel_unit'],
            gyro_bias=config['gyro_bias'], accel_bias=config['accel_bias'],
            gyro_noise_std=config['gyro_noise_std'], accel_noise_std=config['accel_noise_std'],
            seed=imu_seed,
        )
        description = get_package_share_path('go2_mujoco_description')
        self._simulation = Simulation(
            Path(config['assets']).expanduser(),
            world_path(config['world'], description / 'worlds'),
            config['mount_xyz'],
            config['mount_rpy'],
            spawn_x=config['spawn_x'], spawn_y=config['spawn_y'],
            spawn_z=config['spawn_z'], spawn_yaw=config['spawn_yaw'],
            payload_dir=description / 'payload' if config['robot_model'] == 'assembly' else None,
            collision_profile=config['collision_profile'],
            point_rate=config['point_rate'],
            scan_hz=config['scan_hz'],
            min_range=config['min_range'],
            max_range=config['max_range'],
            range_noise_std=config['range_noise_std'], sensor_seed=lidar_seed,
            imu_offset=config['imu_offset'], imu_rpy=config['imu_rpy'], controller=config['controller'],
            lidar_backend=config['lidar_backend'], lidar_batch_ms=config['lidar_batch_ms'],
            obstacle_capacity=DEFAULT_OBSTACLE_CAPACITY if config['gui'] else 0,
        )
        self._timeline = SimulationTimeline(config['scan_hz'], self._simulation.step_ns)
        model = self._simulation.model
        self._joint_names = [model.joint(int(joint_id)).name for joint_id in model.actuator_trnid[:, 0]]
        self._commands = CommandControl(
            (config['max_vx'], config['max_vy'], config['max_wz']),
            config['command_timeout_sec'], config['demo_forward'],
        )
        self._command_subscription = self.create_subscription(
            Twist, '/cmd_vel', self._receive_command,
            QoSProfile(depth=COMMAND_DEPTH, reliability=ReliabilityPolicy.RELIABLE),
        )
        self._viewer = None
        # The window publishes complete immutable layouts. The physics thread needs only
        # the most recent one, even if many mouse movements arrive between two steps.
        self._obstacle_edits = deque(maxlen=1)

        self._clock_publisher = self.create_publisher(
            ClockMsg, '/clock', QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        )
        cloud_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        self._cloud_publisher = self.create_publisher(PointCloud2, '/livox/points', cloud_qos)
        if self._sensor_mode == 'timed':
            from livox_ros_driver2.msg import CustomMsg
            self._custom_publisher = self.create_publisher(CustomMsg, '/livox/lidar', cloud_qos)
        self._imu_publisher = self.create_publisher(
            Imu, '/livox/imu', QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        )
        self._odom_publisher = self.create_publisher(Odometry, '/ground_truth/odom', 10)
        self._joint_publisher = self.create_publisher(JointState, '/joint_states', 10)
        if config['environment_sensors'] and config['robot_model'] == 'assembly':
            from geometry_msgs.msg import PoseArray
            from .probes import attach_probes
            gas = self.create_publisher(PoseArray, '~/gas_poses', 1)
            wind = self.create_publisher(Odometry, '~/wind_odom', 1)
            attach_probes(self._simulation, gas.publish, wind.publish)
        self._point_fields = [
            PointField(name=axis, offset=4 * index, datatype=PointField.FLOAT32, count=1)
            for index, axis in enumerate(('x', 'y', 'z'))
        ]
        self._configure_transforms(model, config)
        self.create_service(Trigger, '~/pause', self._pause)
        self.create_service(Trigger, '~/resume', self._resume)
        self.create_service(Trigger, '~/reset', self._reset)
        self._publish_clock(0)
        if config['gui']:
            from .render_window import SimulationWindow

            self._viewer = SimulationWindow(model, self._simulation.data, config['gui_fps'],
                                            shadows=config['gui_shadows'],
                                            physical_obstacles=self._simulation.physical_obstacles,
                                            on_obstacles_changed=self._obstacle_edits.append)
        self._next_step_ns = wall_time_ns() + self._timeline.step_ns
        self.create_timer(self._timeline.step_ns / NANOSECONDS_PER_SECOND, self._tick,
                          clock=Clock(clock_type=ClockType.STEADY_TIME))
        backend = config['lidar_backend']
        device = self._simulation.lidar.device_name
        self.get_logger().info(
            f"Go2 simulation ready on world {config['world']} | model {config['robot_model']} | "
            f"contacts {config['collision_profile']} | MID360 {backend} ({device}) | MuJoCo physics CPU"
        )

    def run(self, executor):
        if self._viewer is None:
            executor.spin()
            return

        stop = Event()

        def spin_simulation():
            while not stop.is_set() and rclpy.ok():
                executor.spin_once(timeout_sec=0.1)

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='simulation') as worker:
            simulation = worker.submit(spin_simulation)
            try:
                self._viewer.run(lambda: rclpy.ok() and not simulation.done())
            finally:
                stop.set()
            simulation.result()

    def _configure_transforms(self, model, config):
        # Validate the IMU frame against the compiled sites even with an external TF owner.
        mounts = mount_transforms(model, config['imu_frame'])
        if config.get('environment_sensors') and config['robot_model'] == 'assembly':
            from .probes import probe_transforms
            probes = probe_transforms(model)
            if any(probe.child_frame_id == config['imu_frame'] for probe in probes):
                raise ValueError('imu_frame must not alias a gas or wind sensor frame')
            mounts.extend(probes)
        if config['publish_sensor_tf']:
            self._transforms = StaticTransformBroadcaster(self)
            self._transforms.sendTransform(mounts)
        self._truth_broadcaster = TransformBroadcaster(self) if config['publish_ground_truth_tf'] else None

    def _receive_command(self, message):
        if not self._timeline.paused:
            self._commands.receive(message, self._timeline.steps * self._timeline.step_ns)

    def _drain_command_queue(self):
        # In the single-threaded executor this service owns the reader for the
        # duration of the drain. Twist has no source stamp: an in-flight sample
        # reaching DDS after the drain belongs to the new receipt interval.
        sub = self._command_subscription
        with sub.handle:
            for _ in range(COMMAND_DEPTH):
                if sub.handle.take_message(sub.msg_type, sub.raw) is None:
                    break

    def _publish_clock(self, stamp_ns):
        self._clock_publisher.publish(ClockMsg(clock=time_message(stamp_ns)))

    def _publish_cloud(self, stamp_ns, points):
        message = PointCloud2(height=1, width=len(points), fields=self._point_fields,
                              is_bigendian=False, point_step=12, row_step=len(points) * 12,
                              is_dense=True, data=array('B', pack_xyz(points)))
        message.header.frame_id = LIDAR_FRAME
        message.header.stamp = time_message(stamp_ns)
        self._cloud_publisher.publish(message)

    def _publish_timed_cloud(self, scan):
        from .livox_messages import make_serialized_clouds

        cloud, custom_cdr = make_serialized_clouds(scan, LIDAR_FRAME)
        self._cloud_publisher.publish(cloud)
        self._custom_publisher.publish(custom_cdr)

    def _publish_sensors(self, tick):
        sim = self._simulation
        if self._sensor_mode == 'timed':
            scan = sim.timed_scan(tick.stamp_ns)
            if scan is not None and len(scan.xyz) > 0:
                self._publish_timed_cloud(scan)
        elif tick.publish_cloud:
            self._publish_cloud(tick.stamp_ns, sim.scan())

        imu = sim.imu_sample(tick.stamp_ns)
        if imu is not None:
            self._imu_publisher.publish(self._imu_model.message(*imu))

        if tick.stamp_ns % STATE_PERIOD_NS == 0:
            self._joint_publisher.publish(joint_state_message(tick.stamp_ns, self._joint_names, sim.data))
            odom = odometry_message(tick.stamp_ns, sim.data)
            self._odom_publisher.publish(odom)
            if self._truth_broadcaster is not None:
                self._truth_broadcaster.sendTransform(truth_transform(odom))

    def _tick(self):
        if self._obstacle_edits:
            self._simulation.set_obstacles(self._obstacle_edits.popleft())
        if self._timeline.paused:
            return
        # Humble timers coalesce missed wakeups. Count complete fixed steps
        # against absolute elapsed time without advancing past this callback.
        start = wall_time_ns()
        step_ns = self._timeline.step_ns
        if start - self._next_step_ns >= DISCARD_LAG_NS:
            self._next_step_ns = start
        due = min(MAX_STEPS_PER_CALLBACK, 1 + (start - self._next_step_ns) // step_ns)
        for _ in range(due):
            self._advance_physics()
            self._next_step_ns += step_ns
            # A slow scan or publish yields to queued services and commands.
            if wall_time_ns() - start >= step_ns:
                break

    def _advance_physics(self):
        tick = self._timeline.advance()
        was_fallen = self._commands.fallen
        base_pose = self._simulation.data.qpos[:7]
        clearance = terrain_clearance(self._simulation.model, self._simulation.data, base_pose[:3])
        command = self._commands.select(tick.stamp_ns - self._timeline.step_ns, clearance, base_pose[3:])
        if self._commands.fallen and not was_fallen:
            self.get_logger().error('Go2 fall detected. Command held at zero until reset.')
        self._simulation.step(command)
        if tick.publish_clock:
            self._publish_clock(tick.stamp_ns)
        self._publish_sensors(tick)
        if self._viewer is not None:
            self._viewer.snapshots.publish(self._simulation.data)

    def _pause(self, _request, response):
        self._commands.clear()
        self._timeline.paused = True
        response.success = True
        response.message = 'Simulation paused'
        return response

    def _resume(self, _request, response):
        if self._timeline.paused:
            self._commands.clear()
            self._drain_command_queue()
            self._next_step_ns = wall_time_ns() + self._timeline.step_ns
        self._timeline.paused = False
        response.success = True
        response.message = 'Simulation resumed'
        return response

    def _reset(self, _request, response):
        self._simulation.reset()
        if self._viewer is not None:
            self._viewer.snapshots.publish(self._simulation.data)
        self._timeline.reset()
        self._imu_model.reset()
        self._commands.reset()
        self._drain_command_queue()
        self._publish_clock(0)
        self._next_step_ns = wall_time_ns() + self._timeline.step_ns
        response.success = True
        response.message = 'Simulation reset'
        return response

    def destroy_node(self):
        if self._viewer is not None:
            self._viewer.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    executor = SingleThreadedExecutor()
    try:
        node = SimulationNode()
        executor.add_node(node)
        node.run(executor)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except (rclpy_implementation.RCLError, rclpy_implementation.InvalidHandle):
        if rclpy.ok():
            raise
    finally:
        executor.shutdown()
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
