"""Independent ROS gas and anemometer drivers for the recorded Factory F4 field."""
import math
import sys

from gaden_msgs.srv import GasPosition, WindPosition
from geometry_msgs.msg import PoseArray
import mujoco
from nav_msgs.msg import Odometry
import numpy as np
from olfaction_msgs.msg import Anemometer, GasSensor
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Header, UInt64

from .probes import GAS_SITES, PERIOD_NS, WIND_SITE


# The factory body in both factory worlds has identity rotation. The F4
# occupancy grid-extent header is in the original factory coordinates.
FACTORY_ORIGIN = np.array([-93., -82., 0.])
FIELD_MAX = np.array([186., 164., 9.])


def field_request(service, poses):
    count = 2 if service is GasPosition else 1
    if len(poses) != count:
        raise ValueError(f'expected {count} sensor positions')
    points = np.array([(p.position.x, p.position.y, p.position.z) for p in poses]) - FACTORY_ORIGIN
    if not ((points >= 0.) & (points < FIELD_MAX)).all():
        raise ValueError('probe outside the F4 field')
    return service.Request(x=points[:, 0].tolist(), y=points[:, 1].tolist(), z=points[:, 2].tolist())


def gas_readings(stamp, response):
    if not response.gas_type or len(response.positions) != len(GAS_SITES):
        raise ValueError('missing gas species or left/right sample')
    readings = []
    for name, cell in zip(GAS_SITES, response.positions):
        values = cell.concentration
        if len(values) != len(response.gas_type) or not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError('invalid gas concentrations')
        readings.append(GasSensor(header=Header(stamp=stamp, frame_id=name),
                                  raw=math.fsum(values), raw_units=GasSensor.UNITS_PPM))
    return readings


def wind_reading(odom, response):
    components = (response.u, response.v, response.w)
    if any(len(v) != 1 or not math.isfinite(v[0]) for v in components):
        raise ValueError('expected one finite three-dimensional wind vector')
    q = odom.pose.pose.orientation
    quat = np.array([q.w, q.x, q.y, q.z])
    vel = odom.twist.twist.linear
    if not math.isclose(np.linalg.norm(quat), 1., abs_tol=1e-6):
        raise ValueError('invalid wind sensor orientation')
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quat)
    # The service returns world flow. The anemometer reports where the
    # apparent flow comes FROM in its own horizontal plane (+X forward, +Y left).
    flow = rotation.reshape(3, 3).T @ np.array([v[0] for v in components])
    x, y = flow[0] - vel.x, flow[1] - vel.y
    speed = math.hypot(x, y)
    if not math.isfinite(speed):
        raise ValueError('invalid sensor velocity')
    direction = math.atan2(-y, -x) if speed > 1e-9 else 0.
    return Anemometer(header=Header(stamp=odom.header.stamp, frame_id=WIND_SITE),
                      sensor_label=WIND_SITE, wind_speed=speed, wind_direction=direction)


def in_frame(stamp_ns, now_ns):
    return stamp_ns <= now_ns and stamp_ns // PERIOD_NS == now_ns // PERIOD_NS


class FieldSensor(Node):
    """Keep at most one query outstanding and discard it on playback rollover."""

    def __init__(self, kind):
        super().__init__(kind + '_sensor')
        self.is_gas = kind == 'gas'
        if self.is_gas:
            self.outputs = [self.create_publisher(GasSensor, '/gas/' + side, 5)
                            for side in ('left', 'right')]
            self.client = self.create_client(GasPosition, '/odor_value')
            self.create_subscription(PoseArray, '/go2_mujoco_sim/gas_poses', self.receive, 1)
        else:
            self.outputs = [self.create_publisher(Anemometer, '/wind', 5)]
            self.client = self.create_client(WindPosition, '/wind_value')
            self.create_subscription(Odometry, '/go2_mujoco_sim/wind_odom', self.receive, 1)
        self.sample = self.future = self.loaded_step = None
        self.create_subscription(UInt64, '/gaden_player/playback_step', self.loaded, 1)
        self.status = None
        self.report(f'Waiting for probe poses and {self.client.srv_name}')
        # Use ROS time so pause/resume and reset follow the simulator. The
        # pose can arrive just before its /clock tick on a different DDS path.
        self.create_timer(.01, self.poll)

    def loaded(self, msg):
        self.loaded_step = msg.data

    def report(self, status):
        if self.status != status:
            self.get_logger().info(status)
            self.status = status

    def clear(self):
        if self.future is not None and not self.future.done():
            self.client.remove_pending_request(self.future)
            self.future.cancel()
        self.sample = self.future = None

    def receive(self, msg):
        self.clear()
        if msg.header.frame_id != 'ground_truth/odom' or (
                not self.is_gas and msg.child_frame_id != WIND_SITE):
            self.report('Ignoring unexpected probe frame')
            return
        self.sample = msg
        self.stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec

    def poll(self):
        if self.sample is None:
            return
        now = self.get_clock().now().nanoseconds
        if 0 < self.stamp_ns - now <= 30_000_000:
            return
        if not in_frame(self.stamp_ns, now):
            self.clear()
            self.report('Discarding stale sample after a clock jump or frame change')
            return
        try:
            if self.future is None:
                if not self.client.service_is_ready():
                    self.report(f'Waiting for {self.client.srv_name}')
                    self.clear()
                    return
                if self.loaded_step != self.stamp_ns // PERIOD_NS:
                    self.report('Waiting for matching /gaden_player/playback_step')
                    return
                poses = self.sample.poses if self.is_gas else [self.sample.pose.pose]
                request = field_request(self.client.srv_type, poses)
                self.future = self.client.call_async(request)
                return
            if not self.future.done():
                return
            response = self.future.result()
            messages = (gas_readings(self.sample.header.stamp, response) if self.is_gas
                        else [wind_reading(self.sample, response)])
        except (RuntimeError, ValueError, OverflowError) as error:
            self.report(f'Dropping sample: {error}')
        else:
            for publisher, message in zip(self.outputs, messages):
                publisher.publish(message)
            self.report(f'Receiving {self.client.srv_name} at simulated probe positions')
        self.clear()


def main():
    kind = sys.argv[1]
    if kind not in ('gas', 'wind'):
        raise ValueError('select gas or wind')
    rclpy.init()
    node = FieldSensor(kind)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
