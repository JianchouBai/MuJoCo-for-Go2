"""ROS representations of the simulated IMU and robot state."""

import numpy as np
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point, Quaternion, TransformStamped, Vector3
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, JointState

from .ros_interface import stamp_parts


LIDAR_FRAME = 'livox_frame'
STANDARD_GRAVITY = 9.80665


def time_message(stamp_ns):
    seconds, nanoseconds = stamp_parts(stamp_ns)
    return Time(sec=int(seconds), nanosec=int(nanoseconds))


def vector3(values):
    x, y, z = map(float, values)
    return Vector3(x=x, y=y, z=z)


def quaternion(wxyz):
    w, x, y, z = map(float, wxyz)
    return Quaternion(x=x, y=y, z=z, w=w)


class ImuMeasurementModel:
    """Per-axis additive bias and Gaussian sample noise, configured in SI units."""

    def __init__(self, frame, accel_unit='mps2', gyro_bias=(0., 0., 0.), accel_bias=(0., 0., 0.),
                 gyro_noise_std=(0., 0., 0.), accel_noise_std=(0., 0., 0.), seed=0):
        if accel_unit not in ('mps2', 'g'):
            raise ValueError('imu_accel_unit must be mps2 or g')
        self.frame = frame
        self.scale = 1. if accel_unit == 'mps2' else 1. / STANDARD_GRAVITY
        self.bias = np.array([gyro_bias, accel_bias], dtype=float)
        self.noise = np.array([gyro_noise_std, accel_noise_std], dtype=float)
        if any(v.shape != (2, 3) or not np.isfinite(v).all() for v in (self.bias, self.noise)):
            raise ValueError('IMU bias and noise parameters each need three finite axis values')
        if np.any(self.noise < 0):
            raise ValueError('IMU noise standard deviation must be nonnegative')
        self.gyro_covariance = np.diag(np.square(self.noise[0])).ravel().tolist()
        self.accel_covariance = np.diag(np.square(self.noise[1] * self.scale)).ravel().tolist()
        self.has_noise = self.noise.any()
        self.seed = seed
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)

    def message(self, stamp_ns, gyro, accel):
        values = self.bias + (gyro, accel)
        if self.has_noise:
            values += self.rng.normal(scale=self.noise)
        msg = Imu()
        msg.header.frame_id = self.frame
        msg.header.stamp = time_message(stamp_ns)
        msg.orientation_covariance[0] = -1.
        msg.angular_velocity = vector3(values[0])
        msg.linear_acceleration = vector3(values[1] * self.scale)
        msg.angular_velocity_covariance = self.gyro_covariance
        msg.linear_acceleration_covariance = self.accel_covariance
        return msg


def joint_state_message(stamp_ns, joint_names, data):
    # The controller validates these joint and DOF indices against the actuators on startup.
    msg = JointState()
    msg.header.stamp = time_message(stamp_ns)
    msg.name = joint_names
    msg.position = data.qpos[7:19].astype(float).tolist()
    msg.velocity = data.qvel[6:18].astype(float).tolist()
    msg.effort = data.qfrc_actuator[6:18].astype(float).tolist()
    return msg


def odometry_message(stamp_ns, data):
    msg = Odometry()
    msg.header.frame_id = 'ground_truth/odom'
    msg.child_frame_id = 'base_link'
    msg.header.stamp = time_message(stamp_ns)
    x, y, z = map(float, data.qpos[:3])
    msg.pose.pose.position = Point(x=x, y=y, z=z)
    msg.pose.pose.orientation = quaternion(data.qpos[3:7])
    # MuJoCo free-joint qvel uses global origin velocity and local angular velocity.
    base_to_world = data.body('base').xmat.reshape(3, 3)
    msg.twist.twist.linear = vector3(base_to_world.T @ data.qvel[:3])
    msg.twist.twist.angular = vector3(data.qvel[3:6])
    return msg


def truth_transform(odom):
    msg = TransformStamped()
    msg.header = odom.header
    # A separate child allows localization to own its normal odom -> base_link edge.
    msg.child_frame_id = 'ground_truth/base_link'
    pose = odom.pose.pose
    msg.transform.translation = Vector3(x=pose.position.x, y=pose.position.y, z=pose.position.z)
    msg.transform.rotation = pose.orientation
    return msg


def _site_pose_in_base(model, site):
    """Compose the compiled fixed-body mount chain in the base reference frame."""
    import mujoco

    pos, quat = site.pos, site.quat
    body_id = getattr(site, 'bodyid', None)
    while body_id is not None:
        body = model.body(int(np.asarray(body_id).item()))
        if body.name == 'base':
            break
        if body.id == 0 or body.jntnum.item() != 0:
            raise ValueError(f'Static sensor site {site.name!r} must be rigidly attached to base')
        parent_pos, parent_quat = np.empty(3), np.empty(4)
        mujoco.mju_mulPose(parent_pos, parent_quat, body.pos, body.quat, pos, quat)
        pos, quat = parent_pos, parent_quat
        body_id = body.parentid
    return pos, quat


def mount_transforms(model, imu_frame):
    import mujoco

    if not imu_frame or imu_frame.startswith('/') or imu_frame in (
        'base_link', 'ground_truth/odom', 'ground_truth/base_link',
    ):
        raise ValueError(f'Invalid imu_frame {imu_frame!r}')
    lidar_pos, lidar_quat = _site_pose_in_base(model, model.site('lidar'))
    chip_pos, chip_quat = _site_pose_in_base(model, model.site('mid360_imu'))
    mount = TransformStamped()
    mount.header.frame_id = 'base_link'
    mount.child_frame_id = LIDAR_FRAME
    mount.transform.translation = vector3(lidar_pos)
    mount.transform.rotation = quaternion(lidar_quat)

    # Express the chip's pose relative to the aperture.
    inverse_pos, inverse_quat = np.empty(3), np.empty(4)
    pos, quat = np.empty(3), np.empty(4)
    mujoco.mju_negPose(inverse_pos, inverse_quat, lidar_pos, lidar_quat)
    mujoco.mju_mulPose(pos, quat, inverse_pos, inverse_quat, chip_pos, chip_quat)
    if imu_frame == LIDAR_FRAME:
        if not (np.allclose(pos, 0., atol=1e-12) and np.allclose(quat[1:], 0., atol=1e-12)):
            raise ValueError('imu_frame=livox_frame requires coincident and aligned IMU and LiDAR sites')
        return [mount]

    imu = TransformStamped()
    imu.header.frame_id = LIDAR_FRAME
    imu.child_frame_id = imu_frame
    imu.transform.translation = vector3(pos)
    imu.transform.rotation = quaternion(quat)
    return [mount, imu]
