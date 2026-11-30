#!/usr/bin/env python3
"""Publish Go2 base localization and correctly framed Funny non-ground points for navigation."""

import numpy as np
from scipy.spatial.transform import Rotation
from geometry_msgs.msg import Point, Quaternion, TransformStamped, Vector3
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2


def xyz(vector):
    return np.array([vector.x, vector.y, vector.z])


def rotation(q):
    return Rotation.from_quat([q.x, q.y, q.z, q.w])


def vector(values, cls=Vector3):
    return cls(x=float(values[0]), y=float(values[1]), z=float(values[2]))


def cross_matrix(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def transformed_covariance(values, jacobian):
    covariance = np.asarray(values).reshape(6, 6)
    return (jacobian @ covariance @ jacobian.T).ravel().tolist()


def base_odometry(msg, base_from_chip, base_from_lidar_quat, base_frame):
    """Compose T_map_chip with T_chip_base and shift twist to the base origin."""
    arm = xyz(base_from_chip.translation)
    mount = rotation(base_from_chip.rotation)
    lidar = rotation(base_from_lidar_quat)
    attitude = rotation(msg.pose.pose.orientation) * mount.inv()
    arm_in_map = attitude.apply(arm)
    position = xyz(msg.pose.pose.position) - arm_in_map
    # Funny sends R_map_chip.T @ V_map and angular rate expressed in lidar axes.
    omega = lidar.apply(xyz(msg.twist.twist.angular))
    velocity = mount.apply(xyz(msg.twist.twist.linear)) - np.cross(omega, arm)
    if not np.isfinite(np.concatenate((position, velocity, omega))).all():
        raise ValueError("non-finite localization state")

    out = Odometry(header=msg.header, child_frame_id=base_frame)
    out.pose.pose.position = vector(position, Point)
    qx, qy, qz, qw = attitude.as_quat()
    out.pose.pose.orientation = Quaternion(x=qx, y=qy, z=qz, w=qw)
    out.twist.twist.linear, out.twist.twist.angular = vector(velocity), vector(omega)
    pose_jacobian = np.eye(6)
    pose_jacobian[:3, 3:] = cross_matrix(arm_in_map)
    out.pose.covariance = transformed_covariance(msg.pose.covariance, pose_jacobian)
    twist_jacobian = np.zeros((6, 6))
    twist_jacobian[:3, :3] = mount.as_matrix()
    twist_jacobian[:3, 3:] = cross_matrix(arm) @ lidar.as_matrix()
    twist_jacobian[3:, 3:] = lidar.as_matrix()
    out.twist.covariance = transformed_covariance(msg.twist.covariance, twist_jacobian)

    tf = TransformStamped(header=msg.header, child_frame_id=base_frame)
    tf.transform.translation, tf.transform.rotation = vector(position), out.pose.pose.orientation
    return out, tf


def corrected_cloud(cloud, chip_frame):
    # The original projector deskews into the IMU frame, then copies the lidar header.
    cloud.header.frame_id = chip_frame
    return cloud


def main():
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

    rclpy.init()
    node = rclpy.create_node("go2_navigation_base_state")
    base = node.declare_parameter("base_frame", "base_link").value
    chip = node.declare_parameter("imu_frame", "imu_link").value
    lidar = node.declare_parameter("lidar_frame", "livox_frame").value
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    broadcaster = TransformBroadcaster(node)
    odom = node.create_publisher(Odometry, "/funny_odom", 10)
    points = node.create_publisher(PointCloud2, "/livox/non_ground", 5)

    def receive_state(msg):
        if (msg.header.frame_id, msg.child_frame_id) != ("map", "funny_imu"):
            node.get_logger().error("Expected map -> funny_imu source odometry", throttle_duration_sec=5.)
            return
        try:
            mount = buffer.lookup_transform(base, chip, Time()).transform
            laser = buffer.lookup_transform(base, lidar, Time()).transform
            state, tf = base_odometry(msg, mount, laser.rotation, base)
        except (TransformException, ValueError) as error:
            node.get_logger().warning(str(error), throttle_duration_sec=2.)
            return
        broadcaster.sendTransform(tf)
        odom.publish(state)

    node.create_subscription(Odometry, "/go2/chip_odom", receive_state, 10)
    node.create_subscription(PointCloud2, "/go2/chip_non_ground",
                             lambda cloud: points.publish(corrected_cloud(cloud, chip)), 5)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        listener.unregister()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
