"""Rigid-body conversions from Funny chip localization to Go2 navigation."""

from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from geometry_msgs.msg import Point, Quaternion, Transform, Vector3
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS / "nav"))
sys.path.insert(0, str(TOOLS / "slam"))
from base_state import base_odometry, corrected_cloud
from funny import node_command


def quat(rotation):
    return Quaternion(**dict(zip(("x", "y", "z", "w"), rotation.as_quat())))


def xyz(v):
    return np.array([v.x, v.y, v.z])


def vec(values, cls=Vector3):
    return cls(**dict(zip(("x", "y", "z"), map(float, values))))


def test_chip_lever_arm_and_mixed_twist_axes():
    r = np.array([.201, .02329, .07588])
    chip_mount = Rotation.from_euler("zx", [45., 20.], degrees=True)
    lidar_mount = Rotation.from_euler("y", -19., degrees=True)
    base_pose = Rotation.from_euler("zy", [93., 13.], degrees=True)
    base_pos = np.array([1., -2., .28])
    base_velocity = np.array([.2, -.3, .15])
    omega = np.array([.1, -.6, .9])
    msg = Odometry()
    msg.header.frame_id, msg.child_frame_id = "map", "funny_imu"
    msg.header.stamp.sec, msg.header.stamp.nanosec = 3, 55000
    msg.pose.pose.position = vec(base_pos + base_pose.apply(r), Point)
    msg.pose.pose.orientation = quat(base_pose * chip_mount)
    msg.twist.twist.linear = vec(chip_mount.inv().apply(base_velocity + np.cross(omega, r)))
    msg.twist.twist.angular = vec(lidar_mount.inv().apply(omega))
    msg.twist.covariance[35] = .5
    chip = Transform(translation=vec(r), rotation=quat(chip_mount))
    out, tf = base_odometry(msg, chip, quat(lidar_mount), "base_link")
    np.testing.assert_allclose(xyz(out.pose.pose.position), base_pos, atol=1e-12)
    q = out.pose.pose.orientation
    rotation = Rotation.from_quat([q.x, q.y, q.z, q.w])
    np.testing.assert_allclose(rotation.as_matrix(), base_pose.as_matrix(), atol=1e-12)
    np.testing.assert_allclose(xyz(out.twist.twist.linear), base_velocity, atol=1e-12)
    np.testing.assert_allclose(xyz(out.twist.twist.angular), omega, atol=1e-12)
    assert out.twist.covariance[7] > 0
    assert out.header == tf.header == msg.header
    assert out.child_frame_id == tf.child_frame_id == "base_link"
    np.testing.assert_allclose(xyz(tf.transform.translation), base_pos)
    assert tf.transform.rotation == out.pose.pose.orientation
    assert msg.child_frame_id == "funny_imu"


def test_rotation_in_place_yields_zero_base_velocity():
    msg = Odometry()
    msg.header.frame_id, msg.child_frame_id = "map", "funny_imu"
    msg.pose.pose.orientation.w = 1.0
    msg.twist.twist.linear.y, msg.twist.twist.angular.z = 0.2, 1.0
    chip = Transform(translation=Vector3(x=0.2), rotation=Quaternion(w=1.0))
    out, _ = base_odometry(msg, chip, chip.rotation, "base_link")
    np.testing.assert_allclose(xyz(out.twist.twist.linear), 0)
    assert out.pose.pose.position.x == -0.2


def test_nav_profile_and_segmented_cloud_reference_stamp():
    regular = node_command("localization")
    nav = node_command("localization", native_points=True, nav=True)
    assert "system.nav_odom_topic:=/funny_odom" in regular
    assert "system.nav_odom_topic:=/go2/chip_odom" in nav
    assert "system.nav_tf_child_frame_id:=funny_imu" in nav
    assert "frontend.image_projection.non_ground_cloud_topic:=/go2/chip_non_ground" in nav
    cloud = PointCloud2()
    cloud.header.frame_id, cloud.header.stamp.nanosec = "livox_frame", 123400
    cloud.data = bytes([1,2,3])
    result = corrected_cloud(cloud, "imu_link")
    assert result.header.frame_id == "imu_link"
    assert result.header.stamp.nanosec == 123400 and bytes(result.data) == bytes([1,2,3])
