#!/usr/bin/env python3
"""Capture SLAM poses and point-cloud evidence in the active local ROS domain."""

import argparse
import csv
import json
import math
import struct
from functools import partial
from pathlib import Path

import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import PointCloud2, PointField
from tf2_msgs.msg import TFMessage


# Map and aligned scan topics follow the actual publishers in each local build.
PROFILES = {
    "glim": ("/glim_ros/odom", "/glim_ros/map", "/glim_ros/aligned_points"),
    "fastlio": ("/Odometry", "/Laser_map", "/cloud_registered"),
    "funny-mapping": ("/tf", "/global_map_cloud", "/frame_cloud"),
    "funny-localization": ("/funny_odom", "/localization_global_map",
                           "/localization_current_lidar"),
}
LATCHED = {"/glim_ros/map", "/localization_global_map"}


def update_cloud(stats, msg):
    stats["messages"] += 1
    stats["frame_id"] = msg.header.frame_id
    stats["max_width"] = max(stats["max_width"], msg.width)
    count = msg.width * msg.height
    if not count:
        return
    stats["nonempty_messages"] += 1
    fields = {f.name: f for f in msg.fields}
    formats = {PointField.FLOAT32: "f", PointField.FLOAT64: "d"}
    endian = ">" if msg.is_bigendian else "<"
    xyz = [fields.get(name) for name in ("x", "y", "z")]
    if any(f is None or f.datatype not in formats for f in xyz):
        stats["invalid_layouts"] += 1
        return
    readers = [(f.offset, struct.Struct(endian + formats[f.datatype])) for f in xyz]
    if (len(msg.data) < msg.row_step * msg.height or msg.row_step < msg.width * msg.point_step
            or any(offset + reader.size > msg.point_step for offset, reader in readers)):
        stats["invalid_layouts"] += 1
        return
    samples = min(count, 32)
    for i in range(samples):
        index = i * (count - 1) // max(samples - 1, 1)
        row, col = divmod(index, msg.width)
        start = row * msg.row_step + col * msg.point_step
        point = [reader.unpack_from(msg.data, start + offset)[0] for offset, reader in readers]
        stats["sampled_points"] += 1
        if all(math.isfinite(v) for v in point):
            stats["finite_samples"] += 1
            if len(stats["sample_xyz"]) < 3:
                stats["sample_xyz"].append(point)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", choices=PROFILES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trajectory_file = args.output / "trajectory.csv"
    cloud_file = args.output / "clouds.json"
    pose_topic, *cloud_topics = PROFILES[args.algorithm]
    evidence = {name: dict(messages=0, nonempty_messages=0, max_width=0, sampled_points=0,
                           finite_samples=0, invalid_layouts=0, frame_id="", sample_xyz=[])
                for name in cloud_topics}
    with trajectory_file.open("x", buffering=1, newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("t_ns", "x", "y", "z", "qx", "qy", "qz", "qw"))

        def pose(stamp, position, q):
            writer.writerow((stamp.sec * 1_000_000_000 + stamp.nanosec,
                             position.x, position.y, position.z, q.x, q.y, q.z, q.w))

        def odom(msg):
            pose(msg.header.stamp, msg.pose.pose.position, msg.pose.pose.orientation)

        def tf(msg):
            for entry in msg.transforms:
                if entry.header.frame_id == "map" and entry.child_frame_id == "funny_imu":
                    pose(entry.header.stamp, entry.transform.translation, entry.transform.rotation)

        def flush():
            temporary = cloud_file.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(evidence, indent=2) + "\n")
            temporary.replace(cloud_file)

        rclpy.init()
        node = rclpy.create_node("sim_slam_observer")
        try:
            if pose_topic == "/tf":
                node.create_subscription(TFMessage, pose_topic, tf, 100)
            else:
                node.create_subscription(Odometry, pose_topic, odom, 100)
            for topic in cloud_topics:
                qos = QoSProfile(depth=4)
                if topic in LATCHED:
                    qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
                node.create_subscription(PointCloud2, topic, partial(update_cloud, evidence[topic]), qos)
            node.create_timer(1.0, flush)
            flush()
            rclpy.spin(node)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            flush()
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()
