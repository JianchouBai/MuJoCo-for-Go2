#!/usr/bin/env python3
"""Check the launched simulator over DDS in an isolated local ROS domain."""
import argparse
import json
import time

import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import PointCloud2, PointField
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage


def nanoseconds(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=24)
    args = parser.parse_args()
    if args.frames < 3:
        parser.error("--frames must be at least 3")
    rclpy.init()
    node = rclpy.create_node("phase1_acceptance")
    frames, clocks, mounts, widths, arrivals = [], [], [], [], []
    errors = []
    wall_errors = []

    def cloud(message):
        try:
            assert message.header.frame_id == "livox_frame"
            assert message.height == 1 and message.width > 0
            assert not message.is_bigendian and message.point_step == 12
            assert message.row_step == message.width * message.point_step == len(message.data)
            assert [(f.name, f.offset, f.datatype, f.count) for f in message.fields] == [
                (name, offset, PointField.FLOAT32, 1) for name, offset in zip("xyz", (0, 4, 8))]
            points = np.frombuffer(message.data, dtype="<f4").reshape(-1, 3)
            ranges = np.linalg.norm(points, axis=1)
            assert np.all(np.isfinite(ranges) & (ranges >= 0.09999) & (ranges <= 70.001))
            # The forward wall face is x=5 m. Standing oscillation and the
            # 0.19 m sensor offset leave this centre strip near x=4.81 m.
            strip = points[(points[:, 0] > 1) & (np.abs(points[:, 1]) < 0.5) &
                           (points[:, 2] > 0.0) & (points[:, 2] < 0.7)]
            assert len(strip) >= 20, len(strip)
            wall_errors.append(float(np.max(np.abs(strip[:, 0] - 4.81))))
            assert wall_errors[-1] < 0.12, wall_errors[-1]
            frames.append(nanoseconds(message.header.stamp))
            widths.append(message.width)
            arrivals.append(time.monotonic())
        except (AssertionError, ValueError) as exc:
            errors.append(f"malformed cloud width={message.width} bytes={len(message.data)}: {exc}")

    def receive_tf(message):
        for item in message.transforms:
            if (item.header.frame_id, item.child_frame_id) == ("base_link", "livox_frame"):
                t = item.transform.translation
                mounts.append([t.x, t.y, t.z])

    node.create_subscription(PointCloud2, "/livox/points", cloud, 16)
    node.create_subscription(Clock, "/clock", lambda msg: clocks.append(nanoseconds(msg.clock)),
                             QoSProfile(depth=80, reliability=ReliabilityPolicy.BEST_EFFORT))
    latched = QoSProfile(depth=20, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(TFMessage, "/tf_static", receive_tf, latched)

    def until(predicate, label, timeout=20):
        end = time.monotonic() + timeout
        while not predicate():
            if errors:
                raise AssertionError(errors[0])
            if time.monotonic() >= end:
                raise TimeoutError(f"waiting for {label}: frames={len(frames)}, clocks={len(clocks)}")
            rclpy.spin_once(node, timeout_sec=0.05)

    def call(name):
        client = node.create_client(Trigger, "/go2_mujoco_sim/" + name)
        assert client.wait_for_service(timeout_sec=3), name
        result = client.call_async(Trigger.Request())
        until(result.done, name)
        assert result.result().success, result.result().message

    try:
        until(lambda: len(frames) >= args.frames and len(clocks) > 3 and mounts, "clock, cloud, TF")
        count = len(frames)
        fs = np.diff(frames)
        cs = np.diff(clocks)
        assert np.all(fs == 100_000_000), fs.tolist()
        assert np.all(cs > 0) and np.max(cs) <= 24_000_000, cs.tolist()
        assert max(frames) <= max(clocks) + 100_000_000
        assert np.allclose(mounts[-1], (0.19, 0.0, 0.12))
        offered = node.get_publishers_info_by_topic("/livox/points")
        assert len(offered) == 1
        assert offered[0].qos_profile.reliability == ReliabilityPolicy.RELIABLE
        elapsed = arrivals[-1] - arrivals[0]
        report = dict(frames=count, mean_returns=round(sum(widths) / count),
                      wall_strip_max_error_m=max(wall_errors), scan_hz_sim=1e9 / float(np.mean(fs)), cloud_hz_wall=(count-1)/elapsed,
                      clock_hz_sim=1e9 / float(np.mean(cs)), mount_xyz=mounts[-1],
                      real_time_factor=(frames[-1]-frames[0])/(elapsed*1e9))
        call("pause")
        for _ in range(12):
            rclpy.spin_once(node, timeout_sec=0.02)
        paused = frames[-1], clocks[-1]
        for _ in range(15):
            rclpy.spin_once(node, timeout_sec=0.02)
        assert (frames[-1], clocks[-1]) == paused
        clocks.clear()
        call("reset")
        until(lambda: 0 in clocks, "zero clock while still paused")
        frames.clear()
        clocks.clear()
        call("resume")
        until(lambda: len(frames) >= 3 and clocks, "reset epoch")
        assert frames[0] <= 200_000_000 and frames[0] < paused[0]
        report["reset_first_cloud_ns"] = frames[0]
        print(json.dumps(report, sort_keys=True), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
