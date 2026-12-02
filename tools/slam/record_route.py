#!/usr/bin/env python3
"""Record the 20 s Go2 SLAM reference route using the installed simulator and rosbag2."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
import time

import yaml


TOPICS = ("/clock", "/cmd_vel", "/joint_states", "/ground_truth/odom",
          "/livox/points", "/livox/lidar", "/livox/imu", "/tf_static")
# Each row is duration in simulated seconds, body vx, body vy and yaw rate.
ROUTE = (
    (4, 0.0, 0.0, 0.0),
    (3, 0.32, 0.0, 0.0),
    (2, 0.0, 0.0, 0.48),
    (3, 0.0, 0.23, 0.0),
    (2, 0.0, 0.0, -0.3),
    (3, -0.24, 0.0, 0.0),
    (3, 0.0, 0.0, 0.0),
)


@contextmanager
def child(command):
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        yield process
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def record(node, world, bag):
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock

    now_ns = 0

    def clock(message):
        nonlocal now_ns
        now_ns = message.clock.sec * 1_000_000_000 + message.clock.nanosec

    qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(Clock, "/clock", clock, qos)
    pub = node.create_publisher(Twist, "/cmd_vel", 10)
    launch = ["ros2", "launch", "go2_mujoco_sim", "only_robot.launch.py",
              f"world:={world}", "gui:=false", "rviz:=false", "sensor_mode:=timed",
              "scan_hz:=20", "imu_accel_unit:=mps2", "publish_ground_truth_tf:=false"]
    deadline = time.monotonic() + 180

    def spin(*processes):
        for process in processes:
            if process.poll() is not None:
                raise RuntimeError(f"{process.args} exited with code {process.returncode}")
        if time.monotonic() > deadline:
            raise TimeoutError("timed out waiting for simulator, recorder or clock")
        rclpy.spin_once(node, timeout_sec=0.1)

    with child(launch) as simulator:
        while not now_ns or not pub.get_subscription_count():
            spin(simulator)
        with child(["ros2", "bag", "record", "-o", str(bag), *TOPICS]) as recorder:
            while not all(any(endpoint.node_name.startswith("rosbag2_recorder")
                              for endpoint in node.get_subscriptions_info_by_topic(topic))
                          for topic in TOPICS):
                spin(simulator, recorder)
            readers = node.get_subscriptions_info_by_topic("/cmd_vel")
            control_readers = [r.node_name for r in readers if not r.node_name.startswith("rosbag2_recorder")]
            if control_readers != ["go2_mujoco_sim"]:
                raise RuntimeError(f"expected one simulator on /cmd_vel, found {control_readers}")
            for duration, vx, vy, wz in ROUTE:
                message = Twist()
                message.linear.x, message.linear.y, message.angular.z = vx, vy, wz
                end = now_ns + duration * 1_000_000_000
                next_command = now_ns
                while now_ns < end:
                    if now_ns >= next_command:
                        pub.publish(message)
                        next_command = now_ns + 40_000_000
                    spin(simulator, recorder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path, help="a new rosbag2 output directory")
    parser.add_argument("--world", default="flat", help="an installed MuJoCo scene")
    parser.add_argument("--domain", type=int, default=os.environ.get("ROS_DOMAIN_ID", "167"),
                        help="unused local ROS domain (default ROS_DOMAIN_ID or 167)")
    args = parser.parse_args()
    bag = args.bag.resolve()
    if bag.exists():
        parser.error(f"output already exists: {bag}")
    bag.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(ROS_DOMAIN_ID=str(args.domain), ROS_LOCALHOST_ONLY="1")
    root = Path(__file__).resolve().parents[2]
    os.environ.setdefault("ROS_LOG_DIR", str(root / ".runtime" / "route-logs"))
    import rclpy
    rclpy.init(args=[])
    node = rclpy.create_node("go2_slam_route")
    try:
        record(node, args.world, bag)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    info = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    counts = {item["topic_metadata"]["name"]: item["message_count"] for item in info["topics_with_message_count"]}
    missing = [topic for topic in TOPICS if not counts.get(topic)]
    if missing:
        raise RuntimeError(f"{bag} has no samples for {missing}")
    print(f"Recorded {bag} with message counts {counts}")


if __name__ == "__main__":
    main()
