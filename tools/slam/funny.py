#!/usr/bin/env python3
"""Replay Go2 inputs with the installed Funny LiDAR SLAM mapping/localization node."""

import argparse
import os
from pathlib import Path


TASK = Path(__file__).resolve().parents[2]
WORKSPACE = Path("/home/bjc/WorkSpace/ws_funnyslam")
PACKAGE = "funny_lidar_slam"
SOURCE = WORKSPACE / "src" / PACKAGE
BINARY = WORKSPACE / "install" / PACKAGE / "lib" / PACKAGE / PACKAGE


def node_command(mode, native_points=False, nav=False):
    config = SOURCE / "config" / mode / "config_mid_360.yaml"
    # This profile's CustomMsg callback is selected by the upstream Livox_Avia name.
    # Funny deskews into IMU coordinates. Its published pose is the chip pose.
    command = [
        str(BINARY), "--ros-args", "--params-file", str(config),
        "-p", "use_sim_time:=true",
        "-p", "gravity:=9.81",
        "-p", "calibration.lidar_to_imu:="
        "[1.0,0.0,0.0,-0.011,0.0,1.0,0.0,-0.02329,0.0,0.0,1.0,0.04412,0.0,0.0,0.0,1.0]",
        "-p", "system.nav_odom_topic:=" + ("/go2/chip_odom" if nav else "/funny_odom"),
        "-p", "system.nav_odom_frame_id:=map",
        "-p", "system.nav_odom_child_frame_id:=funny_imu",
        "-p", "system.nav_tf_frame_id:=map",
        "-p", "system.nav_tf_child_frame_id:=funny_imu",
    ]
    if native_points:
        command.extend([
            "-p", "sensor_topic.lidar_topic:=/go2/funny/points",
            "-p", "lidar.lidar_sensor_type:=Livox_Mid_360",
            "-p", "lidar.lidar_point_time_scale:=1.0e-9",
        ])
    if nav:
        command.extend(["-p", "frontend.image_projection.non_ground_cloud_topic:=/go2/chip_non_ground"])
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("mapping", "localization", "save", "init"))
    parser.add_argument("run_dir", type=Path, help="one task runtime directory shared by all four actions")
    parser.add_argument("--native-points", action="store_true",
                        help="use /go2/funny/points from the funny_points.py bridge")
    parser.add_argument("--nav", action="store_true",
                        help="send chip localization and segmented points to tools/nav/base_state.py")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if (TASK / ".runtime") not in run.parents:
        parser.error(f"choose a run directory under {TASK / '.runtime'}")
    data = run / "data"
    if args.action == "mapping" and data.exists() and any(data.iterdir()):
        parser.error("mapping needs a fresh data directory to protect previous keyframes")
    if args.action == "localization" and not (data / "map.pcd").is_file():
        parser.error(f"missing saved map at {data / 'map.pcd'}")
    (data / "keyframes").mkdir(parents=True, exist_ok=True)
    (run / "roslog").mkdir(exist_ok=True)
    if args.action == "save":
        # The upstream service uses its compiled data/map.pcd path for an empty map_path.
        command = ["ros2", "service", "call", "/save_map", PACKAGE + "/srv/SaveMap",
                   "{map_path: '', split_map: false}"]
    elif args.action == "init":
        command = ["ros2", "topic", "pub", "--once", "-w", "1", "/initialpose",
                   "geometry_msgs/msg/PoseWithCovarianceStamped",
                   "{header: {frame_id: map}, pose: {pose: {orientation: {w: 1.0}}}}"]
    else:
        command = node_command(args.action, args.native_points, args.nav)
    # The executable hardcodes its original source tree for both its map and all
    # numbered keyframes. Overlay only that data directory in the child's mount table.
    setup = WORKSPACE / "install" / "local_setup.bash"
    shell = 'source /opt/ros/humble/setup.bash && source "$1" && shift && exec "$@"'
    argv = [
        "bwrap", "--die-with-parent", "--ro-bind", "/", "/", "--dev", "/dev",
        "--bind", "/dev/shm", "/dev/shm", "--proc", "/proc", "--tmpfs", "/tmp",
        "--bind", str(run), str(run), "--bind", str(data), str(SOURCE / "data"),
        "--chdir", str(run), "--setenv", "ROS_LOG_DIR", str(run / "roslog"),
        "--setenv", "ROS_LOCALHOST_ONLY", "1",
        "--setenv", "ROS_DOMAIN_ID", os.environ.get("ROS_DOMAIN_ID", "168"),
        "--", "/bin/bash", "-c", shell, "funny-go2", str(setup), *command,
    ]
    os.execvp(argv[0], argv)


if __name__ == "__main__":
    main()
