#!/usr/bin/env python3
"""Run the installed FAST-LIO2 MID360 mapper against the simulator's SI profile.

Play the 20 Hz sensor bag in the same ROS domain. After /Laser_map has points,
call /map_save (std_srvs/srv/Trigger) before stopping to write OUTPUT/map.pcd.
"""

import argparse
import os
import shutil
from pathlib import Path

import yaml


PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_WORKSPACE = Path("/home/bjc/WorkSpace/ws_fastlio")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="task directory for the map and logs")
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--scan-hz", type=int, choices=(10, 20), default=20)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    workspace = args.workspace.resolve()
    source = workspace / "src/FAST_LIO_ROS2"
    binary = workspace / "install/fast_lio/lib/fast_lio/fastlio_mapping"
    setup = workspace / "install/local_setup.bash"
    output = args.output.resolve()
    if output.is_relative_to(workspace) or workspace.is_relative_to(output):
        parser.error("choose an output directory separate from the FAST-LIO workspace")
    if not binary.is_file() or not setup.is_file():
        parser.error(f"missing FAST-LIO install in {workspace}")
    # ROOT_DIR is compiled into this executable. Redirect the matching Log/PCD.
    if os.fsencode(str(source) + "/") + b"\0" not in binary.read_bytes():
        parser.error(f"binary does not contain the expected compiled ROOT_DIR {source}")

    params_file = source / "config/mid360.yaml"
    profile = yaml.safe_load(params_file.read_text())
    params = profile["/**"]["ros__parameters"]
    sim_config = PROJECT / "src/go2_mujoco_sim/config/simulation.yaml"
    simulator = next(iter(yaml.safe_load(sim_config.read_text()).values()))["ros__parameters"]
    params.update(use_sim_time=True, map_file_path=str(output / "map.pcd"),
                  runtime_pos_log_enable=False)
    params["common"].update(lid_topic="/livox/lidar", imu_topic="/livox/imu",
                            time_sync_en=False, time_offset_lidar_to_imu=0.0)
    params["preprocess"].update(lidar_type=1, scan_line=4, scan_rate=args.scan_hz)
    # The simulator specifies T_lidar_imu. This mapper takes T_imu_lidar.
    params["mapping"].update(extrinsic_est_en=False,
                             extrinsic_T=[-x for x in simulator["imu_offset"]],
                             extrinsic_R=[1., 0., 0., 0., 1., 0., 0., 0., 1.])
    params["publish"]["map_en"] = True
    params["pcd_save"].update(pcd_save_en=True, interval=-1)

    output.mkdir(parents=True, exist_ok=True)
    if (output / "map.pcd").exists() or any((output / "Log").glob("*")):
        parser.error(f"existing FAST-LIO output in {output}, use a fresh directory")
    for subdir in ("Log", "PCD", "roslog"):
        (output / subdir).mkdir(exist_ok=True)
    profile_path = output / "mid360.yaml"
    profile_path.write_text(yaml.safe_dump(profile, sort_keys=False))
    if args.prepare_only:
        print(profile_path)
        return
    bwrap = shutil.which("bwrap")
    if not bwrap:
        parser.error("bwrap is required to redirect the mapper's compiled-in write paths")
    command = [
        bwrap, "--die-with-parent", "--ro-bind", "/", "/", "--proc", "/proc",
        "--dev", "/dev", "--bind", "/dev/shm", "/dev/shm", "--tmpfs", "/tmp",
        "--bind", str(output), str(output),
        "--bind", str(output / "Log"), str(source / "Log"),
        "--bind", str(output / "PCD"), str(source / "PCD"),
        "--chdir", str(output), "--setenv", "ROS_LOCALHOST_ONLY", "1",
        "--setenv", "ROS_LOG_DIR", str(output / "roslog"),
        "--", "/bin/bash", "-c",
        'source /opt/ros/humble/setup.bash && source "$1" && '
        'exec "$2" --ros-args --params-file "$3"',
        "fastlio", str(setup), str(binary), str(profile_path),
    ]
    os.execv(bwrap, command)


if __name__ == "__main__":
    main()
