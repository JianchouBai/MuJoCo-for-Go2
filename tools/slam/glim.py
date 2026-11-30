#!/usr/bin/env python3
"""Run the installed GLIM node on simulated MID360 data. Source setup_glim.bash first."""

import argparse
import json
import math
import os
from pathlib import Path
import runpy

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from scipy.spatial.transform import Rotation
import yaml


SIM_CONFIG = (Path(__file__).resolve().parents[2] / 'src/go2_mujoco_sim/config/simulation.yaml')


def update_section(path, key, values):
    config = json.loads(path.read_text())
    config[key].update(values)
    path.write_text(json.dumps(config, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='fresh output directory for map, logs and native config')
    parser.add_argument('--sim-config', type=Path, default=SIM_CONFIG,
                        help='simulator parameter file used when recording the bag')
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='gpu')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'map').exists():
        parser.error('select a fresh output directory to preserve the previous map')
    native = output / 'native'
    sim = yaml.safe_load(args.sim_config.read_text())['/**']['ros__parameters']
    share = Path(get_package_share_directory('glim_ros'))
    convert = runpy.run_path(str(share / 'launch/mid360_mapping.launch.py'))['write_native_config']
    convert(share / 'config/livox_mid360_ground', native)
    update_section(native / 'config.json', 'global', {
        f'config_{stage}': f'config_{stage}_{args.backend}.json'
        for stage in ('odometry', 'sub_mapping', 'global_mapping')
    })
    update_section(native / 'config_ros.json', 'glim_ros', {
        'acc_scale': {'mps2': 1.0, 'g': 9.80665}[sim['imu_accel_unit']],
        'base_frame_id': 'base_link', 'imu_frame_id': sim['imu_frame'],
        'lidar_frame_id': 'livox_frame', 'publish_imu2lidar': False,
        'points_topic': '/livox/points', 'imu_topic': '/livox/imu',
    })
    rotation = Rotation.from_euler('xyz', sim['imu_rpy']).as_quat().tolist()
    update_section(native / 'config_sensors.json', 'sensors', {
        'T_lidar_imu': sim['imu_offset'] + rotation,
        # The installed PointCloud2 reader already converts UINT32 t from ns to seconds.
        'autoconf_perpoint_times': False, 'perpoint_relative_time': True, 'perpoint_time_scale': 1.0,
    })
    update_section(native / 'config_mid360_ground.json', 'mid360_ground_segmentation', {
        'fallback_mount_pitch_deg': math.degrees(sim['mount_rpy'][1]),
    })
    update_section(native / 'config_logging.json', 'logging', {'log_dir': str(output / 'logs')})
    if args.prepare_only:
        return
    for variable, name in [('ROS_LOG_DIR', 'ros-logs'), ('CUDA_CACHE_PATH', 'cuda-cache'),
                           ('XDG_CACHE_HOME', 'cache')]:
        directory = output / name
        directory.mkdir(exist_ok=True)
        os.environ[variable] = str(directory)
    os.environ.setdefault('ROS_LOCALHOST_ONLY', '1')
    os.chdir(output)
    node = Path(get_package_prefix('glim_ros')) / 'lib/glim_ros/glim_rosnode'
    os.execv(node, [str(node), '--ros-args', '-p', f'config_path:={native}',
                    '-p', f'dump_path:={output / "map"}', '-p', 'use_sim_time:=true',
                    '-p', 'dump_on_unload:=false', '-p', 'debug:=false'])


if __name__ == '__main__':
    main()
