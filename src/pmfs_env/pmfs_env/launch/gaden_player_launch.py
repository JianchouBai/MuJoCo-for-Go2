"""Play the recorded Factory gas and wind field."""

import json
import math
from pathlib import Path
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetLaunchConfiguration
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue


sys.path.append(get_package_share_directory('gaden_common'))
from gaden_internal_py.utils import read_sim_yaml_path


# 工厂气源配置。命令行同名参数优先，例如 ./run_gaden.sh simulation:=open_01
# 原气源      F4
# 开放        open_01          open_02          open_03          open_04
# 短绕行      short_detour_01  short_detour_02  short_detour_03  short_detour_04
# 近源障碍    near_source_01   near_source_02   near_source_03   near_source_04
DEFAULT_SIMULATION = 'F4'
DEFAULT_INITIAL_ITERATION = 0       # 仿真时钟为零时的帧号，0–1800
DEFAULT_FRAME_PERIOD = 0.5          # 每帧仿真秒数，Go2 探头按 0.5 秒同步
DEFAULT_ALLOW_LOOPING = True
DEFAULT_THIN_HIGH_Y_BOUNDARY = True  # 仅影响最外侧 +Y 边界的粒子显示
DEFAULT_MAX_VISUALIZATION_POINTS = 15000  # 0 表示不限制

GROUPS = {'open': '开放', 'short_detour': '短绕行', 'near_source': '近源障碍'}
SOURCES = ['F4'] + [f'{group}_{i:02d}' for group in GROUPS for i in range(1, 5)]


def check_recording(root, recording):
    # 启动前检查完整序列，防止播放到缺帧时继续返回上一帧的读数。
    gas = root / 'gas_simulations' / recording
    for path in [root / 'OccupancyGrid3D.csv',
                 *(gas / f'iteration_{i}' for i in range(1801)),
                 *(root / 'wind' / f'wind_iteration_{i}' for i in range(100))]:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f'气源 {recording} 缺少有效数据文件 {path}')


def launch_setup(context):
    cfg = context.launch_configurations
    root = Path(cfg['pkg_dir']) / 'scenarios' / cfg['scenario']
    parameters = root / 'params/gaden_params.yaml'
    name = cfg['simulation']
    raw = cfg['initial_iteration']
    if not raw.isdecimal() or not 0 <= int(raw) <= 1800:
        raise ValueError(f'initial_iteration 应为 0–1800 的整数，收到 {raw!r}')
    cfg['initial_iteration'] = str(int(raw))
    recording = 'F4' if name == 'F4' else f'F80_test_{name}'
    check_recording(root, recording)
    cfg['recording'] = recording
    if name == 'F4':
        profile, category, xyz = 'F4.yaml', '原工厂', (153.0, 50.0, 1.0)
    else:
        profile = 'Test288.yaml'
        category = GROUPS[name.rsplit('_', 1)[0]]
        manifest = json.loads((root / 'test_288/manifest.json').read_text())
        sources = {s['source_id']: s['source_xyz'] for s in manifest['sources']}
        if recording not in sources:
            raise ValueError(f'manifest.json 缺少气源 {recording}')
        xyz = sources[recording]
    read_sim_yaml_path(context, root / 'simulations' / profile)
    if not cfg['source_label']:
        cfg['source_label'] = 'F4 source' if name == 'F4' else recording
    if cfg['use_sim_time'].lower() == 'false':
        cfg['playback_frame_period_s'] = '0.0'  # 独立播放按 player_freq 推进
    else:
        try:
            period = float(cfg['playback_frame_period_s'])
        except ValueError as exc:
            raise ValueError('playback_frame_period_s 应为正数') from exc
        if not math.isfinite(period) or not 1e-9 <= period < (2**63 / 1e9):
            raise ValueError('playback_frame_period_s 应为可用纳秒表示的正数')
        if period != 0.5:
            print('[GADEN] 警告：Go2 环境传感器每 0.5 秒采样，当前帧周期会使读数失去同步。')
    x, y, z = xyz
    print(f"[GADEN] {cfg['scenario']} / {name}（{category}）  gas_simulations/{recording}\n"
          f"[GADEN] 气源 ({x}, {y}, {z}) m  Go2 ({x-93:.1f}, {y-82:.1f}, {z}) m\n"
          f"[GADEN] 起始帧 {cfg['initial_iteration']}  帧周期 {cfg['playback_frame_period_s']} s"
          f"  风场 100  循环 {cfg['allow_looping']}  "
          f"{cfg['loop_from_iteration']}–{cfg['loop_to_iteration']}", flush=True)
    return [
        Node(
            package='gaden_player',
            executable='player',
            name='gaden_player',
            output='screen',
            parameters=[
                ParameterFile(parameters, allow_substs=True),
                {
                    'use_sim_time': ParameterValue(
                        LaunchConfiguration('use_sim_time'), value_type=bool),
                    'playback_frame_period_s': ParameterValue(
                        LaunchConfiguration('playback_frame_period_s'), value_type=float),
                    'marker_frame': ParameterValue(
                        LaunchConfiguration('marker_frame'), value_type=str),
                    'source_label': ParameterValue(
                        LaunchConfiguration('source_label'), value_type=str),
                    'thin_high_y_boundary': ParameterValue(
                        LaunchConfiguration('thin_high_y_boundary'), value_type=bool),
                    'max_visualization_points': ParameterValue(
                        LaunchConfiguration('max_visualization_points'), value_type=int),
                },
            ],
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('scenario', default_value='F', choices=['F']),
        DeclareLaunchArgument('simulation', default_value=DEFAULT_SIMULATION, choices=SOURCES),
        DeclareLaunchArgument('initial_iteration', default_value=str(DEFAULT_INITIAL_ITERATION),
                              description='Recording frame at simulation time zero (0–1800)'),
        DeclareLaunchArgument('allow_looping', default_value=str(DEFAULT_ALLOW_LOOPING).lower(),
                              choices=['true', 'false']),
        DeclareLaunchArgument('use_sim_time', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('playback_frame_period_s', default_value=str(DEFAULT_FRAME_PERIOD)),
        DeclareLaunchArgument('marker_frame', default_value='map'),
        DeclareLaunchArgument('source_label', default_value=''),
        DeclareLaunchArgument(
            'thin_high_y_boundary', default_value=str(DEFAULT_THIN_HIGH_Y_BOUNDARY).lower(),
            choices=['true', 'false'],
            description='Draw one point per occupied voxel in the last 0.4 m along +Y.'),
        DeclareLaunchArgument(
            'max_visualization_points', default_value=str(DEFAULT_MAX_VISUALIZATION_POINTS),
            description='Cap the whole gas marker per frame. Use 0 for unlimited points.'),
        SetLaunchConfiguration('pkg_dir', get_package_share_directory('pmfs_env')),
        OpaqueFunction(function=launch_setup),
    ])
