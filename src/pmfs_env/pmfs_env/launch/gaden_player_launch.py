"""Play the recorded Factory gas and wind field."""

import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetLaunchConfiguration
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue


sys.path.append(get_package_share_directory('gaden_common'))
from gaden_internal_py.utils import read_sim_yaml


def launch_setup(context):
    package_share = LaunchConfiguration('pkg_dir').perform(context)
    scenario = LaunchConfiguration('scenario').perform(context)
    parameters = os.path.join(package_share, 'scenarios', scenario, 'params', 'gaden_params.yaml')
    read_sim_yaml(context)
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
        DeclareLaunchArgument('simulation', default_value='F4', choices=['F4']),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('playback_frame_period_s', default_value='0.0'),
        DeclareLaunchArgument('marker_frame', default_value='map'),
        DeclareLaunchArgument('source_label', default_value=''),
        DeclareLaunchArgument(
            'thin_high_y_boundary', default_value='true', choices=['true', 'false'],
            description='Draw one point per occupied voxel in the last 0.4 m of F4 along +Y.'),
        DeclareLaunchArgument(
            'max_visualization_points', default_value='15000',
            description='Cap the whole gas marker per frame. Use 0 for unlimited points.'),
        SetLaunchConfiguration('pkg_dir', get_package_share_directory('pmfs_env')),
        OpaqueFunction(function=launch_setup),
    ])
