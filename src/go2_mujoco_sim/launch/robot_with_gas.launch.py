"""Run the MuJoCo factory robot and the recorded F4 gas and wind field."""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, ResetLaunchConfigurations,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def include(package, filename, **arguments):
    path = PathJoinSubstitution([FindPackageShare(package), 'launch', filename])
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                    launch_arguments=arguments.items())


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='factory',
                              description='MuJoCo scene registered with the F4 field'),
        GroupAction(actions=[include('go2_mujoco_sim', 'only_robot.launch.py')]),
        GroupAction(actions=[
            ResetLaunchConfigurations(),
            include('pmfs_env', 'gaden_player_launch.py', scenario='F', simulation='F4',
                    use_sim_time='true', playback_frame_period_s='0.5',
                    marker_frame='gaden_f4', source_label='F4 source'),
        ]),
    ])
