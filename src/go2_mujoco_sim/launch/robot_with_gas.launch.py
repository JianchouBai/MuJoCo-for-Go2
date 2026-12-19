"""Run the MuJoCo factory robot with a selectable recorded gas and wind field."""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction,
    ResetLaunchConfigurations,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def include(package, filename, **arguments):
    path = PathJoinSubstitution([FindPackageShare(package), 'launch', filename])
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                    launch_arguments=arguments.items())


def isolate_player_options(context):
    # Reset at runtime so --show-args still sees the included player's declarations.
    # Only forward explicit overrides. All other defaults belong to pmfs_env.
    options = ('simulation', 'initial_iteration', 'allow_looping', 'playback_frame_period_s',
               'source_label', 'thin_high_y_boundary', 'max_visualization_points')
    return [ResetLaunchConfigurations({
        name: context.launch_configurations[name]
        for name in options if name in context.launch_configurations
    })]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='factory',
                              description='MuJoCo scene registered with the factory gas field'),
        GroupAction(actions=[include('go2_mujoco_sim', 'only_robot.launch.py')]),
        GroupAction(actions=[
            OpaqueFunction(function=isolate_player_options),
            include('pmfs_env', 'gaden_player_launch.py', scenario='F',
                    use_sim_time='true', marker_frame='gaden_f4'),
        ]),
    ])
