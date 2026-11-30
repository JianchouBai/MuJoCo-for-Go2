"""DDDMR localization-external Go2 simulation profile using installed planner nodes."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from pathlib import Path


def generate_launch_description():
    config = PathJoinSubstitution([FindPackageShare('p2p_move_base'), 'config'])
    profile = PathJoinSubstitution([config, 'glim_navtest02_navigation.yaml'])
    overrides = str(Path(__file__).with_name('flat_navigation.yaml'))
    maps = PathJoinSubstitution([config, 'glim_navtest02_map.yaml'])
    clock = {'use_sim_time': True}
    nodes = [Node(package='mcl_3dl', executable='pcl_publisher', output='screen',
                  parameters=[maps,clock,{'map_dir':LaunchConfiguration('obstacles'),
                                         'ground_dir':LaunchConfiguration('ground')}])]
    for package,exe in [('global_planner','global_planner_node'),('p2p_move_base','p2p_move_base_node')]:
        nodes.append(Node(package=package,executable=exe,output='screen',
                          parameters=[profile,overrides,clock],
                          remappings=[('cmd_vel','/cmd_vel'),('cmd_vel_stamped','/cmd_vel_stamped')]))
    return LaunchDescription([DeclareLaunchArgument('ground'),DeclareLaunchArgument('obstacles'),*nodes])
