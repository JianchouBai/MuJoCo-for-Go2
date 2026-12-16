"""Launch the Go2 simulation with optional MuJoCo and RViz windows."""

import os
from pathlib import Path

from launch import LaunchDescription, Substitution
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from go2_mujoco_sim.environment_launch import environment_nodes


class SpawnDefault(Substitution):
    """Use the Gazebo factory pose for existing worlds and the MJCF home for the stair worlds."""

    def __init__(self, factory_value):
        self.factory_value = factory_value

    def describe(self):
        return f'{self.factory_value} (empty for stair worlds)'

    def perform(self, context):
        world = LaunchConfiguration('world').perform(context)
        stair_worlds = ('two_floor_stairs', 'factory_with_stairs')
        if world in stair_worlds:
            return ''
        scene = Path(world).expanduser()
        if scene.is_absolute():
            installed = Path(FindPackageShare('go2_mujoco_description').perform(context)) / 'worlds'
            if any(scene.resolve() == (installed / f'{name}.xml').resolve() for name in stair_worlds):
                return ''
        return self.factory_value


# Empty launch arguments leave corresponding values in params_file in effect.
OPTIONAL_PARAMS = {
    'spawn_x': (float, SpawnDefault('60.0'), 'Base X at startup and reset, in world metres'),
    'spawn_y': (float, SpawnDefault('-20.0'), 'Base Y at startup and reset, in world metres'),
    'spawn_z': (float, SpawnDefault('0.32'), 'Base Z at startup and reset, in world metres'),
    'spawn_yaw': (float, SpawnDefault('3.141592653589793'), 'Base heading at startup and reset, in radians about world +Z'),
    'robot_model': (str, '', 'Select the CAD assembly with MID-360 (default) or the stock Go2'),
    'collision_profile': (str, '', 'Go2 contact geometry: full CAD bounds (default) or sparse stock contacts'),
    'gui_fps': (int, '', 'Maximum MuJoCo window refresh rate in frames per wall second (default 30)'),
    'gui_shadows': (bool, '', 'Show shadows at window startup (default false)'),
    'lidar_backend': (str, '', 'MID360 raycasting backend: gpu (default), gpu_optimized or cpu'),
    'lidar_batch_ms': (int, '', 'GPU optimized timed scan batch window in simulation milliseconds'),
    'sensor_mode': (str, '', 'timed (default) or snapshot'),
    'scan_hz': (int, '', 'Scan frequency in Hz (default 10)'),
    'imu_frame': (str, '', 'IMU frame (default imu_link)'),
    'imu_accel_unit': (str, '', 'Accelerometer output unit: mps2 (default) or g'),
    'publish_sensor_tf': (bool, '', 'Broadcast compiled static sensor mounts (default true)'),
    'publish_ground_truth_tf': (bool, '', 'Broadcast ground_truth/odom to ground_truth/base_link (default false)'),
}


def sensor_overrides(context):
    params = {}
    for name, (value_type, _, _) in OPTIONAL_PARAMS.items():
        option = LaunchConfiguration(name, default='')
        if option.perform(context):
            params[name] = ParameterValue(option, value_type=value_type)
    return params


class AssetPythonPath(Substitution):
    """Resolve the selected LiDAR package before the inherited Python paths."""

    def perform(self, context):
        assets = LaunchConfiguration('assets').perform(context)
        inherited = context.environment.get('PYTHONPATH', '')
        if not assets:
            return inherited
        source = Path(assets).expanduser().resolve() / 'src'
        return f'{source}{os.pathsep}{inherited}' if inherited else str(source)


def on_simulator_exit(event, context):
    if context.is_shutdown:
        return None
    if event.returncode != 0:
        # An exception makes Humble LaunchService return nonzero and shut down its children.
        raise RuntimeError(f'Go2 simulation process exited with code {event.returncode}')
    return [EmitEvent(event=Shutdown(reason='Go2 simulation process exited'))]


def generate_launch_description():
    share = FindPackageShare('go2_mujoco_sim')
    config = PathJoinSubstitution([share, 'config', 'simulation.yaml'])
    defaults = [
        ('world', 'factory_with_stairs', 'Installed flat/building/factory/two_floor_stairs/factory_with_stairs scene or absolute path to a Go2 MJCF scene'),
        ('lidar', 'mid360', 'Simulated LiDAR model'),
        ('controller', 'default', 'default flat policy or terrain Go2 RL Lab policy'),
        ('use_sim_time', 'true', 'Use the published simulation clock in ROS and RViz'),
        ('gui', 'false', 'Open the MuJoCo viewer'),
        ('environment_sensors', 'false', 'Start gas and wind nodes for the assembly in the factory worlds'),
        ('rviz', 'false', 'Open RViz with the LiDAR display'),
        ('demo_forward', 'false', 'Drive forward at 0.5 m/s for five simulated seconds'),
        ('assets', EnvironmentVariable('GO2_MUJOCO_ASSETS', default_value=''),
         'Directory containing the fixed model, policy and LiDAR assets'),
        ('python', EnvironmentVariable('GO2_MUJOCO_PYTHON', default_value='python3'),
         'Python interpreter from the simulation environment'),
        ('params_file', config, 'ROS parameter file for the simulation'),
        *((name, default, description + '. Overrides params_file when set.')
          for name, (_, default, description) in OPTIONAL_PARAMS.items()),
    ]
    arguments = [
        DeclareLaunchArgument(name, default_value=default, description=description)
        for name, default, description in defaults
    ]
    return LaunchDescription([*arguments, OpaqueFunction(function=launch_nodes)])


def launch_nodes(context):
    probes = environment_nodes(context)
    rviz_config = PathJoinSubstitution([FindPackageShare('go2_mujoco_sim'), 'config', 'go2.rviz'])
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    simulator = Node(
        executable=LaunchConfiguration('python'),
        arguments=['-m', 'go2_mujoco_sim.node'],
        exec_name='go2_mujoco_sim',
        output='screen',
        additional_env={'PYTHONNOUSERSITE': '1', 'PYTHONPATH': AssetPythonPath()},
        parameters=[
            LaunchConfiguration('params_file'),
            {
                'world': ParameterValue(LaunchConfiguration('world'), value_type=str),
                'lidar': ParameterValue(LaunchConfiguration('lidar'), value_type=str),
                'controller': ParameterValue(LaunchConfiguration('controller'), value_type=str),
                **sensor_overrides(context),
                'assets': ParameterValue(LaunchConfiguration('assets'), value_type=str),
                'gui': ParameterValue(LaunchConfiguration('gui'), value_type=bool),
                'demo_forward': ParameterValue(LaunchConfiguration('demo_forward'), value_type=bool),
                'use_sim_time': use_sim_time,
                'environment_sensors': bool(probes),
            },
        ],
    )
    rviz = Node(
        package='rviz2', executable='rviz2', output='screen',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': use_sim_time}],
        condition=IfCondition(LaunchConfiguration('rviz')),
    )
    stop_launch = RegisterEventHandler(OnProcessExit(
        target_action=simulator,
        on_exit=on_simulator_exit,
    ))
    return [stop_launch, simulator, rviz, *probes]
