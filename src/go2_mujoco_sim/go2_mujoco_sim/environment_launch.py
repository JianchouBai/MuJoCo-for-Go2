"""Launch the F4 clients only for the robot with probes in registered worlds."""
from pathlib import Path

from ament_index_python.packages import get_package_share_path
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml


def robot_model(context):
    override = LaunchConfiguration('robot_model', default='').perform(context)
    params = LaunchConfiguration('params_file', default='').perform(context)
    if override or not params:
        return override or 'assembly'
    config = yaml.safe_load(Path(params).read_text()) or {}
    for name in ('/go2_mujoco_sim', 'go2_mujoco_sim', '/**'):
        values = config.get(name, {}).get('ros__parameters', {})
        if 'robot_model' in values:
            return values['robot_model']
    return 'assembly'


def environment_nodes(context):
    if not IfCondition(LaunchConfiguration('environment_sensors', default='false')).evaluate(context):
        return []
    if robot_model(context) == 'stock':
        return []
    world = LaunchConfiguration('world').perform(context)
    registered = ('factory', 'factory_with_stairs')
    if world not in registered:
        installed = get_package_share_path('go2_mujoco_description') / 'worlds'
        path = Path(world).expanduser()
        if not path.is_absolute() or not any(path.resolve() == (installed / f'{w}.xml').resolve()
                                             for w in registered):
            return []
    return [
        Node(executable=LaunchConfiguration('python'),
             arguments=['-m', 'go2_mujoco_sim.environment_sensor', kind],
             exec_name=kind + '_sensor', output='screen', parameters=[{'use_sim_time': True}])
        for kind in ('gas', 'wind')
    ]
