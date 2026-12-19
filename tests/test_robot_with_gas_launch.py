"""Check the combined launch boundary without running robot or player processes."""
from pathlib import Path
from runpy import run_path

from launch import LaunchContext
from launch.actions import IncludeLaunchDescription
import pytest


@pytest.fixture
def combined(tmp_path, monkeypatch):
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path))
    entry = Path(__file__).resolve().parents[1] / 'src/go2_mujoco_sim/launch/robot_with_gas.launch.py'
    return run_path(str(entry))['generate_launch_description']()


def include_settings(description, **arguments):
    context = LaunchContext()
    context.launch_configurations.update(arguments)
    settings = {}

    def visit(action):
        children = action.visit(context) or []
        if isinstance(action, IncludeLaunchDescription):
            # Apply arguments and stop at the boundary, before the child supplies defaults.
            for assignment in children[:-1]:
                assignment.visit(context)
            settings[Path(action.launch_description_source.location).name] = dict(
                context.launch_configurations)
            return
        for child in children:
            visit(child)

    visit(description)
    return settings


def test_player_receives_selected_source_and_frame_without_robot_overrides(combined):
    settings = include_settings(combined, simulation='open_01', initial_iteration='240',
                                params_file='robot.yaml', ros_namespace='/robot')
    player = settings['gaden_player_launch.py']
    assert player['simulation'] == 'open_01'
    assert player['initial_iteration'] == '240'
    assert 'params_file' not in player and 'ros_namespace' not in player
    assert settings['only_robot.launch.py']['params_file'] == 'robot.yaml'


def test_player_retains_its_own_source_and_frame_defaults(combined):
    player = include_settings(combined)['gaden_player_launch.py']
    assert {'simulation', 'source_label', 'initial_iteration'}.isdisjoint(player)
    assert player['use_sim_time'] == 'true'
    assert player['marker_frame'] == 'gaden_f4'


def test_source_selection_is_discoverable_with_show_args(combined):
    assert 'simulation' in {arg.name for arg in combined.get_launch_arguments()}
