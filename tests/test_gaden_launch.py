"""Evaluate the player's ROS parameters without starting a player or requiring the dataset."""
import json
from pathlib import Path
from runpy import run_path
import shutil

from launch import LaunchContext
from launch.actions import OpaqueFunction
from launch_ros.utilities import evaluate_parameters
import pytest
import yaml


PACKAGE = Path(__file__).resolve().parents[1] / 'src/pmfs_env/pmfs_env'
TEST_SOURCES = [f'{group}_{i:02d}' for group in ('open', 'short_detour', 'near_source')
                for i in range(1, 5)]


@pytest.fixture(scope='module')
def factory(tmp_path_factory):
    share = tmp_path_factory.mktemp('factory')
    root = share / 'scenarios/F'
    for name in ('params', 'simulations'):
        shutil.copytree(PACKAGE / 'scenarios/F' / name, root / name)
    (root / 'OccupancyGrid3D.csv').write_text('grid')
    (root / 'test_288').mkdir()
    sources = [{'source_id': f'F80_test_{name}', 'source_xyz': [71., 21.8, 1.]}
               for name in TEST_SOURCES]
    (root / 'test_288/manifest.json').write_text(json.dumps({'sources': sources}))
    (root / 'wind').mkdir()
    for index in range(100):
        (root / 'wind' / f'wind_iteration_{index}').write_bytes(b'wind')
    frames = root / 'gas_simulations/F4'
    frames.mkdir(parents=True)
    for index in range(1801):
        (frames / f'iteration_{index}').write_bytes(b'gas')
    for source in sources:
        (frames.parent / source['source_id']).symlink_to(frames)
    return root


def parameters(factory, **options):
    entry = run_path(str(PACKAGE / 'launch/gaden_player_launch.py'))
    context = LaunchContext()
    context.launch_configurations.update(options)
    for action in entry['generate_launch_description']().entities:
        if isinstance(action, OpaqueFunction):
            context.launch_configurations['pkg_dir'] = str(factory.parents[1])
            node, = action.visit(context)
            # Humble exposes the normalized parameter list only on the Node itself.
            params = {}
            for part in evaluate_parameters(context, node._Node__parameters):
                if isinstance(part, Path):
                    part = yaml.safe_load(part.read_text())['gaden_player']['ros__parameters']
                params.update(part)
            return params
        action.visit(context)
    pytest.fail('Missing player launch action')


def test_f4_uses_common_wind_with_legacy_loop(factory):
    p = parameters(factory, simulation='F4', initial_iteration='0')
    assert p['simulation_data_0'] == str(factory / 'gas_simulations/F4')
    assert p['wind_directory'] == str(factory / 'wind')
    assert p['occupancyFile'] == str(factory / 'OccupancyGrid3D.csv')
    assert p['initial_iteration'] == 0 and p['loop_to_iteration'] == 1799
    assert p['source_label'] == 'F4 source'


@pytest.mark.parametrize('name', TEST_SOURCES)
def test_selected_recording_includes_final_frame(factory, name):
    p = parameters(factory, simulation=name, initial_iteration='1500',
                   use_sim_time='true', playback_frame_period_s='0.5', allow_looping='false')
    assert p['simulation_data_0'] == str(factory / 'gas_simulations' / f'F80_test_{name}')
    assert p['wind_directory'] == str(factory / 'wind')
    assert p['source_label'] == f'F80_test_{name}'
    assert p['initial_iteration'] == 1500 and p['loop_to_iteration'] == 1800
    assert p['allow_looping'] is False
    assert p['last_iteration'] == 1800
    assert p['playback_frame_period_s'] == 0.5 and p['use_sim_time'] is True


@pytest.mark.parametrize('bad', ['-1', '1801', '1.5'])
def test_invalid_start_rejected_before_player(factory, bad):
    with pytest.raises(ValueError, match='initial_iteration'):
        parameters(factory, initial_iteration=bad)


@pytest.mark.parametrize('bad', ['0', '-1', 'nan', 'inf'])
def test_invalid_simulation_period_rejected(factory, bad):
    with pytest.raises(ValueError, match='playback_frame_period_s'):
        parameters(factory, simulation='F4', use_sim_time='true', playback_frame_period_s=bad)


def test_wall_clock_playback_uses_player_frequency(factory):
    p = parameters(factory, simulation='F4', use_sim_time='false')
    assert p['playback_frame_period_s'] == 0. and p['use_sim_time'] is False


def test_no_fallback_for_missing_recording_or_bad_source(factory, tmp_path):
    with pytest.raises(RuntimeError, match='open_05'):
        parameters(factory, simulation='open_05')
    incomplete = tmp_path / 'scenarios/F'
    incomplete.mkdir(parents=True)
    (incomplete / 'OccupancyGrid3D.csv').symlink_to(factory / 'OccupancyGrid3D.csv')
    with pytest.raises(FileNotFoundError, match='F80_test_near_source_04/iteration_0'):
        parameters(incomplete, simulation='near_source_04')
