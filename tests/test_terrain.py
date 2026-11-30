"""Physical surface checks for the two-storey Go2 scene."""

import os
from pathlib import Path

import pytest

from go2_mujoco_sim.core import Simulation
from go2_mujoco_sim.node import terrain_clearance, world_path


ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / 'src/go2_mujoco_description/worlds'
ASSETS = Path(os.environ.get('GO2_MUJOCO_ASSETS', ROOT / '.assets'))


def test_bundled_and_custom_world_selection(tmp_path):
    assert world_path('building', WORLDS) == WORLDS / 'building.xml'
    assert world_path('flat', WORLDS) == WORLDS / 'flat.xml'
    custom = tmp_path / 'warehouse.xml'
    custom.write_text('<mujoco/>')
    assert world_path(str(custom), WORLDS) == custom
    for name in ('unknown', '../warehouse.xml', str(tmp_path / 'missing.xml')):
        with pytest.raises(ValueError):
            world_path(name, WORLDS)


@pytest.fixture(scope='module')
def building():
    return Simulation(ASSETS, world_path('building', WORLDS), (.19, 0, .12), (0, 0, 0))


def surface(sim, x, y, query_z=3):
    return query_z - terrain_clearance(sim.model, sim.data, [x, y, query_z])


def test_ramp_stair_treads_and_landings_are_connected(building):
    assert surface(building, .8, 1.6) == pytest.approx(0)
    for x in (1.2, 4., 8.5, 15.9):
        assert surface(building, x, 1.6) == pytest.approx((x - 1) * .12, abs=1e-6)
    for n in range(30):
        assert surface(building, 7 + (n + .5) * .3, -1.6) == pytest.approx((n + 1) * .06)
    for y in (-1.6, 1.6):
        assert surface(building, 16.15, y) == pytest.approx(1.8)
        assert surface(building, 16.15, y, query_z=1.5) == pytest.approx(0.)


def test_fall_height_is_relative_to_upper_floor(building):
    pose = [17., 1.6, 1.89]
    assert terrain_clearance(building.model, building.data, pose) == pytest.approx(.09)


def test_flat_traversal_advances_real_closed_loop_physics(building):
    import runpy

    probe = runpy.run_path(str(ROOT / 'tools/terrain.py'))
    measured = probe['traverse'](building, 'flat')
    assert measured['result'] == 'reached'
    assert measured['end_xyz_m'][0] - measured['start_xyz_m'][0] >= 2.8
    assert measured['max_cross_track_m'] < .65
    assert measured['elapsed_sim_s'] == pytest.approx(building.data.time)
