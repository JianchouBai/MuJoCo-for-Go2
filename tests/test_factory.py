"""Geometry and spawn regressions for the GasTrace Factory in Gazebo world coordinates."""
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from go2_mujoco_sim.core import Simulation
from go2_mujoco_sim.node import world_path


ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / 'src/go2_mujoco_description/worlds'
ASSETS = Path(os.environ.get('GO2_MUJOCO_ASSETS', ROOT / '.assets')).resolve()


def load_world(name):
    return Simulation(ASSETS, world_path(name, WORLDS), (.19, 0, .12), (0, 0, 0))


def test_factory_loads_from_another_directory_with_flat_home(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'meshes').mkdir()
    (tmp_path / 'meshes/Factory.stl').write_bytes(b'unrelated working-directory mesh')
    flat = load_world('flat')
    factory = load_world('factory')
    np.testing.assert_array_equal(factory.data.qpos, flat.data.qpos)
    np.testing.assert_array_equal(factory.data.ctrl, flat.data.ctrl)


def test_factory_spawn_is_used_at_startup_and_reset():
    sim = Simulation(ASSETS, WORLDS / 'factory.xml', spawn_x=-24., spawn_y=-10.,
                     spawn_z=.4, spawn_yaw=np.pi / 2)
    expected = [-24., -10., .4, np.sqrt(.5), 0., 0., np.sqrt(.5)]
    np.testing.assert_allclose(sim.data.qpos[:7], expected, atol=1e-12)
    sim.step((0., 0., 0.))
    sim.data.qpos[:3] = (1., 2., 3.)
    sim.reset()
    np.testing.assert_allclose(sim.data.qpos[:7], expected, atol=1e-12)
    np.testing.assert_allclose(sim.data.qpos[7:], sim.data.ctrl)


def test_partial_spawn_keeps_scene_height_and_tilt(tmp_path):
    # Custom home starts at yaw 90 degrees and roll 90 degrees (wxyz below).
    world = ET.parse(WORLDS / 'flat.xml')
    home = world.find("keyframe/key[@name='home']")
    joints = home.get('qpos').split()[7:]
    home.set('qpos', ' '.join(['5', '6', '2', '.5', '.5', '.5', '.5', *joints]))
    path = tmp_path / 'custom.xml'
    world.write(path)
    sim = Simulation(ASSETS, path, spawn_y=0., spawn_yaw=0.)
    np.testing.assert_allclose(sim.data.qpos[:7], [5., 0., 2., np.sqrt(.5), np.sqrt(.5), 0., 0.],
                               atol=1e-12)


def test_custom_world_keeps_working_directory_mesh_lookup(monkeypatch, tmp_path):
    world_dir = tmp_path / 'scenes'
    world_dir.mkdir()
    mesh_dir = tmp_path / 'meshes'
    mesh_dir.mkdir()
    (mesh_dir / 'legacy.stl').symlink_to(WORLDS / 'meshes/Factory.stl')
    custom = ET.parse(WORLDS / 'flat.xml')
    ET.SubElement(custom.getroot(), 'compiler', meshdir='meshes')
    ET.SubElement(custom.find('asset'), 'mesh', name='legacy', file='legacy.stl', inertia='shell')
    path = world_dir / 'custom.xml'
    custom.write(path)
    monkeypatch.chdir(tmp_path)
    sim = Simulation(ASSETS, path, (.19, 0, .12), (0, 0, 0))
    assert sim.model.mesh('legacy').facenum[0] == 13406


def test_factory_lidar_intersects_the_original_building_tank_and_east_wall():
    factory = load_world('factory')
    lidar_group = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
    # The source STL translated by (-93, -82, 0) puts these faces at
    # x = -1 (building), 33 (tank at y = 27) and 93 (east boundary).
    for xyz, direction, expected in [
        ((2, -10, 1), (-1, 0, 0), 3),
        ((35, 27, 1), (-1, 0, 0), 2),
        ((85, 5, 1), (1, 0, 0), 8),
    ]:
        hit = np.array([-1], dtype=np.int32)
        distance = mujoco.mj_ray(factory.model, factory.data, xyz, direction,
                                 lidar_group, True, -1, hit)
        assert distance == pytest.approx(expected, abs=1e-4), xyz
        geom = factory.model.geom(int(hit[0]))
        assert geom.type[0] == mujoco.mjtGeom.mjGEOM_MESH
        assert geom.contype[0] == geom.conaffinity[0] == 0


def test_factory_obstacles_stop_the_robot_but_leave_the_aisles_open():
    factory = load_world('factory')
    model, data = factory.model, factory.data
    static = model.body_weldid[model.geom_bodyid] == 0
    # Suspend the robot above the floor to test lateral contacts in isolation.
    # Each obstacle probe straddles the measured face of the source mesh.
    for xy, blocked in [
        ((0, 0), False),       # Go2 spawn
        ((-24, -10), False),   # aisle between buildings
        ((36, 27), False),     # gap between tanks
        ((-1, -10), True),     # building face
        ((33, 27), True),      # tank wall
        ((93, 5), True),       # east boundary
    ]:
        data.qpos[:3] = (*xy, .8)
        mujoco.mj_forward(model, data)
        touches_environment = any(static[c.geom1] != static[c.geom2] for c in data.contact)
        assert touches_environment == blocked, xy
