"""Closed-loop acceptance on the pinned Go2 assets, with no ROS or display."""
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
WORLD = ROOT / "src/go2_mujoco_description/worlds/flat.xml"
ASSETS = Path(os.environ.get("GO2_MUJOCO_ASSETS", ROOT / ".assets"))
MOUNT = (0.19, 0, 0.12)


def simulation(xyz=MOUNT, rpy=(0, 0, 0), world=WORLD, **kwargs):
    from go2_mujoco_sim.core import Simulation
    return Simulation(ASSETS, world, xyz, rpy, **kwargs)


@pytest.fixture(scope="module")
def sim():
    return simulation()


def test_scene_cannot_override_physics_timestep(tmp_path):
    world = ET.parse(WORLD)
    ET.SubElement(world.getroot(), "option", timestep="0.008")
    path = tmp_path / "slow.xml"
    world.write(path)
    with pytest.raises(ValueError, match="timestep"):
        simulation(world=path)


@pytest.mark.parametrize("speed", [0.0, 0.5])
def test_five_seconds_of_closed_loop_gait(sim, speed):
    sim.reset()
    poses = []
    for _ in range(1250):
        sim.step((speed, 0, 0))
        poses.append(sim.data.qpos[:7].copy())
    poses = np.asarray(poses)
    w, x, y, z = poses[:, 3:].T
    roll = np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y))
    pitch = np.arcsin(np.clip(2*(w*y-z*x), -1, 1))
    print("command/min_z/max_roll/max_pitch/end_xyz", speed, poses[:, 2].min(),
          abs(roll).max(), abs(pitch).max(), poses[-1, :3])
    assert sim.data.time == pytest.approx(5.0)
    assert poses[:, 2].min() > 0.18
    assert np.max(np.abs([roll, pitch])) < 0.5
    if speed:
        assert poses[-1, 0] > 0.5
    else:
        assert np.linalg.norm(poses[-1, :2]) < 0.25


def test_scan_and_reset(sim):
    sim.reset()
    cloud = sim.scan()
    assert cloud.dtype == np.dtype("<f4") and cloud.flags.c_contiguous
    assert cloud.shape[1] == 3 and 1000 < len(cloud) < 20000
    ranges = np.linalg.norm(cloud, axis=1)
    assert np.all((ranges >= 0.1) & (ranges <= 70.0))
    # The unobstructed centre strip intercepts the vertical face at world x=5.
    strip = cloud[(cloud[:, 0] > 1) & (abs(cloud[:, 1]) < 0.5) &
                  (cloud[:, 2] > 0) & (cloud[:, 2] < 0.7)]
    assert len(strip) > 25
    residual = abs(strip[:, 0] - (5 - MOUNT[0])).max()
    print("returns/wall_returns/max_error_m", len(cloud), len(strip), residual)
    assert residual < 1e-5
    ground = cloud[(cloud[:, 0] < -1) & (cloud[:, 2] < -0.1)]
    assert len(ground) > 100
    np.testing.assert_allclose(ground[:, 2], -(0.278 + MOUNT[2]), atol=1e-5)
    assert not np.array_equal(cloud, sim.scan())
    # The 800,000-direction MID360 sequence wraps after 40 x 20,000 firings.
    for _ in range(38):
        sim.scan()
    np.testing.assert_array_equal(cloud, sim.scan())
    for _ in range(25):
        sim.step((0.5, 0, 0))
    state = sim.data.qpos.copy()
    assert not np.array_equal(cloud, sim.scan())
    sim.reset()
    assert sim.data.time == 0.0
    np.testing.assert_array_equal(cloud, sim.scan())
    for _ in range(25):
        sim.step((0.5, 0, 0))
    np.testing.assert_allclose(state, sim.data.qpos, atol=1e-12, rtol=0)


def test_robot_blocks_wall_when_sensor_is_behind_trunk():
    # An aperture behind the robot aims through its torso toward the wall.
    # The narrow horizontal cone would otherwise intercept the wall at x=5.5.
    obstructed = simulation(xyz=(-0.50, 0, 0))
    cloud = obstructed.scan()
    def cone(points):
        return points[(points[:, 0] > 0) & (abs(points[:, 1]) < 0.04 * points[:, 0]) &
                      (abs(points[:, 2]) < 0.04 * points[:, 0])]

    assert len(cloud) > 500
    assert len(cone(cloud)) == 0
    # Repeat the same beams at the same pose, hiding only the robot's optical surfaces.
    obstructed.model.geom_group[obstructed.model.geom_group == 0] = 4
    obstructed.reset()
    wall = cone(obstructed.scan())
    assert len(wall) > 0
    np.testing.assert_allclose(wall[:, 0], 5.5, atol=1e-5)


def test_rotated_mount_observes_wall_in_sensor_coordinates():
    scanner = simulation(rpy=(0, 0, np.pi / 2))
    cloud = scanner.scan()
    # Positive world x points along negative sensor y after positive 90 deg yaw.
    strip = cloud[(cloud[:, 1] < -1) & (abs(cloud[:, 0]) < 0.5) &
                  (cloud[:, 2] > 0) & (cloud[:, 2] < 0.7)]
    assert len(strip) > 25
    np.testing.assert_allclose(strip[:, 1], -4.81, atol=1e-5)


def test_range_gate_drops_near_ground_and_far_wall():
    scanner = simulation(min_range=1.5, max_range=3.0)
    cloud = scanner.scan()
    assert len(cloud) > 0
    distances = np.linalg.norm(cloud, axis=1)
    assert (distances >= 1.5).all() and (distances <= 3.0).all()
