"""Walkable surfaces and MID360 returns in the spiral stairs world (metres)."""
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from go2_mujoco_sim.core import Simulation
from go2_mujoco_sim.node import ENVIRONMENT_GROUP, terrain_clearance, world_path


ROOT = Path(__file__).resolve().parents[1]
DESCRIPTION = ROOT / 'src/go2_mujoco_description'
ASSETS = Path(os.environ.get('GO2_MUJOCO_ASSETS', ROOT / '.assets'))
CENTER = np.array([1.4, 1.65])
# Rounded ground-map floor separation divided across the 25 observed rises.
RISE = 3.98 / 25
ANGLE = 360. / 25
REQUIRE_CUDA = pytest.mark.skipif(os.environ.get('GO2_TEST_GPU') != '1',
                                  reason='set GO2_TEST_GPU=1 to require CUDA')


def load_stairs(backend='cpu'):
    world = world_path('spiral_stairs', DESCRIPTION / 'worlds')
    return Simulation(ASSETS, world, payload_dir=DESCRIPTION / 'payload', lidar_backend=backend)


def tread_xy(step, radius=1.65, fraction=.5):
    angle = np.deg2rad(-90. + (step - 1 + fraction) * ANGLE)
    return CENTER + radius * np.array([np.cos(angle), np.sin(angle)])


def test_walkable_helix_from_spawn_to_landing():
    sim = load_stairs()
    flat = Simulation(ASSETS, DESCRIPTION / 'worlds/flat.xml')
    np.testing.assert_array_equal(sim.data.qpos, flat.data.qpos)
    np.testing.assert_array_equal(sim.data.ctrl, flat.data.ctrl)
    for x in (0., .5, 1.):
        assert terrain_clearance(sim.model, sim.data, (x, 0., .5)) == pytest.approx(.5)
    for step in range(1, 26):
        # Probe both sides of the walking line, towards the front and rear of
        # each wedge. Start below any overhead landing or handrail.
        for radius in (1.35, 1.85):
            for fraction in (.12, .88):
                xy = tread_xy(step, radius, fraction)
                origin = (*xy, step * RISE + .04)
                assert terrain_clearance(sim.model, sim.data, origin) == pytest.approx(.04, abs=2e-4)
    for x in (1.45, 1.8):
        assert terrain_clearance(sim.model, sim.data, (x, 0., 4.18)) == pytest.approx(.2, abs=2e-4)


def test_a_raised_tread_supports_a_go2_foot():
    sim = load_stairs()
    model, data = sim.model, sim.data
    xy, height = tread_xy(11), 11 * RISE
    tread = np.empty(1, dtype=np.int32)
    mujoco.mj_ray(model, data, (*xy, height + .04), (0., 0., -1.),
                  ENVIRONMENT_GROUP, True, -1, tread)
    foot = model.geom('FL')
    # Place the boot sole 2 mm into the tread and query the contact solver.
    foot_center = np.r_[xy, height + foot.size[0] - .002]
    data.qpos[:3] += foot_center - data.geom_xpos[foot.id]
    mujoco.mj_forward(model, data)
    normal_forces = []
    for index, contact in enumerate(data.contact):
        if {contact.geom1, contact.geom2} == {foot.id, tread[0]}:
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, force)
            normal_forces.append(force[0])
    assert sum(normal_forces) > 0.


@pytest.mark.parametrize('backend', ['cpu', pytest.param('gpu', marks=REQUIRE_CUDA),
                                    pytest.param('gpu_optimized', marks=REQUIRE_CUDA)])
def test_mid360_sees_distinct_tread_tops_from_spawn(backend):
    sim = load_stairs(backend)
    aperture = sim.data.site('lidar')
    points = sim.scan() @ aperture.xmat.reshape(3, 3).T + aperture.xpos
    offset = points[:, :2] - CENTER
    angles = (np.rad2deg(np.arctan2(offset[:, 1], offset[:, 0])) + 90.) % 360.
    radii = np.linalg.norm(offset, axis=1)
    for step in (1, 2):
        inside = ((angles > (step - 1) * ANGLE + 1.) & (angles < step * ANGLE - 1.)
                  & (radii > 1.35) & (radii < 1.85))
        assert np.count_nonzero(inside & (abs(points[:, 2] - step * RISE) < .001)) >= 3
