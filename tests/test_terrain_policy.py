from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')
from go2_mujoco_sim.terrain_controller import TerrainController, configure_terrain_model
from test_dynamics import simulation

WEIGHTS = Path(__file__).resolve().parents[1] / '.assets/go2_rl_lab/policy.onnx'


def test_rough_model_torque_loop_and_deployment_profile():
    sim = simulation()
    m = sim.model
    configure_terrain_model(m)
    assert m.opt.timestep == .005 and m.opt.iterations == 100 and m.opt.ls_iterations == 50
    expected_home = [.1,.8,-1.5, -.1,.8,-1.5, .1,1.,-1.5, -.1,1.,-1.5]
    np.testing.assert_allclose(m.key('home').qpos[7:], expected_home)
    data = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m,data,m.key('home').id)
    data.ctrl[:] = np.arange(1,13)
    mujoco.mj_forward(m,data)
    np.testing.assert_allclose(data.qfrc_actuator[6:], data.ctrl)


@pytest.mark.skipif(not WEIGHTS.is_file(), reason='optional terrain checkpoint')
def test_term_major_observations_reset_and_directional_torque():
    sim = simulation()
    m = sim.model
    configure_terrain_model(m)
    c = TerrainController(m,WEIGHTS)
    data = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, data, m.key('home').id)
    mujoco.mj_forward(m, data)
    c.update(data, (.4,-.2,.1))
    np.testing.assert_allclose(c.history[27:30],[0,0,0])
    np.testing.assert_allclose(c.history[57:60],[0,0,-1])
    np.testing.assert_allclose(c.history[87:90],[.2,-.2,.1])
    first = c.action.copy()
    c.update(data, (.6,0,0))
    np.testing.assert_allclose(c.history[84:90],[.2,-.2,.1,.3,0,0])
    np.testing.assert_allclose(c.history[-12:],first)
    c.reset()
    assert not np.any(c.history) and not np.any(c.action)
    c.target[:3] = [100., -100., 100.]
    data.qvel[6:9] = [10.,10.,30.]
    c.apply(data)
    np.testing.assert_allclose(data.ctrl[:3], [20.2,-23.4,0.])


def test_custom_home_elevation_and_orientation_survive_configuration():
    model = simulation().model
    home = model.key('home')
    home.qpos[:7] = [3.0, -2.0, 2.078, 0.0, 0.0, 0.0, 1.0]
    configure_terrain_model(model)
    np.testing.assert_allclose(home.qpos[:7], [3., -2., 2.245, 0., 0., 0., 1.])
    configure_terrain_model(model)
    assert home.qpos[2] == pytest.approx(2.245)
