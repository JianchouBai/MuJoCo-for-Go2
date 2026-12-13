"""Check the assembled Go2's trunk attitude at rest, in motion and on uneven ground."""
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from go2_mujoco_sim.core import Simulation


ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get('GO2_MUJOCO_ASSETS', ROOT / '.assets'))
DESCRIPTION = ROOT / 'src/go2_mujoco_description'
STOP = (0., 0., 0.)


@pytest.fixture(params=('full', 'sparse'))
def terrain(request):
    if not (ASSETS / 'go2_rl_lab/policy.onnx').is_file():
        pytest.skip('optional terrain weight not installed')
    return Simulation(ASSETS, DESCRIPTION / 'worlds/flat.xml', controller='terrain',
                      payload_dir=DESCRIPTION / 'payload', collision_profile=request.param)


def run_for(sim, seconds, command):
    for _ in range(round(seconds / sim.model.opt.timestep)):
        sim.step(command)


def trunk_angles_deg(sim):
    up = sim.data.body('base').xmat.reshape(3, 3)[2]
    nose_up = np.arctan2(up[0], np.hypot(up[1], up[2]))
    roll = np.arctan2(up[1], up[2])
    return np.rad2deg((nose_up, roll))


def assert_level_stance(sim):
    # Observe a full second after the stopping transient. Use the trunk frame,
    # whose positive X axis joins the rear and front hips at equal local Z.
    run_for(sim, 4., STOP)
    origin = sim.data.qpos[:2].copy()
    angles = []
    for _ in range(round(1. / sim.model.opt.timestep)):
        sim.step(STOP)
        angles.append(trunk_angles_deg(sim))
    peak_pitch, peak_roll = np.max(np.abs(angles), axis=0)
    assert peak_pitch < 1., f'Peak settled trunk pitch {peak_pitch:.3f} deg'
    assert peak_roll < 2., f'Peak settled trunk roll {peak_roll:.3f} deg'
    assert np.linalg.norm(sim.data.qpos[:2] - origin) < .04


def test_stand_level_from_home(terrain):
    assert_level_stance(terrain)


def test_walk_then_stop_level_and_reset(terrain):
    run_for(terrain, 2., STOP)
    x = terrain.data.qpos[0]
    run_for(terrain, 2., (.55, 0., 0.))
    assert terrain.data.qpos[0] - x > .45
    assert_level_stance(terrain)
    first_stop = terrain.data.qpos.copy()
    terrain.reset()
    run_for(terrain, 2., STOP)
    run_for(terrain, 2., (.55, 0., 0.))
    assert_level_stance(terrain)
    np.testing.assert_allclose(terrain.data.qpos, first_stop, rtol=0., atol=1e-8)


def test_level_forward_walking_before_and_after_a_stop(terrain):
    assert_level_stance(terrain)
    for speed in (.35, .55):
        command = (speed, 0., 0.)
        run_for(terrain, 2., command)
        x = terrain.data.qpos[0]
        pitch = []
        # Three seconds span several gait cycles. Check progress over the same window.
        for _ in range(round(3. / terrain.model.opt.timestep)):
            terrain.step(command)
            pitch.append(trunk_angles_deg(terrain)[0])
        assert (terrain.data.qpos[0] - x) / 3. == pytest.approx(speed, abs=.15)
        assert abs(np.mean(pitch)) < 1., f'Mean forward trunk pitch {np.mean(pitch):.2f} deg'
        assert np.percentile(np.abs(pitch), 95) < 5.
        run_for(terrain, 4., STOP)
        stopped = terrain.data.qpos[:2].copy()
        run_for(terrain, 1., STOP)
        assert np.linalg.norm(terrain.data.qpos[:2] - stopped) < .04


def test_start_walking_preserves_a_smooth_correction_transition(terrain):
    run_for(terrain, 5., STOP)
    before = terrain.controller._stance_trim.copy()
    assert np.linalg.norm(before) > 0.
    # Compare complete policy periods, including the first nonzero command.
    command = (.55, 0., 0.)
    x = terrain.data.qpos[0]
    for _ in range(terrain.decimation):
        terrain.step(command)
    assert np.linalg.norm(terrain.controller._stance_trim - before) < np.linalg.norm(before)
    run_for(terrain, 1.5, command)
    assert terrain.data.qpos[0] - x > .30


@pytest.mark.parametrize(('terrain_geom', 'spawn'), [
    ('ramp', (8.5, 1.6, .90)),
    ('tread', (9.7, -1.6, .60)),
])
def test_uneven_support_retains_terrain_gait_at_rest_and_in_motion(terrain_geom, spawn):
    if not (ASSETS / 'go2_rl_lab/policy.onnx').is_file():
        pytest.skip('optional terrain weight not installed')
    sim = Simulation(ASSETS, DESCRIPTION / 'worlds/building.xml', controller='terrain',
                     payload_dir=DESCRIPTION / 'payload')
    sim.data.qpos[:3] += spawn
    mujoco.mj_forward(sim.model, sim.data)
    model, data = sim.model, sim.data
    robot = model.body_rootid[model.geom_bodyid] == model.body('base').id
    for command in (STOP, (.45, 0., 0.)):
        start = data.qpos[:3].copy()
        supported_pitch = []
        for step in range(round(3. / model.opt.timestep)):
            sim.step(command)
            if command == STOP:
                assert not sim.controller._stance_trim.any()
            if step % sim.decimation:
                continue
            legs, heights = set(), []
            for c in data.contact:
                part, surface = (c.geom1, c.geom2) if robot[c.geom1] else (c.geom2, c.geom1)
                if (c.efc_address < 0 or not model.geom(surface).name.startswith(terrain_geom)
                        or abs(c.frame[2]) < .98):
                    continue
                leg = model.body(model.geom_bodyid[part]).name[:2]
                if leg in ('FL', 'FR', 'RL', 'RR'):
                    legs.add(leg)
                    heights.append(c.pos[2])
            # Two stance legs suffice during a trot; verify three while at rest.
            if len(legs) >= (3 if command == STOP else 2) and np.ptp(heights) > .025:
                supported_pitch.append(trunk_angles_deg(sim)[0])
                assert not sim.controller._level_support(data)
        assert len(supported_pitch) >= 20
        if command != STOP:
            assert data.qpos[0] - start[0] > .75
            assert data.qpos[2] - start[2] > .07
            assert np.median(supported_pitch) > 3., 'The trunk should follow the rising terrain'
