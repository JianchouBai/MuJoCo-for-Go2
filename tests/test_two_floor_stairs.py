"""Checks on the measured treads, both installed worlds and the three MID360 backends."""
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from go2_mujoco_sim.core import Simulation
from go2_mujoco_sim.node import terrain_clearance, world_path


ROOT = Path(__file__).resolve().parents[1]
DESCRIPTION = ROOT / 'src/go2_mujoco_description'
ASSETS = Path(os.environ.get('GO2_MUJOCO_ASSETS', ROOT / '.assets'))
CUDA = pytest.mark.skipif(os.environ.get('GO2_TEST_GPU') != '1', reason='requires CUDA')


def simulation(world, backend='cpu', *, collision_profile='full'):
    return Simulation(ASSETS, world_path(world, DESCRIPTION / 'worlds'),
                      payload_dir=DESCRIPTION / 'payload', lidar_backend=backend,
                      collision_profile=collision_profile)


def tread_centers(sim):
    for flight, count in enumerate((8, 9, 8), 1):
        for step in range(1, count + 1):
            geom = sim.model.geom(f'stairs_f{flight}_step{step:02d}')
            center = sim.data.geom_xpos[geom.id].copy()
            center[2] += geom.size[2]
            yield geom, center


@pytest.mark.parametrize('world', ['two_floor_stairs', 'factory_with_stairs'])
def test_mesh_and_collision_follow_the_measured_staircase(world):
    sim = simulation(world)
    flat = simulation('flat')
    np.testing.assert_array_equal(sim.data.qpos, flat.data.qpos)
    np.testing.assert_array_equal(sim.data.ctrl, flat.data.ctrl)
    body = sim.model.body('measured_stairs').id
    structure = np.flatnonzero(sim.model.geom_bodyid == body)
    visible = structure[sim.model.geom_group[structure] == 1]
    assert 1 <= len(visible) <= 5
    assert (sim.model.geom_type[visible] == mujoco.mjtGeom.mjGEOM_MESH).all()
    assert not sim.model.geom_contype[visible].any() and not sim.model.geom_conaffinity[visible].any()
    collision_mask = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
    heights = [0.]
    for index, (geom, center) in enumerate(tread_centers(sim)):
        flight = 0 if index < 8 else 1 if index < 17 else 2
        depth, width = sorted(2 * geom.size[:2])
        assert depth == pytest.approx((.2965, .2952, .2982)[flight], abs=.003)
        assert width == pytest.approx((2.055, 2.147, 2.065)[flight], abs=.003)
        assert geom.group == 3 and geom.contype == geom.conaffinity == 1
        axes = sim.data.geom_xmat[geom.id].reshape(3, 3)
        for u, v in ((0., 0.), (-.65, -.7), (.7, .6)):
            origin = center + axes[:, 0] * (u * geom.size[0]) + axes[:, 1] * (v * geom.size[1])
            origin[2] += .04
            visible_depth = terrain_clearance(sim.model, sim.data, origin)
            collision_depth = mujoco.mj_ray(sim.model, sim.data, origin, [0, 0, -1],
                                            collision_mask, True, -1, None)
            assert collision_depth == pytest.approx(.04, abs=.003)
            assert visible_depth == pytest.approx(collision_depth, abs=.003)
        heights.append(center[2])
    assert heights[-1] == pytest.approx(3.984, abs=.015)
    assert np.all((np.diff(heights) > .13) & (np.diff(heights) < .19))


@pytest.mark.parametrize('collision_profile', ['full', 'sparse'])
def test_raised_tread_supports_a_go2_foot(collision_profile):
    sim = simulation('two_floor_stairs', collision_profile=collision_profile)
    model, data = sim.model, sim.data
    tread, foot = model.geom('stairs_f1_step08'), model.geom('FL')
    top = data.geom_xpos[tread.id].copy()
    top[2] += tread.size[2]
    # Facing downhill puts the front feet above the raised tread and the rear
    # feet above its level landing. Let gravity load the standing robot.
    downhill = data.site('stairs_approach').xpos[:2] - top[:2]
    yaw = np.arctan2(downhill[1], downhill[0])
    data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(model, data)
    data.qpos[:3] += top + [0, 0, foot.size[0] + .03] - data.geom_xpos[foot.id]
    mujoco.mj_forward(model, data)
    for _ in range(150):
        sim.step((0, 0, 0))
    # Require sustained normal load on FL itself after the initial impact.
    force = np.empty(6)
    for _ in range(20):
        sim.step((0, 0, 0))
        normal_load = 0.
        for i, contact in enumerate(data.contact):
            if {contact.geom1, contact.geom2} == {foot.id, tread.id} and abs(contact.frame[2]) > .99:
                mujoco.mj_contactForce(model, data, i, force)
                normal_load += force[0]
        assert normal_load > 0, (collision_profile, data.time, normal_load)


@pytest.mark.parametrize('backend', ['cpu', pytest.param('gpu', marks=CUDA), pytest.param('gpu_optimized', marks=CUDA)])
def test_mid360_timed_scan_resolves_each_tread(backend):
    sim = simulation('two_floor_stairs', backend)
    directions = [(0., -1.), (1., 0.), (0., 1.)]
    stamp = 0
    for i, (geom, center) in enumerate(tread_centers(sim)):
        # Observe each step from its approach. Direction is measured independently
        # of the tread mesh. Several physical steps form each 100 ms scan frame.
        direction = np.asarray(directions[0 if i < 8 else 1 if i < 17 else 2])
        yaw = np.arctan2(direction[1], direction[0])
        sim.data.qpos[:2] = center[:2] - 1.05 * direction
        sim.data.qpos[2] = center[2] + .23
        sim.data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(sim.model, sim.data)
        scan = None
        for _ in range(100_000_000 // sim.step_ns):
            stamp += sim.step_ns
            scan = sim.timed_scan(stamp)
        assert scan is not None
        aperture = sim.data.site('lidar')
        world = scan.xyz @ aperture.xmat.reshape(3, 3).T + aperture.xpos
        local = (world - center) @ sim.data.geom_xmat[geom.id].reshape(3, 3)
        inside = (abs(local[:, 0]) < .85 * geom.size[0]) & (abs(local[:, 1]) < .85 * geom.size[1])
        assert np.count_nonzero(inside & (abs(local[:, 2]) < .003)) >= 3, (geom.name, backend)


def test_factory_stl_is_clear_over_the_entire_stairs_footprint():
    plain = simulation('factory')
    built = simulation('factory_with_stairs')
    model = built.model
    vertices = []
    for gid in np.flatnonzero((model.geom_bodyid == model.body('measured_stairs').id)
                              & (model.geom_group == 1)):
        mesh = model.mesh(model.geom_dataid[gid])
        start, count = int(mesh.vertadr[0]), int(mesh.vertnum[0])
        local = model.mesh_vert[start:start+count]
        vertices.extend(local @ built.data.geom_xmat[gid].reshape(3, 3).T + built.data.geom_xpos[gid])
    lo, hi = np.min(vertices, axis=0), np.max(vertices, axis=0)
    assert 20. <= lo[0] < hi[0] <= 48. and -10. <= lo[1] < hi[1] <= 22.
    # Query the plain factory before installation, from above its roofs.
    for x in np.arange(lo[0] - .15, hi[0] + .3, .15):
        for y in np.arange(lo[1] - .15, hi[1] + .3, .15):
            height = 55. - terrain_clearance(plain.model, plain.data, (x, y, 55.))
            assert -.02 < height < .02, (x, y, height)
