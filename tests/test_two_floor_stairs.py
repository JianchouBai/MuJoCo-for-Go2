"""Checks on the measured treads, both installed worlds and the three MID360 backends."""
import os
from collections import Counter, defaultdict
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
VISIBLE = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
CONTACT = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)


def simulation(world, backend='cpu', *, collision_profile='full'):
    return Simulation(ASSETS, world_path(world, DESCRIPTION / 'worlds'),
                      payload_dir=DESCRIPTION / 'payload', lidar_backend=backend,
                      collision_profile=collision_profile)


def tread_center(sim, flight, step):
    geom = sim.model.geom(f'stairs_f{flight}_step{step:02d}')
    center = sim.data.geom_xpos[geom.id].copy()
    center[2] += geom.size[2]
    return geom, center


def tread_centers(sim, counts=(8, 9, 8)):
    for flight, count in enumerate(counts, 1):
        for step in range(1, count + 1):
            yield tread_center(sim, flight, step)


def ray(sim, xyz, direction, mask):
    gid = np.full(1, -1, np.int32)
    distance = mujoco.mj_ray(sim.model, sim.data, xyz, direction, mask, True, -1, gid)
    return distance, sim.model.geom(gid[0]).name if gid[0] >= 0 else None


def test_roof_stairs_have_welded_exterior_surfaces():
    for part in ('steps', 'walls'):
        mesh = DESCRIPTION / 'worlds/meshes' / f'factory_roof_{part}.obj'
        vertices = []
        edges = Counter()
        neighbors = defaultdict(set)
        for line in mesh.read_text().splitlines():
            if line.startswith('v '):
                vertices.append(tuple(map(float, line.split()[1:])))
            elif line.startswith('f '):
                points = [int(v.split('/')[0]) for v in line.split()[1:]]
                for a, b in zip(points, points[1:] + points[:1]):
                    edges[tuple(sorted((a, b)))] += 1
                    neighbors[a].add(b)
                    neighbors[b].add(a)
        assert len(set(vertices)) == len(vertices)
        assert set(edges.values()) == {2}  # closed surface, including the turns
        if part == 'steps':
            # All three flights and the landings share one exterior shell.
            seen = set()
            pending = [1]
            while pending:
                v = pending.pop()
                if v not in seen:
                    seen.add(v)
                    pending.extend(neighbors[v] - seen)
            assert len(seen) == len(vertices)


@pytest.mark.parametrize(('world', 'counts', 'widths', 'depths', 'height'), [
    ('two_floor_stairs', (8, 9, 8), (2.055, 2.147, 2.065), (.2965, .2952, .2982), 3.984),
    ('factory_with_stairs', (25, 25, 25), (2.06,) * 3, (.296,) * 3, 12.),
])
def test_mesh_and_collision_follow_the_staircase(world, counts, widths, depths, height):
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
    heights = [0.]
    run_ends = np.cumsum(counts)
    for index, (geom, center) in enumerate(tread_centers(sim, counts)):
        flight = np.searchsorted(run_ends, index, side='right')
        depth, width = sorted(2 * geom.size[:2])
        assert depth == pytest.approx(depths[flight], abs=.003)
        assert width == pytest.approx(widths[flight], abs=.003)
        assert geom.group == 3 and geom.contype == geom.conaffinity == 1
        axes = sim.data.geom_xmat[geom.id].reshape(3, 3)
        for u, v in ((0., 0.), (-.65, -.7), (.7, .6)):
            origin = center + axes[:, 0] * (u * geom.size[0]) + axes[:, 1] * (v * geom.size[1])
            origin[2] += .04
            visible_depth = terrain_clearance(sim.model, sim.data, origin)
            collision_depth, hit = ray(sim, origin, [0, 0, -1], CONTACT)
            assert hit == geom.name
            assert collision_depth == pytest.approx(.04, abs=.003)
            assert visible_depth == pytest.approx(collision_depth, abs=.003)
        heights.append(center[2])
    assert heights[-1] == pytest.approx(height, abs=.015)
    assert np.all((np.diff(heights) > .13) & (np.diff(heights) < .19))
    if world == 'factory_with_stairs':
        np.testing.assert_allclose(np.diff(heights), .16, atol=.001)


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
@pytest.mark.parametrize(('world', 'directions', 'steps'), [
    ('two_floor_stairs', [(0, -1), (1, 0), (0, 1)], [range(1, 9), range(1, 10), range(1, 9)]),
    ('factory_with_stairs', [(0, 1), (0, -1), (0, 1)], [(13,), (13,), (13,)]),
])
def test_mid360_timed_scan_resolves_stair_treads(backend, world, directions, steps):
    sim = simulation(world, backend)
    stamp = 0
    for flight, (uphill, targets) in enumerate(zip(directions, steps), 1):
        yaw = np.arctan2(uphill[1], uphill[0])
        for step in targets:
            geom, center = tread_center(sim, flight, step)
            # Aim uphill from the approach side of the chosen tread. Each published
            # scan accumulates returns over 100 ms at the physics timestep.
            sim.data.qpos[:2] = center[:2] - 1.05 * np.asarray(uphill)
            sim.data.qpos[2] = center[2] + .23
            sim.data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            mujoco.mj_forward(sim.model, sim.data)
            scan = None
            for _ in range(100_000_000 // sim.step_ns):
                stamp += sim.step_ns
                scan = sim.timed_scan(stamp)
            assert scan is not None
            aperture = sim.data.site('lidar')
            points = scan.xyz @ aperture.xmat.reshape(3, 3).T + aperture.xpos
            local = (points - center) @ sim.data.geom_xmat[geom.id].reshape(3, 3)
            inside = (abs(local[:, 0]) < .85 * geom.size[0]) & (abs(local[:, 1]) < .85 * geom.size[1])
            assert np.count_nonzero(inside & (abs(local[:, 2]) < .003)) >= 3, (geom.name, backend)


def test_factory_stair_footprint_is_clear_up_to_the_south_facade():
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
    # The six tanks stand west of the original northeast building. The new
    # stairwell runs along its southern face at y=23 in world coordinates.
    assert 53. - .005 <= lo[0] < hi[0] <= 81. + .005
    assert lo[1] < 23. and hi[1] == pytest.approx(23., abs=.01)
    for x in np.arange(lo[0] - .15, hi[0] + .3, .15):
        for y in np.arange(lo[1] - .15, 23. - .01, .15):
            height = 55. - terrain_clearance(plain.model, plain.data, (x, y, 55.))
            assert -.02 < height < .02, (x, y, height)


def test_factory_stair_crosses_onto_the_original_roof():
    sim = simulation('factory_with_stairs')
    last_tread = sim.model.geom('stairs_f3_step25')
    x_mid = sim.data.geom_xpos[last_tread.id, 0]
    roof_edge_y, roof_z = 23., 12.
    for x in (x_mid - .7, x_mid, x_mid + .7):
        for mask, roof_geom in ((VISIBLE, 'factory_surface'), (CONTACT, 'northeast_building')):
            for dy in (-.15, -.01, .01, .15, 1.25):
                distance, name = ray(sim, [x, roof_edge_y + dy, roof_z + .5], [0, 0, -1], mask)
                assert distance == pytest.approx(.5, abs=.003), (x, dy, name)
                if dy == 1.25:
                    assert name == roof_geom
            # The exit must also be open at body height across its usable width.
            distance, hit = ray(sim, [x, roof_edge_y - .15, roof_z + .32], [0, 1, 0], mask)
            assert distance < 0 or distance > 1.5, hit
    exit_xyz = sim.data.site('stairs_exit').xpos
    assert exit_xyz[1] >= roof_edge_y + 1.
    assert exit_xyz[2] == pytest.approx(roof_z, abs=.003)
    assert ray(sim, exit_xyz + [0, 0, .2], [0, 0, -1], CONTACT)[1] == 'northeast_building'


def test_factory_return_landings_have_continuous_outer_walls_and_open_turns():
    sim = simulation('factory_with_stairs')
    for geom, center in tread_centers(sim, (25, 25, 25)):
        for normal in ([-1., 0, 0], [1., 0, 0]):
            for mask in (VISIBLE, CONTACT):
                distance, hit = ray(sim, center + [0, 0, .35], normal, mask)
                assert distance == pytest.approx(geom.size[0], abs=.006), (geom.name, hit)
    for turn, outward_y in (('turn1', 1.), ('turn2', -1.)):
        start = sim.data.site(f'stairs_{turn}').xpos
        end = sim.data.site(f'stairs_{turn}_out').xpos
        assert end[0] > start[0] and end[1] == pytest.approx(start[1])
        cross = end[0] - start[0]
        # Sample along the full turn, including the joint between adjacent lanes.
        for x in np.linspace(start[0] - .6, end[0] + .6, 21):
            origin = [x, start[1], start[2] + .35]
            wall, _ = ray(sim, origin, [0, outward_y, 0], VISIBLE)
            contact_wall, _ = ray(sim, origin, [0, outward_y, 0], CONTACT)
            assert .65 < wall < 1.6, (turn, origin, wall)
            assert contact_wall == pytest.approx(wall, abs=.006)
            for mask in (VISIBLE, CONTACT):
                floor, _ = ray(sim, origin, [0, 0, -1], mask)
                assert floor == pytest.approx(.35, abs=.003)
        for mask in (VISIBLE, CONTACT):
            distance, hit = ray(sim, start + [0, 0, .35], [1, 0, 0], mask)
            assert distance < 0 or distance > cross + .3, (turn, hit)


def test_measured_stair_outer_walls_continue_around_turns():
    sim = simulation('two_floor_stairs')
    rotation = sim.data.body('measured_stairs').xmat.reshape(3, 3)
    for turn, side in (('turn1', -1.), ('turn2', 1.)):
        center = sim.data.site(f'stairs_{turn}').xpos
        for normal in ([side, 0, 0], [0, -1, 0]):
            direction = rotation @ normal
            tangent = np.cross([0, 0, 1], direction)
            for offset in (-.65, 0., .65):
                origin = center + tangent * offset + [0., 0., .4]
                visual, _ = ray(sim, origin, direction, VISIBLE)
                contact, _ = ray(sim, origin, direction, CONTACT)
                assert .65 < visual < 1.6, (turn, normal, offset, visual)
                assert contact == pytest.approx(visual, abs=.006)
