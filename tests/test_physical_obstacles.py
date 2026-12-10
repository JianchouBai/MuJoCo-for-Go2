"""Exercise the editor pool with native MuJoCo collision, rays and reset states."""
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from go2_mujoco_sim.obstacle_geometry import Obstacle
from go2_mujoco_sim.physical_obstacles import PhysicalObstacles, add_obstacle_bodies


SCENE = """<mujoco>
  <worldbody>
    <geom name="wall" type="box" pos="5 0 1" size=".1 2 1" group="1"/>
    <body name="existing" pos="2 3 4" mocap="true"><geom size=".1"/></body>
    <body name="probe" pos="0 0 .3"><freejoint/><geom type="sphere" size=".1"/></body>
  </worldbody>
  <keyframe>
    <key name="home" mpos="6 7 8" mquat="0 0 1 0" qpos="1 0 .3 1 0 0 0"/>
    <key name="other"/>
  </keyframe>
</mujoco>"""


def make_pool(spec, capacity, **kwargs):
    add_obstacle_bodies(spec, capacity)
    model = spec.compile()
    return model, PhysicalObstacles(model, capacity, **kwargs)


@pytest.fixture
def pool_scene():
    model, pool = make_pool(mujoco.MjSpec.from_string(SCENE), 2)
    return model, pool, mujoco.MjData(model)


def environment_ray(model, data):
    groups = np.array((0, 1, 0, 0, 0, 0), dtype=np.uint8)
    hit = np.array([-1], dtype=np.int32)
    distance = mujoco.mj_ray(model, data, (0, 0, .3), (1, 0, 0), groups, True, -1, hit)
    return distance, hit[0]


def test_edit_mapping_follows_the_rendered_geometry_and_reuses_slots(pool_scene):
    model, pool, data = pool_scene
    placed = (Obstacle('cylinder', (1, 0)), Obstacle('box', (2, 0)), Obstacle('box', (3, 0)))
    pool.apply(data, placed)
    mujoco.mj_forward(model, data)
    ids = pool.ids_for(placed)
    assert len(set(ids)) == 3
    for (gid, bid), z in zip(ids, (.4, .25, .25)):
        assert gid in pool.geom_ids
        assert model.geom_bodyid[gid] == bid
        assert data.geom_xpos[gid, 2] == z
    assert environment_ray(model, data) == pytest.approx((.75, ids[0][0]))

    edited = (placed[2], Obstacle('cylinder', (4, 1)))
    pool.apply(data, edited)
    mujoco.mj_forward(model, data)
    assert pool.ids_for(edited) == (ids[1], ids[0])
    assert environment_ray(model, data) == pytest.approx((2.75, ids[1][0]))
    pool.apply(data, ())
    mujoco.mj_forward(model, data)
    assert environment_ray(model, data) == pytest.approx((4.9, model.geom('wall').id))


@pytest.mark.parametrize('invalid', [
    (Obstacle('box', (1, 1)),) * 3,
    (Obstacle('cone', (1, 1)),),
    (Obstacle('cylinder', (float('nan'), 1)),),
    (Obstacle('box', (1, 2, 3)),),
])
def test_rejected_edits_leave_the_last_layout_intact(pool_scene, invalid):
    _, pool, data = pool_scene
    pool.apply(data, (Obstacle('box', (1, 2)),))
    before = data.mocap_pos.copy()
    with pytest.raises(ValueError):
        pool.apply(data, (Obstacle('cylinder', (3, 4)), *invalid))
    np.testing.assert_array_equal(data.mocap_pos, before)


def test_fresh_data_and_keyframes_park_editor_only_and_preserve_scene_scale(pool_scene):
    model, pool, data = pool_scene
    original = mujoco.MjModel.from_xml_string(SCENE)
    assert model.stat.extent == pytest.approx(original.stat.extent)
    np.testing.assert_array_equal(model.stat.center, original.stat.center)
    existing = model.body('existing').mocapid[0]
    for key in (None, 'home', 'other'):
        if key is not None:
            pool.apply(data, (Obstacle('box', (0, 0)),))
            mujoco.mj_resetDataKeyframe(model, data, model.key(key).id)
        expected = mujoco.MjData(original)
        if key is not None:
            mujoco.mj_resetDataKeyframe(original, expected, original.key(key).id)
        mujoco.mj_forward(model, data)
        np.testing.assert_array_equal(data.qpos, expected.qpos)
        np.testing.assert_array_equal(data.mocap_pos[existing], expected.mocap_pos[0])
        np.testing.assert_array_equal(data.mocap_quat[existing], expected.mocap_quat[0])
        assert data.ncon == 0
        assert environment_ray(model, data) == pytest.approx((4.9, model.geom('wall').id))
        for gid in pool.geom_ids:
            assert np.linalg.norm(data.geom_xpos[gid]) > 170  # factory boundary + MID360 range


@pytest.mark.parametrize('kind', ['box', 'cylinder'])
def test_robot_contacts_follow_fixed_obstacle_through_move_and_delete(kind):
    assets = Path(os.environ.get('GO2_MUJOCO_ASSETS', Path(__file__).resolve().parents[1] / '.assets'))
    spec = mujoco.MjSpec.from_file(str(assets / 'models/unitree_go2/go2_mjx.xml'))
    model, pool = make_pool(spec, 1)
    data = mujoco.MjData(model)
    # The front of the trunk is at x=.34 m. Approach with a 1 cm overlap,
    # leaving the legs clear so the contact acts along the world X axis.
    placed = (Obstacle(kind, (.58, 0.)),)
    gid, _ = pool.ids_for(placed)[0]

    def contacts():
        return [c for c in data.contact if gid in (c.geom1, c.geom2)]

    data.qvel[0] = .2
    pool.apply(data, placed)
    mujoco.mj_forward(model, data)
    assert any(c.efc_address >= 0 for c in contacts())
    center = data.geom_xpos[gid].copy()
    initial_x = data.qpos[0]
    mujoco.mj_step(model, data, nstep=10)
    assert data.qpos[0] < initial_x
    np.testing.assert_array_equal(data.geom_xpos[gid], center)
    mujoco.mj_resetData(model, data)
    pool.apply(data, (Obstacle(kind, (2.58, 0)),))
    mujoco.mj_forward(model, data)
    assert not contacts()
    data.qpos[0] = 2.
    mujoco.mj_forward(model, data)
    assert contacts()
    pool.apply(data, ())
    mujoco.mj_forward(model, data)
    assert not contacts()


def test_parking_accounts_for_custom_spawn_height_and_lidar_range():
    spec = mujoco.MjSpec.from_string("""<mujoco>
      <statistic center="0 0 0" extent="1"/>
      <worldbody><body><freejoint/><geom size=".1"/><site name="lidar" pos="0 0 .3"/></body></worldbody>
      <keyframe><key name="home" qpos="0 0 30000 1 0 0 0"/></keyframe>
    </mujoco>""")
    model, pool = make_pool(spec, 2, max_range=50000.)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
    mujoco.mj_forward(model, data)
    sensor_z = data.site('lidar').xpos[2]
    for gid in pool.geom_ids:
        assert data.geom_xpos[gid, 2] - model.geom_rbound[gid] > sensor_z + 50000.
