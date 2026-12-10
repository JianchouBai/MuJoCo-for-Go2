from pathlib import Path
import sys

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/go2_mujoco_sim'))
from go2_mujoco_sim.obstacle_geometry import (
    Obstacle, add_obstacle_geoms, closest_pick, cursor_ray, ground_xy,
)


def test_cursor_projection_uses_mono_camera_framebuffer_aspect_and_logical_coordinates():
    model = mujoco.MjModel.from_xml_string('<mujoco/>')
    scene = mujoco.MjvScene(model, maxgeom=1)
    for eye, x in zip(scene.camera, (1.95, 2.05)):
        eye.pos[:] = (x, 3, 4)
        eye.forward[:] = (0, 0, -1)
        eye.up[:] = (0, 1, 0)
        eye.frustum_near = 1
        eye.frustum_bottom = -1
        eye.frustum_top = 1

    window, framebuffer = (400, 300), (900, 600)
    origin, direction = cursor_ray(scene, 200, 150, window, framebuffer)
    np.testing.assert_allclose(origin, (2, 3, 4))
    np.testing.assert_allclose(direction, (0, 0, -1))
    ray = cursor_ray(scene, 300, 75, window, framebuffer)
    assert np.linalg.norm(ray[1]) == pytest.approx(1)
    assert ground_xy(ray) == pytest.approx((5, 5))
    assert cursor_ray(scene, 200, 150, window, (0, 0)) is None


@pytest.mark.parametrize('direction', [(1, 0, 0), (0, 0, 1)])
def test_ground_intersection_must_be_in_front_of_camera(direction):
    assert ground_xy(((2, 3, 4), direction)) is None


def test_projection_at_drag_height():
    ray = ((2, 3, 1), (.6, 0, -.8))
    assert ground_xy(ray, z=.4) == pytest.approx((2.45, 3))
    assert ground_xy(ray, z=1.4) is None


def test_pick_nearest_surface_with_real_cylinder_and_cube_extents():
    objects = [Obstacle('box', (0, 0)), Obstacle('cylinder', (2, 0))]
    side_ray = ((4, 0, .3), (-1, 0, 0))
    assert closest_pick(objects, side_ray) == pytest.approx((1, 1.75))
    assert closest_pick(objects, side_ray, max_distance=1.70) is None
    assert closest_pick(objects, ((4, 0, .78), (-1, 0, 0))) == pytest.approx((1, 1.75))
    assert closest_pick(objects, ((4, 0, .82), (-1, 0, 0))) is None
    assert closest_pick(objects, ((2.2, .2, 2), (0, 0, -1))) is None
    assert closest_pick(objects, ((.2, .2, 2), (0, 0, -1))) == pytest.approx((0, 1.5))
    assert closest_pick(objects, ((2, .1, 2), (0, 0, -1))) == pytest.approx((1, 1.2))


def test_render_appends_grounded_shapes_and_respects_scene_capacity():
    model = mujoco.MjModel.from_xml_string('<mujoco/>')
    scene = mujoco.MjvScene(model, maxgeom=5)
    scene.ngeom = 1
    objects = [Obstacle('box', (1, -2)), Obstacle('cylinder', (-1, 2))]
    add_obstacle_geoms(scene, objects, 0, objects[0])
    assert scene.ngeom == 4
    box, cylinder, preview = scene.geoms[1:4]
    assert box.type == mujoco.mjtGeom.mjGEOM_BOX
    assert cylinder.type == mujoco.mjtGeom.mjGEOM_CYLINDER
    np.testing.assert_allclose(box.pos, (1, -2, .25))
    np.testing.assert_allclose(cylinder.pos, (-1, 2, .4))
    np.testing.assert_allclose(box.size, (.25, .25, .25))
    np.testing.assert_allclose(cylinder.size, (.25, .25, .4))
    assert box.rgba[3] == cylinder.rgba[3] == 1
    assert 0 < preview.rgba[3] < 1
    add_obstacle_geoms(scene, objects, None, objects[1])
    assert scene.ngeom == 5
    assert not np.array_equal(box.rgba, scene.geoms[4].rgba)
