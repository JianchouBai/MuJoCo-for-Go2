import os
import sys
from pathlib import Path
from unittest.mock import Mock

import glfw
import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/go2_mujoco_sim'))
from go2_mujoco_sim.render_window import SimulationWindow


class Mouse:
    """Deliver window-system events to the callbacks installed by the viewer."""

    def __init__(self, display, window):
        self.display = display
        self.window = window

    def emit(self, register, *args):
        registration = register.call_args
        if registration:
            registration.args[1](self.window, *args)

    def button(self, button, action, x, y):
        self.display.get_cursor_pos.return_value = (x, y)
        self.emit(self.display.set_mouse_button_callback, button, action, 0)

    def move(self, x, y):
        self.display.get_cursor_pos.return_value = (x, y)
        self.emit(self.display.set_cursor_pos_callback, x, y)

    def click(self, x, y):
        self.move(x, y)
        self.button(glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, x, y)
        self.button(glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, x, y)


@pytest.fixture
def display(monkeypatch):
    display = Mock(spec=glfw)
    for name in ('MOUSE_BUTTON_LEFT', 'MOUSE_BUTTON_RIGHT', 'PRESS', 'RELEASE', 'KEY_F',
                 'KEY_ESCAPE', 'KEY_DELETE', 'KEY_BACKSPACE', 'KEY_S'):
        setattr(display, name, getattr(glfw, name))
    display.get_window_size.return_value = (640, 400)
    display.get_framebuffer_size.return_value = (1280, 800)
    monkeypatch.setitem(sys.modules, 'glfw', display)
    monkeypatch.setattr(mujoco, 'MjrContext', Mock())
    monkeypatch.setattr(mujoco, 'mjr_render', Mock())
    monkeypatch.setattr(mujoco, 'mjr_drawPixels', Mock())
    return display


@pytest.fixture
def viewer(display):
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="base" pos="1 2 0.5">'
        '<freejoint/><geom size="0.2"/></body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    window = SimulationWindow(model, data)
    yield window, Mouse(display, window._window)
    window.close()


@pytest.fixture
def physical_viewer(display, request):
    from go2_mujoco_sim.physical_obstacles import PhysicalObstacles, add_obstacle_bodies

    spec = mujoco.MjSpec.from_string(
        '<mujoco><statistic extent="3"/><worldbody><geom type="plane" size="5 5 .1"/>'
        '<body name="base" pos="1 2 .5"><freejoint/><geom size=".2"/></body>'
        '</worldbody></mujoco>')
    capacity = getattr(request, 'param', 1)
    add_obstacle_bodies(spec, capacity)
    model = spec.compile()
    pool = PhysicalObstacles(model, capacity)
    live = mujoco.MjData(model)
    changes = []
    window = SimulationWindow(model, live, physical_obstacles=pool,
                              on_obstacles_changed=changes.append)
    yield window, Mouse(display, window._window), live, changes
    window.close()


def test_default_frame_rate_and_shadow_toggle(viewer):
    window, mouse = viewer
    flag = mujoco.mjtRndFlag.mjRND_SHADOW
    assert window._frame_period == pytest.approx(1 / 30)
    for expected in (False, True, False):
        window.render()
        assert bool(window._scene.flags[flag]) is expected
        mouse.emit(mouse.display.set_key_callback, glfw.KEY_S, 0, glfw.PRESS, 0)


def test_requested_shadows_are_enabled_at_open(display):
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="base"/></worldbody></mujoco>')
    window = SimulationWindow(model, mujoco.MjData(model), shadows=True)
    try:
        window.render()
        assert window._scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]
    finally:
        window.close()


@pytest.mark.parametrize('physical_viewer', [2], indirect=True)
def test_only_active_slots_reach_renderer(physical_viewer, monkeypatch):
    from go2_mujoco_sim.obstacle_geometry import Obstacle

    window, _, _, _ = physical_viewer
    geom_type = mujoco.mjtObj.mjOBJ_GEOM
    model = window._model
    pool = window._physical_obstacles
    layouts = [(), (Obstacle('cylinder', (2., 1.)),), (Obstacle('box', (3., 0.)),
               Obstacle('cylinder', (2., 1.))), ()]
    for layout in layouts:
        window._set_obstacles(layout)
        expected = {gid for gid, _ in pool.ids_for(layout)}

        def inspect_render(viewport, scene, context):
            rendered = {geom.objid: geom for geom in scene.geoms[:scene.ngeom]
                        if geom.objtype == geom_type}
            assert rendered.keys() & pool.geom_ids == expected
            assert len(rendered) == scene.ngeom == window._base_geoms
            assert set(rendered) == (set(range(model.ngeom)) - pool.geom_ids) | expected
            for gid, geom in rendered.items():
                assert geom.type == model.geom_type[gid]
                np.testing.assert_allclose(geom.pos, window._data.geom_xpos[gid], atol=1e-6)
                np.testing.assert_allclose(geom.rgba, model.geom_rgba[gid])

        monkeypatch.setattr(mujoco, 'mjr_render', inspect_render)
        window.render()


def test_overview_frames_the_stairs_and_rotates_before_following_go2(display):
    from go2_mujoco_sim.core import Simulation

    root = Path(__file__).resolve().parents[1]
    description = root / 'src/go2_mujoco_description'
    sim = Simulation(Path(os.environ.get('GO2_MUJOCO_ASSETS', root / '.assets')),
                     description / 'worlds/two_floor_stairs.xml', payload_dir=description / 'payload')
    window = SimulationWindow(sim.model, sim.data)
    try:
        camera = window._camera
        assert camera.type == mujoco.mjtCamera.mjCAMERA_FREE
        np.testing.assert_allclose(camera.lookat, sim.model.stat.center)
        eye = mujoco.mjv_averageCamera(*window._scene.camera)
        # Both the robot and the full height and perimeter of the stair must fit.
        points = [sim.data.body('base').xpos]
        for i in range(sim.model.ngeom):
            if sim.model.geom(i).name.startswith('stairs_f') and '_step' in sim.model.geom(i).name:
                points.append(sim.data.geom_xpos[i])
        assert len(points) == 26
        rays = np.asarray(points) - eye.pos
        depth = rays @ eye.forward
        assert (depth > eye.frustum_near).all()
        height = .5 * (eye.frustum_top - eye.frustum_bottom) * depth / eye.frustum_near
        width, pixels_high = display.get_framebuffer_size.return_value
        assert (np.abs(rays @ eye.up) < height).all()
        assert (np.abs(rays @ np.cross(eye.forward, eye.up)) < height * width / pixels_high).all()

        mouse = Mouse(display, window._window)
        azimuth = camera.azimuth
        mouse.move(200, 150)
        mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 200, 150)
        mouse.move(240, 150)
        mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 240, 150)
        assert camera.azimuth != azimuth
        assert camera.type == mujoco.mjtCamera.mjCAMERA_FREE
        mouse.emit(display.set_key_callback, glfw.KEY_F, 0, glfw.PRESS, 0)
        assert camera.type == mujoco.mjtCamera.mjCAMERA_TRACKING
        assert camera.trackbodyid == sim.model.body('base').id
    finally:
        window.close()


@pytest.mark.parametrize('live_at_press', [(200, 150), (240, 170)],
                         ids=['immediate', 'queued-short-drag'])
def test_orbit_uses_event_positions_and_logical_window_height(viewer, live_at_press):
    window, mouse = viewer
    camera = window._camera
    azimuth, elevation = camera.azimuth, camera.elevation
    mouse.move(200, 150)
    # X11 can return the final OS pointer position while dispatching the earlier press.
    mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, *live_at_press)
    mouse.move(240, 170)
    mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 240, 170)
    mouse.move(600, 20)
    assert camera.azimuth == pytest.approx(azimuth - 18)
    assert camera.elevation == pytest.approx(elevation - 9)
    assert camera.type == mujoco.mjtCamera.mjCAMERA_TRACKING


def test_drag_after_cursor_reentry_uses_fresh_position(viewer):
    window, mouse = viewer
    azimuth = window._camera.azimuth
    mouse.move(500, 350)
    mouse.emit(mouse.display.set_cursor_enter_callback, False)
    mouse.emit(mouse.display.set_cursor_enter_callback, True)
    mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 20, 20)
    mouse.move(40, 20)
    assert window._camera.azimuth == pytest.approx(azimuth - 9)


def test_pan_uses_current_screen_plane_and_f_restores_tracking(viewer):
    window, mouse = viewer
    camera = window._camera
    base = window._model.body('base').id
    body_focus = window._data.subtree_com[base].copy()
    mouse.emit(mouse.display.set_scroll_callback, 0, 1)
    mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 20, 20)
    mouse.move(60, 30)
    mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 60, 30)
    orbit = (camera.azimuth, camera.elevation, camera.distance)

    # Send orbit and pan before a draw, as can occur during a single poll_events().
    mouse.move(200, 150)
    mouse.button(glfw.MOUSE_BUTTON_RIGHT, glfw.PRESS, 200, 150)
    mouse.move(240, 170)
    mouse.button(glfw.MOUSE_BUTTON_RIGHT, glfw.RELEASE, 240, 170)
    assert camera.type == mujoco.mjtCamera.mjCAMERA_FREE
    mujoco.mjv_updateCamera(window._model, window._data, camera, window._scene)
    eye = window._scene.camera[0]
    shift = camera.lookat - body_focus
    assert np.dot(shift, eye.forward) == pytest.approx(0, abs=1e-6)
    height_at_focus = 2 * camera.distance * np.tan(np.deg2rad(45) / 2)
    assert np.dot(shift, np.cross(eye.forward, eye.up)) == pytest.approx(-0.1 * height_at_focus)
    assert np.dot(shift, eye.up) == pytest.approx(0.05 * height_at_focus)
    free_focus = camera.lookat.copy()

    window._data.qpos[0] += 2
    mujoco.mj_forward(window._model, window._data)
    mujoco.mjv_updateCamera(window._model, window._data, camera, window._scene)
    np.testing.assert_allclose(camera.lookat, free_focus)
    mouse.emit(mouse.display.set_key_callback, glfw.KEY_F, 0, glfw.PRESS, 0)
    mujoco.mjv_updateCamera(window._model, window._data, camera, window._scene)
    assert camera.type == mujoco.mjtCamera.mjCAMERA_TRACKING
    assert camera.trackbodyid == base
    np.testing.assert_allclose(camera.lookat, window._data.subtree_com[base])
    assert (camera.azimuth, camera.elevation, camera.distance) == orbit


def test_right_click_and_unavailable_height_do_not_detach(viewer):
    window, mouse = viewer
    mouse.button(glfw.MOUSE_BUTTON_RIGHT, glfw.PRESS, 100, 120)
    mouse.move(100, 120)
    mouse.display.get_window_size.return_value = (640, 0)
    mouse.move(120, 135)
    mouse.button(glfw.MOUSE_BUTTON_RIGHT, glfw.RELEASE, 120, 135)
    mouse.display.get_window_size.return_value = (640, 400)
    mouse.move(300, 30)
    assert window._camera.type == mujoco.mjtCamera.mjCAMERA_TRACKING


def test_wheel_zooms_in_and_out_while_following(viewer):
    window, mouse = viewer
    before = window._camera.distance
    mouse.emit(mouse.display.set_scroll_callback, 0, 1)
    closer = window._camera.distance
    assert 0 < closer < before
    mouse.emit(mouse.display.set_scroll_callback, 0, -1)
    assert window._camera.distance > closer
    assert window._camera.type == mujoco.mjtCamera.mjCAMERA_TRACKING


@pytest.mark.parametrize(('tool_x', 'kind'), [(55, mujoco.mjtGeom.mjGEOM_BOX),
                                             (97, mujoco.mjtGeom.mjGEOM_CYLINDER)])
def test_preview_place_drag_and_delete_in_window(viewer, tool_x, kind):
    window, mouse = viewer
    window.render()
    base_geoms = window._scene.ngeom
    physics_geoms = window._model.ngeom
    original_camera = (window._camera.azimuth, window._camera.elevation)
    mouse.click(tool_x, 35)
    mouse.move(445, 320)
    window.render()
    assert window._scene.ngeom == base_geoms + 1
    shape = window._scene.geoms[base_geoms]
    assert shape.type == kind and 0 < shape.rgba[3] < 1
    preview = shape.pos.copy()
    mouse.click(445, 320)
    window.render()
    assert shape.rgba[3] == 1 and window._scene.ngeom == base_geoms + 1
    np.testing.assert_allclose(shape.pos, preview)

    mouse.move(445, 313)
    mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 445, 313)
    mouse.move(510, 330)
    mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 510, 330)
    window.render()
    assert np.linalg.norm(shape.pos[:2] - preview[:2]) > .1
    assert shape.pos[2] == preview[2]
    assert (window._camera.azimuth, window._camera.elevation) == original_camera
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        mouse.click(139, 35)
    else:
        mouse.emit(mouse.display.set_key_callback, glfw.KEY_DELETE, 0, glfw.PRESS, 0)
    window.render()
    assert window._scene.ngeom == base_geoms
    assert window._model.ngeom == physics_geoms


def test_escape_cancels_preview_and_leaves_viewer_open(viewer):
    window, mouse = viewer
    window.render()
    base_geoms = window._scene.ngeom
    mouse.click(97, 35)
    mouse.move(390, 330)
    window.render()
    assert window._scene.ngeom == base_geoms + 1
    escape = (glfw.KEY_ESCAPE, 0, glfw.PRESS, 0)
    mouse.emit(mouse.display.set_key_callback, *escape)
    window.is_running()
    mouse.display.set_window_should_close.assert_not_called()
    mouse.click(390, 330)
    window.render()
    assert window._scene.ngeom == base_geoms
    mouse.emit(mouse.display.set_key_callback, *escape)
    mouse.display.set_window_should_close.assert_called_once_with(window._window, True)


def test_select_earlier_obstacle_and_delete_only_that_shape(viewer):
    window, mouse = viewer
    window.render()
    base_geoms = window._scene.ngeom
    mouse.click(55, 35)
    mouse.click(220, 325)
    mouse.click(97, 35)
    mouse.click(445, 320)
    window.render()
    assert window._scene.ngeom == base_geoms + 2
    remaining_position = window._scene.geoms[base_geoms + 1].pos.copy()
    mouse.click(220, 319)
    mouse.click(139, 35)
    window.render()
    assert window._scene.ngeom == base_geoms + 1
    remaining = window._scene.geoms[base_geoms]
    assert remaining.type == mujoco.mjtGeom.mjGEOM_CYLINDER
    np.testing.assert_allclose(remaining.pos, remaining_position)


def test_click_over_robot_cannot_place_hidden_obstacle_on_ground_behind_it(viewer):
    window, mouse = viewer
    window.render()
    base_geoms = window._scene.ngeom
    mouse.click(97, 35)
    mouse.click(320, 200)  # The tracked base is centered here.
    window.render()
    assert window._scene.ngeom == base_geoms
    mouse.click(445, 320)
    window.render()
    assert window._scene.ngeom == base_geoms + 1


def test_click_on_existing_shape_keeps_placement_tool_armed(viewer):
    window, mouse = viewer
    window.render()
    base_geoms = window._scene.ngeom
    mouse.click(55, 35)
    mouse.click(445, 320)
    mouse.click(55, 35)
    mouse.click(445, 320)
    window.render()
    assert window._scene.ngeom == base_geoms + 1
    mouse.click(220, 325)
    window.render()
    assert window._scene.ngeom == base_geoms + 2


def test_cannot_place_or_drag_object_past_visible_far_plane(viewer):
    window, mouse = viewer
    window._model.vis.map.zfar = 8 / window._model.stat.extent
    window.render()
    base_geoms = window._scene.ngeom
    mouse.click(55, 35)
    mouse.click(445, 70)  # Below the horizon but outside this scene's eight-metre clip.
    window.render()
    assert window._scene.ngeom == base_geoms
    mouse.click(445, 320)
    window.render()
    shape = window._scene.geoms[base_geoms]
    center = shape.pos.copy()
    mouse.move(445, 313)
    mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 445, 313)
    mouse.move(445, 70)
    mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 445, 70)
    window.render()
    np.testing.assert_allclose(shape.pos, center)


def test_far_clipped_obstacle_does_not_intercept_orbit(viewer):
    window, mouse = viewer
    window.render()
    mouse.click(55, 35)
    mouse.click(445, 320)
    # Moving the far plane in hides the placed cube while keeping its screen projection.
    window._model.vis.map.zfar = 1.0 / window._model.stat.extent
    window.render()
    azimuth = window._camera.azimuth
    mouse.move(445, 313)
    mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 445, 313)
    mouse.move(465, 313)
    assert window._camera.azimuth != azimuth


def test_click_after_zoom_uses_updated_camera_before_the_next_draw(viewer):
    from go2_mujoco_sim.obstacle_geometry import cursor_ray, ground_xy

    window, mouse = viewer
    window.render()
    mouse.click(55, 35)
    mouse.emit(mouse.display.set_scroll_callback, 0, 3)
    reference_view = mujoco.MjvScene(window._model, maxgeom=1)
    mujoco.mjv_updateCamera(window._model, window._data, window._camera, reference_view)
    ray = cursor_ray(reference_view, 445, 320, (640, 400), (1280, 800))
    mouse.click(445, 320)
    assert window._obstacles[0].xy == pytest.approx(ground_xy(ray))


def test_native_obstacle_editing_and_stale_snapshot(physical_viewer):
    window, mouse, live, changes = physical_viewer
    initial_mocap = live.mocap_pos.copy()
    model_colors = window._model.geom_rgba.copy()
    window.render()
    mouse.click(55, 35)
    mouse.move(445, 320)
    window.render()
    preview = window._scene.geoms[window._scene.ngeom - 1]
    assert preview.objid == -1 and 0 < preview.rgba[3] < 1
    assert not changes

    window.snapshots.publish(live)
    mouse.click(445, 320)
    placed, = changes
    assert isinstance(placed, tuple)
    original_xy = placed[0].xy
    window.render()
    # A native box at floor height is rendered once, even with a pre-edit snapshot pending.
    boxes = [g for g in window._scene.geoms[:window._scene.ngeom]
             if g.type == mujoco.mjtGeom.mjGEOM_BOX and abs(g.pos[2] - .25) < 1e-5]
    box, = boxes
    assert box.objtype == mujoco.mjtObj.mjOBJ_GEOM
    np.testing.assert_allclose(box.pos[:2], original_xy, atol=1e-6)
    geom_id = box.objid
    # Selection changes the scene color without writing the model used by the physics thread.
    assert not np.array_equal(box.rgba, window._model.geom_rgba[geom_id])
    np.testing.assert_array_equal(window._model.geom_rgba, model_colors)
    np.testing.assert_array_equal(live.mocap_pos, initial_mocap)
    mouse.emit(mouse.display.set_key_callback, glfw.KEY_ESCAPE, 0, glfw.PRESS, 0)
    window.render()
    np.testing.assert_allclose(box.rgba, window._model.geom_rgba[geom_id])
    assert len(changes) == 1

    mouse.move(445, 313)
    mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 445, 313)
    mouse.move(448, 313)  # Still above the grabbed box.
    assert len(changes) == 2 and changes[-1][0].xy != original_xy
    mouse.move(448, 313)
    assert len(changes) == 2
    mouse.move(510, 330)
    mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 510, 330)
    moved, = changes[-1]
    assert np.linalg.norm(np.subtract(moved.xy, original_xy)) > .1
    np.testing.assert_allclose(window._data.geom_xpos[geom_id, :2], moved.xy)
    assert placed[0].xy == original_xy

    # The new location can be picked and deleted before the next frame.
    window._physical_obstacles.apply(live, changes[-1])
    window.snapshots.publish(live)
    mouse.click(510, 330)
    mouse.click(139, 35)
    assert changes[-1] == ()
    window.render()
    assert abs(window._data.geom_xpos[geom_id, 2] - .25) > 1


def test_native_capacity_feedback_and_reuse(physical_viewer, monkeypatch):
    window, mouse, _, changes = physical_viewer
    overlay = Mock()
    monkeypatch.setattr(mujoco, 'mjr_overlay', overlay)
    mouse.click(55, 35)
    mouse.click(445, 320)
    mouse.click(55, 35)
    window.render()
    text = overlay.call_args.args[3].lower()
    assert 'box' in text and '1' in text
    assert len(changes) == 1
    mouse.click(97, 35)
    mouse.click(445, 320)  # The existing box occludes this floor point.
    assert len(changes) == 1
    mouse.click(220, 325)
    assert [item.kind for item in changes[-1]] == ['box', 'cylinder']
    mouse.click(445, 313)
    mouse.click(139, 35)
    assert [item.kind for item in changes[-1]] == ['cylinder']
    mouse.click(55, 35)
    mouse.click(445, 320)
    assert [item.kind for item in changes[-1]] == ['cylinder', 'box']


@pytest.mark.parametrize('physical_viewer', [2], indirect=True)
def test_drag_cannot_cross_the_visible_top_of_another_box(physical_viewer):
    window, mouse, _, changes = physical_viewer
    window._camera.elevation = -90
    window.render()
    for x in (220, 445):
        mouse.click(55, 35)
        mouse.click(x, 320)
    mouse.move(220, 320)
    mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 220, 320)
    mouse.move(445, 320)
    mouse.button(glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 445, 320)
    assert len(changes) == 2
    mouse.click(139, 35)
    assert changes[-1] == (changes[1][1],)
