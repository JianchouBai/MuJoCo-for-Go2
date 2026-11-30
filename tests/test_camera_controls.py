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


@pytest.fixture
def viewer(monkeypatch):
    display = Mock(spec=glfw)
    for name in ('MOUSE_BUTTON_LEFT', 'MOUSE_BUTTON_RIGHT', 'PRESS', 'RELEASE', 'KEY_F'):
        setattr(display, name, getattr(glfw, name))
    display.get_window_size.return_value = (640, 400)
    display.get_framebuffer_size.return_value = (1280, 800)
    monkeypatch.setitem(sys.modules, 'glfw', display)
    monkeypatch.setattr(mujoco, 'MjrContext', Mock())
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="base" pos="1 2 0.5">'
        '<freejoint/><geom size="0.2"/></body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    window = SimulationWindow(model, data)
    yield window, Mouse(display, window._window)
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
