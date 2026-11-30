"""Render the latest physics snapshot on the GLFW main thread."""

from threading import Lock
from time import monotonic

import mujoco
import numpy as np


class LatestState:
    """One producer, one viewer. Only the pending array reference is locked."""

    def __init__(self, model):
        self._model = model
        self._fields = mujoco.mjtState.mjSTATE_INTEGRATION
        self._size = mujoco.mj_stateSize(model, self._fields)
        self._lock = Lock()
        self._pending = None

    def publish(self, data):
        state = np.empty(self._size)
        mujoco.mj_getState(self._model, data, state, self._fields)
        with self._lock:
            self._pending = state

    def apply(self, data):
        with self._lock:
            state = self._pending
            self._pending = None
        if state is None:
            return False
        mujoco.mj_setState(self._model, data, state, self._fields)
        mujoco.mj_forward(self._model, data)
        return True


class SimulationWindow:
    def __init__(self, model, data, fps=15):
        import glfw

        if fps <= 0:
            raise ValueError('gui_fps must be positive')
        if not glfw.init():
            raise RuntimeError('GLFW could not initialize a display. Set gui:=false for headless use.')

        self._glfw = glfw
        self._mujoco = mujoco
        self._model = model
        self._window = None
        self._render_context = None
        self._frame_period = 1.0 / fps
        self._drag_button = None
        self._last_cursor = None
        try:
            self._window = glfw.create_window(1024, 768, 'Go2 MuJoCo', None, None)
            if not self._window:
                raise RuntimeError('GLFW could not create the Go2 MuJoCo OpenGL window.')
            glfw.make_context_current(self._window)
            glfw.swap_interval(0)
            self.snapshots = LatestState(model)
            self._data = mujoco.MjData(model)
            self.snapshots.publish(data)
            self.snapshots.apply(self._data)
            self._option = mujoco.MjvOption()
            self._camera = mujoco.MjvCamera()
            self._camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self._camera.trackbodyid = model.body('base').id
            self._camera.distance = 4.0
            self._camera.azimuth = 130.0
            self._camera.elevation = -20.0
            self._scene = mujoco.MjvScene(model, maxgeom=2000)
            self._render_context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
            # Establish the tracked focus even if input arrives before the first draw.
            mujoco.mjv_updateCamera(model, self._data, self._camera, self._scene)
            glfw.set_mouse_button_callback(self._window, self._on_mouse_button)
            glfw.set_cursor_pos_callback(self._window, self._on_cursor)
            glfw.set_cursor_enter_callback(self._window, self._on_cursor_enter)
            glfw.set_scroll_callback(self._window, self._on_scroll)
            glfw.set_key_callback(self._window, self._on_key)
        except BaseException:
            self.close()
            raise

    def _on_mouse_button(self, window, button, action, mods):
        glfw = self._glfw
        if button not in (glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT):
            return
        if action == glfw.PRESS:
            self._drag_button = button
            # On X11 a live query can be ahead of pending motion events.
            if self._last_cursor is None:
                self._last_cursor = glfw.get_cursor_pos(window)
        elif button == self._drag_button:
            self._drag_button = None

    def _on_cursor_enter(self, window, entered):
        self._last_cursor = None

    def _on_cursor(self, window, x, y):
        previous = self._last_cursor
        self._last_cursor = (x, y)
        if self._drag_button is None or previous is None:
            return
        last_x, last_y = previous
        _, height = self._glfw.get_window_size(window)
        if not height or (x == last_x and y == last_y):
            return
        dx, dy = (x - last_x) / height, (y - last_y) / height
        mujoco = self._mujoco
        if self._drag_button == self._glfw.MOUSE_BUTTON_LEFT:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_V
        else:
            self._camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            # An orbit and a pan can arrive between draws. Use the current view axes.
            mujoco.mjv_updateCamera(self._model, self._data, self._camera, self._scene)
            # MOVE_V_REL takes model-space distances along the camera's right/up axes.
            span = self._camera.distance * mujoco.mjv_frustumHeight(self._scene)
            dx, dy = -dx * span, dy * span
            action = mujoco.mjtMouse.mjMOUSE_MOVE_V_REL
        mujoco.mjv_moveCamera(self._model, action, dx, dy, self._scene, self._camera)

    def _on_scroll(self, window, xoffset, yoffset):
        mujoco = self._mujoco
        mujoco.mjv_moveCamera(self._model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                              0, 0.05 * yoffset, self._scene, self._camera)

    def _on_key(self, window, key, scancode, action, mods):
        if key == self._glfw.KEY_F and action == self._glfw.PRESS:
            self._camera.type = self._mujoco.mjtCamera.mjCAMERA_TRACKING
            self._mujoco.mjv_updateCamera(self._model, self._data, self._camera, self._scene)

    def is_running(self):
        self._glfw.poll_events()
        if self._glfw.get_key(self._window, self._glfw.KEY_ESCAPE) == self._glfw.PRESS:
            self._glfw.set_window_should_close(self._window, True)
        return not self._glfw.window_should_close(self._window)

    def run(self, keep_running):
        next_frame = monotonic()
        while keep_running() and self.is_running():
            now = monotonic()
            if now < next_frame:
                self._glfw.wait_events_timeout(min(next_frame - now, 0.1))
                continue
            next_frame = now + self._frame_period
            self.render()

    def render(self):
        glfw = self._glfw
        width, height = glfw.get_framebuffer_size(self._window)
        if not width or not height:
            return
        self.snapshots.apply(self._data)
        mujoco = self._mujoco
        mujoco.mjv_updateScene(
            self._model, self._data, self._option, None, self._camera,
            mujoco.mjtCatBit.mjCAT_ALL, self._scene,
        )
        viewport = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjr_render(viewport, self._scene, self._render_context)
        glfw.swap_buffers(self._window)

    def close(self):
        if self._render_context is not None:
            self._render_context.free()
            self._render_context = None
        if self._window:
            self._glfw.destroy_window(self._window)
            self._window = None
        self._glfw.terminate()
