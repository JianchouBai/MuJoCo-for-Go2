"""Render the latest physics snapshot on the GLFW main thread."""

from threading import Lock

import mujoco
import numpy as np

from .obstacle_geometry import (
    Obstacle, add_obstacle_geoms, closest_pick, cursor_ray, ground_xy, highlight_obstacle_geom,
)
from .obstacle_toolbar import draw_toolbar, toolbar_hit
from .ros_interface import NANOSECONDS_PER_SECOND, wall_time_ns


# The bindings expose scene.geoms as a tuple of mutable mjvGeom views, so
# compaction must copy the native fields into the existing destination view.
_GEOM_FIELDS = tuple(name for name, prop in vars(mujoco.MjvGeom).items()
                     if isinstance(prop, property))


def _hide_inactive_obstacles(scene, inactive_ids):
    if not inactive_ids:
        return
    kept = 0
    geoms = scene.geoms
    for index, geom in enumerate(geoms[:scene.ngeom]):
        if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid in inactive_ids:
            continue
        if kept != index:
            destination = geoms[kept]
            for name in _GEOM_FIELDS:
                setattr(destination, name, getattr(geom, name))
        kept += 1
    scene.ngeom = kept


class LatestState:
    """One producer, one viewer. Only the pending array reference is locked."""

    def __init__(self, model, before_forward=None):
        self._model = model
        self._before_forward = before_forward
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
        if self._before_forward is not None:
            self._before_forward(data)
        mujoco.mj_forward(self._model, data)
        return True


class SimulationWindow:
    def __init__(self, model, data, fps=30, *, shadows=False, physical_obstacles=None, on_obstacles_changed=None):
        import glfw

        if isinstance(fps, bool) or not isinstance(fps, (int, np.integer)) or fps <= 0:
            raise ValueError('gui_fps must be a positive integer')
        if not glfw.init():
            raise RuntimeError('GLFW could not initialize a display. Set gui:=false for headless use.')

        self._glfw = glfw
        self._mujoco = mujoco
        self._model = model
        self._window = None
        self._render_context = None
        self._frame_period_ns = max(1, round(NANOSECONDS_PER_SECOND / fps))
        self._drag_button = None
        self._last_cursor = None
        self._physical_obstacles = physical_obstacles
        self._on_obstacles_changed = on_obstacles_changed
        self._obstacles = ()
        self._obstacle_ids = ()
        self._inactive_obstacle_ids = physical_obstacles.geom_ids if physical_obstacles is not None else frozenset()
        self._tool = None
        self._full_kind = None
        self._selected = None
        self._grab_offset = None
        self._base_geoms = 0
        try:
            self._window = glfw.create_window(1024, 768, 'Go2 MuJoCo', None, None)
            if not self._window:
                raise RuntimeError('GLFW could not create the Go2 MuJoCo OpenGL window.')
            glfw.make_context_current(self._window)
            glfw.swap_interval(0)
            restore_layout = self._apply_obstacle_poses if physical_obstacles is not None else None
            self.snapshots = LatestState(model, restore_layout)
            self._data = mujoco.MjData(model)
            self.snapshots.publish(data)
            self.snapshots.apply(self._data)
            self._option = mujoco.MjvOption()
            self._camera = mujoco.MjvCamera()
            overview = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, 'viewer_overview_distance')
            if overview >= 0:
                distance = model.numeric(overview).data
                if distance.size != 1 or not np.isfinite(distance[0]) or distance[0] <= 0:
                    raise ValueError('viewer_overview_distance must be a positive finite distance in metres')
                mujoco.mjv_defaultFreeCamera(model, self._camera)
                self._camera.distance = distance[0]
            else:
                self._camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                self._camera.distance = 4.0
                self._camera.azimuth = 130.0
                self._camera.elevation = -20.0
            # F can start tracking even when a scene opens on its free camera.
            self._camera.trackbodyid = model.body('base').id
            self._scene = mujoco.MjvScene(model, maxgeom=2000)
            self._scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadows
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

    def _view_ray(self):
        """Ray from the near clip plane, with its visible length up to the far plane."""
        if self._last_cursor is None:
            return None, 0.
        ray = cursor_ray(self._scene, *self._last_cursor, self._glfw.get_window_size(self._window),
                         self._glfw.get_framebuffer_size(self._window))
        if ray is None:
            return None, 0.
        origin, direction = ray
        eye = self._scene.camera[0]
        scale = 1. / np.dot(eye.forward, direction)
        origin = origin + direction * eye.frustum_near * scale
        return (origin, direction), (eye.frustum_far - eye.frustum_near) * scale

    def _scene_hit(self, ray, exclude_body=-1):
        geom_id = np.empty(1, dtype=np.int32)
        distance = mujoco.mj_ray(self._model, self._data, *ray, self._option.geomgroup,
                                 True, exclude_body, geom_id)
        return (int(geom_id[0]), distance) if distance >= 0 else (-1, float('inf'))

    def _visible_plane_xy(self, z, *, placing=False):
        ray, visible_length = self._view_ray()
        xy = ground_xy(ray, z)
        if xy is None:
            return None
        distance = (z - ray[0][2]) / ray[1][2]
        if distance > visible_length:
            return None
        exclude_body = -1
        if not placing and self._physical_obstacles is not None and self._selected is not None:
            exclude_body = self._obstacle_ids[self._selected][1]
        geom_id, hit_distance = self._scene_hit(ray, exclude_body)
        if self._physical_obstacles is not None and geom_id in self._physical_obstacles.geom_ids:
            # Another obstacle can meet the grab plane exactly, e.g. two box tops.
            if hit_distance <= distance + 1e-8:
                return None
        # Allow for small differences between the factory mesh and the z=0 floor.
        if distance > hit_distance + .01:
            return None
        if placing and self._physical_obstacles is None and closest_pick(self._obstacles, ray, distance):
            return None
        return xy

    def _preview(self):
        overlay_count = len(self._obstacles) if self._physical_obstacles is None else 0
        if (self._tool is None or self._last_cursor is None or toolbar_hit(*self._last_cursor)
                or self._base_geoms + overlay_count >= self._scene.maxgeom):
            return None
        xy = self._visible_plane_xy(0., placing=True)
        return Obstacle(self._tool, xy) if xy is not None else None

    def _apply_obstacle_poses(self, data):
        # The GLFW thread owns this layout, which can be newer than a physics snapshot.
        self._physical_obstacles.apply(data, self._obstacles)

    def _set_obstacles(self, obstacles):
        if obstacles == self._obstacles:
            return
        self._obstacles = obstacles
        if self._physical_obstacles is not None:
            self._obstacle_ids = self._physical_obstacles.ids_for(obstacles)
            self._inactive_obstacle_ids = self._physical_obstacles.geom_ids.difference(
                gid for gid, _ in self._obstacle_ids)
            self._apply_obstacle_poses(self._data)
            mujoco.mj_forward(self._model, self._data)
        if self._on_obstacles_changed is not None:
            self._on_obstacles_changed(obstacles)

    def _delete_selected(self):
        if self._selected is not None:
            index = self._selected
            self._set_obstacles(self._obstacles[:index] + self._obstacles[index + 1:])
            self._selected = self._grab_offset = None
            self._full_kind = None

    def _edit_click(self):
        tool = toolbar_hit(*self._last_cursor)
        self._full_kind = None
        if tool in ('box', 'cylinder'):
            pool = self._physical_obstacles
            if pool is not None and sum(item.kind == tool for item in self._obstacles) >= pool.capacity:
                self._full_kind = tool
                self._tool = None
                return True
            self._tool = tool
            self._selected = None
            return True
        if tool is not None:
            if tool == 'delete':
                self._delete_selected()
            return True
        if self._tool:
            preview = self._preview()
            if preview is not None:
                self._selected = len(self._obstacles)
                self._set_obstacles((*self._obstacles, preview))
                self._tool = None
            return True
        self._selected = None
        if not self._obstacles:
            return False
        ray, visible_length = self._view_ray()
        if ray is None:
            return False
        geom_id, distance = self._scene_hit(ray)
        if self._physical_obstacles is None:
            hit = closest_pick(self._obstacles, ray, min(visible_length, distance))
        else:
            hit = next(((i, distance) for i, (gid, _) in enumerate(self._obstacle_ids)
                        if gid == geom_id and distance <= visible_length), None)
        if hit is None:
            return False
        self._selected, distance = hit
        # Remember the surface point under the cursor to avoid jumping on first motion.
        point = ray[0] + distance * ray[1]
        xy = self._obstacles[self._selected].xy
        self._grab_offset = (xy[0] - point[0], xy[1] - point[1], point[2])
        return True

    def _on_mouse_button(self, window, button, action, mods):
        glfw = self._glfw
        if button not in (glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT):
            return
        if action == glfw.PRESS:
            # On X11 a live query can be ahead of pending motion events.
            if self._last_cursor is None:
                self._last_cursor = glfw.get_cursor_pos(window)
            if self._drag_button is not None or self._grab_offset is not None:
                return
            if button == glfw.MOUSE_BUTTON_LEFT and self._edit_click():
                return
            self._drag_button = button
        elif action == glfw.RELEASE and button == self._drag_button:
            self._drag_button = None
        elif action == glfw.RELEASE and button == glfw.MOUSE_BUTTON_LEFT:
            self._grab_offset = None

    def _on_cursor_enter(self, window, entered):
        self._last_cursor = None

    def _on_cursor(self, window, x, y):
        previous = self._last_cursor
        self._last_cursor = (x, y)
        if self._grab_offset is not None:
            dx, dy, z = self._grab_offset
            if previous == (x, y) or toolbar_hit(x, y):
                return
            xy = self._visible_plane_xy(z)
            if xy is not None:
                index = self._selected
                moved = Obstacle(self._obstacles[index].kind, (xy[0] + dx, xy[1] + dy))
                self._set_obstacles((*self._obstacles[:index], moved, *self._obstacles[index + 1:]))
            return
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
            # MOVE_V_REL takes model-space distances along the camera's right/up axes.
            span = self._camera.distance * mujoco.mjv_frustumHeight(self._scene)
            dx, dy = -dx * span, dy * span
            action = mujoco.mjtMouse.mjMOUSE_MOVE_V_REL
        mujoco.mjv_moveCamera(self._model, action, dx, dy, self._scene, self._camera)
        mujoco.mjv_updateCamera(self._model, self._data, self._camera, self._scene)

    def _on_scroll(self, window, xoffset, yoffset):
        mujoco = self._mujoco
        mujoco.mjv_moveCamera(self._model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                              0, 0.05 * yoffset, self._scene, self._camera)
        mujoco.mjv_updateCamera(self._model, self._data, self._camera, self._scene)

    def _on_key(self, window, key, scancode, action, mods):
        if action != self._glfw.PRESS:
            return
        if key == self._glfw.KEY_ESCAPE:
            if self._tool is not None or self._selected is not None or self._full_kind is not None:
                self._tool = self._selected = self._grab_offset = self._full_kind = None
            else:
                self._glfw.set_window_should_close(window, True)
        elif key in (self._glfw.KEY_DELETE, self._glfw.KEY_BACKSPACE):
            self._delete_selected()
        elif key == self._glfw.KEY_S:
            flag = mujoco.mjtRndFlag.mjRND_SHADOW
            self._scene.flags[flag] = not self._scene.flags[flag]
        elif key == self._glfw.KEY_F:
            self._camera.type = self._mujoco.mjtCamera.mjCAMERA_TRACKING
            self._mujoco.mjv_updateCamera(self._model, self._data, self._camera, self._scene)

    def is_running(self):
        self._glfw.poll_events()
        return not self._glfw.window_should_close(self._window)

    def run(self, keep_running):
        next_frame = wall_time_ns()
        while keep_running() and self.is_running():
            now = wall_time_ns()
            if now < next_frame:
                wait_seconds = (next_frame - now) / NANOSECONDS_PER_SECOND
                self._glfw.wait_events_timeout(min(wait_seconds, 0.1))
                continue
            # Keep the nominal cadence through ordinary wake-up jitter. After a
            # missed frame start a new period rather than drawing a backlog.
            if now - next_frame >= self._frame_period_ns:
                next_frame = now
            next_frame += self._frame_period_ns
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
        _hide_inactive_obstacles(self._scene, self._inactive_obstacle_ids)
        self._base_geoms = self._scene.ngeom
        if self._physical_obstacles is None:
            add_obstacle_geoms(self._scene, self._obstacles, self._selected, self._preview())
        else:
            if self._selected is not None:
                highlight_obstacle_geom(self._scene, self._obstacle_ids[self._selected][0])
            add_obstacle_geoms(self._scene, (), None, self._preview())
        viewport = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjr_render(viewport, self._scene, self._render_context)
        if self._full_kind is not None:
            limit = self._physical_obstacles.capacity
            message = f'{self._full_kind.title()} limit reached ({limit}). Select one to delete.'
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                               viewport, message, '', self._render_context)
        hovered = toolbar_hit(*self._last_cursor) if self._last_cursor is not None else None
        draw_toolbar(self._render_context, glfw.get_window_size(self._window), (width, height),
                     self._tool, hovered, self._selected is not None)
        glfw.swap_buffers(self._window)

    def close(self):
        if self._render_context is not None:
            self._render_context.free()
            self._render_context = None
        if self._window:
            self._glfw.destroy_window(self._window)
            self._window = None
        self._glfw.terminate()
