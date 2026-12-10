"""Ground projection, picking and geometry for the obstacle editor."""

from dataclasses import dataclass

import mujoco
import numpy as np


_IDENTITY = np.eye(3).ravel()
_SHAPES = {
    'box': (mujoco.mjtGeom.mjGEOM_BOX, (.25, .25, .25)),
    'cylinder': (mujoco.mjtGeom.mjGEOM_CYLINDER, (.25, .4, 0.)),
}
OBSTACLE_KINDS = tuple(_SHAPES)
PLACED_COLOR = (.87, .29, .10, 1.)
_SELECTED = (1., .83, .13, 1.)
_PREVIEW = (.15, .84, 1., .42)


@dataclass(frozen=True)
class Obstacle:
    kind: str
    xy: tuple[float, float]

    def geometry(self):
        """MuJoCo primitive, size and center shared by display and picking."""
        primitive, size = _SHAPES[self.kind]
        # MuJoCo stores a cylinder's half-height after its radius.
        half_height = size[1] if self.kind == 'cylinder' else size[2]
        return primitive, size, (*self.xy, half_height)


def cursor_ray(scene, x, y, window_size, framebuffer_size):
    """Return a unit world ray through a GLFW cursor in the full mono viewport."""
    width, height = window_size
    fb_width, fb_height = framebuffer_size
    if min(width, height, fb_width, fb_height) <= 0 or not (0 <= x < width and 0 <= y < height):
        return None

    eye = mujoco.mjv_averageCamera(*scene.camera)
    span = eye.frustum_top - eye.frustum_bottom
    if span <= 0 or eye.frustum_near <= 0:
        return None
    horizontal = eye.frustum_center + (x / width - .5) * span * fb_width / fb_height
    vertical = eye.frustum_top - y / height * span
    forward = eye.forward.astype(float)
    up = eye.up.astype(float)
    offset = np.cross(forward, up) * horizontal + up * vertical
    origin = eye.pos.astype(float)
    if eye.orthographic:
        return origin + offset, forward
    direction = forward * eye.frustum_near + offset
    return origin, direction / np.linalg.norm(direction)


def ground_xy(ray, z=0.0):
    """Intersect a forward ray with the horizontal plane at world height z."""
    if ray is None:
        return None
    origin, direction = ray
    if abs(direction[2]) < 1e-9:
        return None
    distance = (z - origin[2]) / direction[2]
    if distance < 0:
        return None
    return origin[0] + distance * direction[0], origin[1] + distance * direction[1]


def closest_pick(obstacles, ray, max_distance=float('inf')):
    """Return (index, distance) for the closest hit before an optional occluder."""
    if ray is None:
        return None
    origin, direction = ray
    nearest = None
    for index, obstacle in enumerate(obstacles):
        primitive, size, center = obstacle.geometry()
        distance = mujoco.mju_rayGeom(center, _IDENTITY, size, origin, direction, primitive)
        if 0 <= distance < max_distance:
            nearest = (index, distance)
            max_distance = distance
    return nearest


def _append_geom(scene, obstacle, color):
    primitive, size, center = obstacle.geometry()
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, primitive, size, center, _IDENTITY, color)
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    geom.objtype = mujoco.mjtObj.mjOBJ_UNKNOWN
    geom.objid = geom.segid = -1
    scene.ngeom += 1


def add_obstacle_geoms(scene, obstacles, selected, preview):
    """Append placed obstacles and a translucent preview after scene refresh."""
    for index, obstacle in enumerate(obstacles):
        if scene.ngeom >= scene.maxgeom:
            return
        _append_geom(scene, obstacle, _SELECTED if index == selected else PLACED_COLOR)
    if preview is not None and scene.ngeom < scene.maxgeom:
        _append_geom(scene, preview, _PREVIEW)


def highlight_obstacle_geom(scene, geom_id):
    """Tint the selected native geom in this frame's render scene."""
    for geom in scene.geoms[:scene.ngeom]:
        if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid == geom_id:
            geom.rgba[:] = _SELECTED
            return
