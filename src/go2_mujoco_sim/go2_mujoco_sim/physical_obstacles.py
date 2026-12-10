"""Fixed, movable-by-editor MuJoCo obstacles for contact and MID360 rays."""
import mujoco
import numpy as np

from .obstacle_geometry import OBSTACLE_KINDS, PLACED_COLOR, Obstacle


DEFAULT_OBSTACLE_CAPACITY = 16  # slots per shape


def _slot_name(kind, index):
    return f'go2_editor_{kind}_{index}'


def _parking_height(model, editor_geoms, max_range):
    # A custom world's camera statistics can frame only part of the scene,
    # and its home keyframe can move the scanner far from the default pose.
    home = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'home')
    reference = mujoco.MjData(model)
    if home >= 0:
        mujoco.mj_resetDataKeyframe(model, reference, home)
    mujoco.mj_kinematics(model, reference)
    scene_geoms = np.ones(model.ngeom, dtype=bool)
    scene_geoms[list(editor_geoms)] = False
    geom_tops = reference.geom_xpos[scene_geoms, 2] + model.geom_rbound[scene_geoms]
    top = max(model.stat.center[2] + model.stat.extent, geom_tops.max(initial=0.),
              reference.site_xpos[:, 2].max(initial=0.))
    return top + max(10000., 2 * max_range)


def add_obstacle_bodies(spec, capacity):
    """Append world-child mocap bodies after the rest of the scene is assembled."""
    if capacity < 0:
        raise ValueError('obstacle capacity must be nonnegative')
    if not capacity:
        return
    # Custom worlds may rely on MuJoCo to frame the original scene. The shipped
    # worlds already declare both values and only need a single compilation.
    if np.isnan(spec.stat.extent) or np.isnan(spec.stat.center[0]):
        original = spec.compile()
        spec.stat.center = original.stat.center
        spec.stat.extent = original.stat.extent
    for kind in OBSTACLE_KINDS:
        primitive, size, center = Obstacle(kind, (0., 0.)).geometry()
        for index in range(capacity):
            name = _slot_name(kind, index)
            body = spec.worldbody.add_body(name=name, mocap=True, pos=center)
            body.add_geom(name=name, type=primitive, size=size, mass=0.,
                          group=1, contype=1, conaffinity=1, rgba=PLACED_COLOR)


class PhysicalObstacles:
    """Bind once after compilation, before creating physics or render MjData."""

    def __init__(self, model, capacity, *, max_range=70.):
        self.capacity = capacity
        self._starts = {}
        self._ids = []
        mocap_ids = []
        for kind in OBSTACLE_KINDS:
            self._starts[kind] = len(self._ids)
            for index in range(capacity):
                geom = model.geom(_slot_name(kind, index))
                body_id = int(geom.bodyid[0])
                self._ids.append((geom.id, body_id))
                mocap_ids.append(model.body_mocapid[body_id])
        self.geom_ids = frozenset(gid for gid, _ in self._ids)
        self._mocap_ids = np.array(mocap_ids, dtype=np.intp)
        # Separate unused slots above the supported worlds and sensor range.
        # Set reset defaults after compilation so the parking area cannot affect
        # the camera scale or compile-time estimates of typical body dimensions.
        self._parked = np.zeros((len(self._ids), 3))
        self._parked[:, 0] = np.arange(len(self._ids))
        self._parked[:, 2] = _parking_height(model, self.geom_ids, max_range)
        body_ids = [bid for _, bid in self._ids]
        model.body_pos[body_ids] = self._parked
        keys = model.key_mpos.reshape(model.nkey, model.nmocap, 3)
        keys[:, self._mocap_ids] = self._parked

    def _assigned_slots(self, obstacles):
        counts = dict.fromkeys(OBSTACLE_KINDS, 0)
        for obstacle in obstacles:
            kind = obstacle.kind
            if kind not in counts:
                raise ValueError(f'unknown obstacle kind {kind!r}')
            if counts[kind] >= self.capacity:
                raise ValueError(f'{kind} obstacle capacity is {self.capacity}')
            yield self._starts[kind] + counts[kind], obstacle
            counts[kind] += 1

    def ids_for(self, obstacles):
        """Return (geom ID, body ID) pairs in editor layout order."""
        return tuple(self._ids[index] for index, _ in self._assigned_slots(obstacles))

    def apply(self, data, obstacles):
        """Set this data's poses atomically. The caller refreshes derived state."""
        positions = self._parked.copy()
        for index, obstacle in self._assigned_slots(obstacles):
            center = np.asarray(obstacle.geometry()[2], dtype=float)
            if center.shape != (3,) or not np.isfinite(center).all():
                raise ValueError('obstacle XY must have two finite coordinates')
            positions[index] = center
        data.mocap_pos[self._mocap_ids] = positions
