"""Deploy the pinned Go2 RL Lab MoE-CTS policy using CPU inference and joint torques."""
from pathlib import Path

import cv2
import mujoco
import numpy as np


JOINTS = tuple(f'{leg}_{joint}' for leg in ('FL', 'FR', 'RL', 'RR')
               for joint in ('hip', 'thigh', 'calf'))
HOME = np.array([.1,.8,-1.5, -.1,.8,-1.5, .1,1.,-1.5, -.1,1.,-1.5], dtype=np.float32)
TERM_WIDTHS = (3, 3, 3, 12, 12, 12)
HISTORY_LENGTH = 10
POLICY_PERIOD_S = .02
# Joint order is FL, FR, RL, RR. Opposing leg pairs correct pitch and roll.
FRONT_REAR = np.array([1., 1., -1., -1.], dtype=np.float32)
LEFT_RIGHT = np.array([1., -1., 1., -1.], dtype=np.float32)
GROUND_GROUP = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
DOWN = np.array([0., 0., -1.])


def _check_model(model):
    if model.nu != len(JOINTS) or model.nq < 19 or model.nv < 18:
        raise ValueError('terrain policy requires a free Go2 base and 12 joint motors')
    for index, name in enumerate(JOINTS):
        joint = model.joint(name + '_joint')
        motor = model.actuator(name)
        if (motor.id != index or model.actuator_trnid[index, 0] != joint.id
                or model.actuator_trntype[index] != mujoco.mjtTrn.mjTRN_JOINT
                or model.jnt_qposadr[joint.id] != 7 + index
                or model.jnt_dofadr[joint.id] != 6 + index):
            raise ValueError(f'terrain policy joint/actuator order mismatch for {name}')


def configure_terrain_model(model):
    """Convert the dedicated model instance from position servos to direct torque motors."""
    _check_model(model)
    home = model.key('home')
    if model.actuator_biastype[0] == mujoco.mjtBias.mjBIAS_AFFINE:
        # Preserve the world's spawn surface while changing the default stance.
        home.qpos[2] += .445 - .278
    model.opt.timestep = .005
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    model.opt.iterations = 100
    model.opt.ls_iterations = 50
    model.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
    model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
    model.actuator_gainprm[:] = 0.
    model.actuator_gainprm[:, 0] = 1.
    model.actuator_biasprm[:] = 0.
    model.actuator_ctrllimited[:] = False
    model.actuator_forcelimited[:] = False
    model.dof_damping[6:18] = 0.
    model.dof_frictionloss[6:18] = .01
    model.dof_armature[6:18] = .01
    home.qpos[7:19] = HOME
    home.ctrl[:] = 0.


class TerrainController:
    """50 Hz term-wise history encoder and 200 Hz Go2HV position PD."""

    def __init__(self, model, policy):
        _check_model(model)
        if not Path(policy).is_file():
            raise FileNotFoundError(f'missing Go2 RL Lab terrain model at {policy}')
        cv2.setNumThreads(1)
        self.net = cv2.dnn.readNetFromONNX(str(policy))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.history = np.zeros(450, dtype=np.float32)
        self.action = np.zeros(12, dtype=np.float32)
        self.target = HOME.copy()
        legs = ('FL', 'FR', 'RL', 'RR')
        self._foot_sites = [model.site(leg).id for leg in legs]
        self._calf_leg = np.full(model.ngeom, -1, dtype=np.int8)
        for i, leg in enumerate(legs):
            self._calf_leg[model.geom_bodyid == model.body(leg + '_calf').id] = i
        self._idle_time = 0.
        self._stance_trim = np.zeros(2)  # Pitch and roll knee offsets, in radians.
        # The ONNX accepts a term-major flattened 10-frame history. Within each
        # type of measurement (e.g. angular velocity) the newest sample is last.
        self.blocks = []
        offset = 0
        for width in TERM_WIDTHS:
            end = offset + HISTORY_LENGTH * width
            self.blocks.append(self.history[offset:end].reshape(HISTORY_LENGTH, width))
            offset = end
        self._infer()

    def _infer(self):
        self.net.setInput(self.history.reshape(1, -1))
        action = self.net.forward('actions')
        if action.shape != (1,12) or not np.isfinite(action).all():
            raise ValueError('terrain model must return 12 finite actions')
        return action[0]

    def reset(self):
        self.history.fill(0.)
        self.action.fill(0.)
        self.target[:] = HOME
        self._idle_time = 0.
        self._stance_trim.fill(0.)

    def _level_support(self, data):
        # Full collision envelopes can support a calf beside its rubber foot.
        # Contacts at different heights or with an inclined surface keep the
        # uneven-terrain policy in charge, even if the base is momentarily level.
        contacts = data.contact
        legs = self._calf_leg[contacts.geom].max(axis=1)
        support = (legs >= 0) & (contacts.efc_address >= 0)
        if (len(np.unique(legs[support])) < 2
                or np.any(np.abs(contacts.frame[support, 2]) < .998)):
            return False
        heights = list(contacts.pos[support, 2])
        # A foot can briefly unload while the other legs redistribute weight.
        # Check the ground under each foot rather than the height of the foot.
        normal = np.empty(3)
        for foot in data.site_xpos[self._foot_sites]:
            origin = foot.copy()
            origin[2] += .05
            depth = mujoco.mj_ray(data.model, data, origin, DOWN, GROUND_GROUP, True, -1, None, normal)
            if depth < 0 or abs(normal[2]) < .998:
                return False
            heights.append(origin[2] - depth)
        return np.ptp(heights) < .012

    def _level_on_flat_ground(self, data, command, up):
        moving = np.any(command)
        level_support = up[2] > .93 and self._level_support(data)
        if (level_support and not moving and np.linalg.norm(data.qvel[:3]) < .16
                and np.linalg.norm(data.qvel[3:6]) < .7):
            self._idle_time += POLICY_PERIOD_S
            if self._idle_time >= .8:
                self._stance_trim[1] -= POLICY_PERIOD_S * 1.4 * up[1]
        elif level_support and moving:
            self._idle_time = 0.
            # Leave lateral balance to the gait during each weight transfer.
            self._stance_trim[1] -= np.clip(self._stance_trim[1], -.02, .02)
        else:
            self._idle_time = 0.
            self._stance_trim -= np.clip(self._stance_trim, -.02, .02)
        if level_support and (moving or self._idle_time >= .8):
            # A raised nose needs shorter front legs and longer rear legs.
            self._stance_trim[0] -= POLICY_PERIOD_S * 2.2 * up[0]
        np.clip(self._stance_trim, [-.25, -.15], [.25, .15], out=self._stance_trim)
        if self._stance_trim.any():
            pitch, roll = self._stance_trim
            change = pitch * FRONT_REAR + roll * LEFT_RIGHT
            self.target[2::3] += change
            self.target[1::3] -= .5 * change  # Counter-rotate the thigh to limit foot slip.

    def update(self, data, command):
        up = data.body('base').xmat.reshape(3, 3)[2]
        terms = (data.qvel[3:6] * .25, -up,
                 np.asarray(command) * (.5,1.,1.), data.qpos[7:19] - HOME,
                 data.qvel[6:18] * .05, self.action)
        for block, term in zip(self.blocks, terms):
            block[:-1] = block[1:]
            block[-1] = term
        if not np.isfinite(self.history).all():
            raise ValueError('nonfinite terrain policy observation')
        np.clip(self._infer(), -100., 100., out=self.action)
        self.target[:] = HOME + self.action * .25
        self._level_on_flat_ground(data, command, up)

    def apply(self, data):
        velocity = data.qvel[6:18]
        effort = 25. * (self.target - data.qpos[7:19]) - .5 * velocity
        stall_torque = np.where(velocity * effort > 0., 20.2, 23.4)
        factor = np.clip((30. - np.abs(velocity)) / (30. - 13.5), 0., 1.)
        limit = stall_torque * factor
        np.clip(effort, -limit, limit, out=data.ctrl)
