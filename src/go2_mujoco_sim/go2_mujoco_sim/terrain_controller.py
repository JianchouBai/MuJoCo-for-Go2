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

    def update(self, data, command):
        terms = (data.qvel[3:6] * .25, -data.body('base').xmat.reshape(3,3)[2],
                 np.asarray(command) * (.5,1.,1.), data.qpos[7:19] - HOME,
                 data.qvel[6:18] * .05, self.action)
        for block, term in zip(self.blocks, terms):
            block[:-1] = block[1:]
            block[-1] = term
        if not np.isfinite(self.history).all():
            raise ValueError('nonfinite terrain policy observation')
        np.clip(self._infer(), -100., 100., out=self.action)
        self.target[:] = HOME + self.action * .25

    def apply(self, data):
        velocity = data.qvel[6:18]
        effort = 25. * (self.target - data.qpos[7:19]) - .5 * velocity
        stall_torque = np.where(velocity * effort > 0., 20.2, 23.4)
        factor = np.clip((30. - np.abs(velocity)) / (30. - 13.5), 0., 1.)
        limit = stall_torque * factor
        np.clip(effort, -limit, limit, out=data.ctrl)
