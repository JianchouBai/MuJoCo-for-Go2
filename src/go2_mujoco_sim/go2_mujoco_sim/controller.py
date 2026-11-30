"""Evaluate the fixed Go2 48-observation policy using OpenCV on CPU."""
import cv2
import mujoco
import numpy as np


class Go2Controller:
    def __init__(self, model, policy):
        joints = [f"{leg}_{joint}" for leg in ("FL", "FR", "RL", "RR")
                  for joint in ("hip", "thigh", "calf")]
        if model.nu != 12:
            raise ValueError("Go2 policy requires 12 joint servos")
        for index, name in enumerate(joints):
            joint = model.joint(name + "_joint")
            if (model.actuator(name).id != index or model.actuator_trnid[index, 0] != joint.id or
                    model.actuator_trntype[index] != mujoco.mjtTrn.mjTRN_JOINT or
                    model.jnt_qposadr[joint.id] != 7 + index or
                    model.jnt_dofadr[joint.id] != 6 + index):
                raise ValueError(f"Go2 policy joint or actuator order mismatch for {name}")
        self.home = model.key("home").qpos[7:19].copy()
        self.previous = np.zeros(12, dtype=np.float32)
        cv2.setNumThreads(1)
        self.net = cv2.dnn.readNetFromONNX(str(policy))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.predict(np.zeros(48, dtype=np.float32))

    def reset(self):
        self.previous.fill(0)

    def predict(self, observation):
        if not np.isfinite(observation).all():
            raise ValueError("Nonfinite Go2 policy observation")
        self.net.setInput(observation.reshape(1, 48), "obs")
        actions = self.net.forward("continuous_actions")
        if actions.shape != (1, 12) or not np.isfinite(actions).all():
            raise ValueError("Go2 policy must return 12 finite actions")
        return actions[0]

    def update(self, data, command):
        # Negative third row is world down projected onto the original body IMU axes.
        observation = np.concatenate((
            data.sensor("local_linvel").data, data.sensor("gyro").data,
            -data.site("imu").xmat.reshape(3, 3)[2], data.qpos[7:19] - self.home,
            data.qvel[6:18], self.previous, command,
        )).astype(np.float32)
        self.previous[:] = self.predict(observation)
        data.ctrl[:] = self.home + 0.5 * self.previous
