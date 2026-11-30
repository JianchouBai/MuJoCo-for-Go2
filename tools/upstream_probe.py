"""Exercise unmodified upstream control and publisher code with a real loopback subscriber."""
import argparse
import json
import math
import time

import mujoco
import numpy as np
import rclpy
from sensor_msgs.msg import PointCloud2
import unitree_go2_ros2 as demo

parser = argparse.ArgumentParser()
parser.add_argument("--stand", action="store_true")
parser.add_argument("--cv", action="store_true")
args = parser.parse_args()
if args.cv:
    import cv2
    import unitree_go2
    class CvCpuSession:
        def __init__(self, path, providers):
            cv2.setNumThreads(1)
            self.net = cv2.dnn.readNetFromONNX(path)
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        def run(self, outputs, inputs):
            self.net.setInput(inputs["obs"], "obs")
            return [self.net.forward(outputs[0])]
        def get_providers(self):
            return ["OpenCV DNN CPU "+cv2.__version__]
    unitree_go2.rt.InferenceSession = CvCpuSession
rclpy.init()
listener = rclpy.create_node("go2_phase0_observer")
received = []
def observe(msg):
    received.append((msg.width, msg.point_step, msg.row_step, len(msg.data), msg.header.frame_id))
sub = listener.create_subscription(PointCloud2, "/lidar_points", observe, 10)
model = mujoco.MjModel.from_xml_path(str(demo._MJCF_PATH))
model.opt.timestep = 0.004
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)
ctrl = demo.OnnxControllerRos2(model, str(demo._ONNX_DIR / "go2_policy.onnx"),
                              model.key_qpos[0, 7:19].copy(), 5, stand=args.stand, backend="cpu")
deadline = time.monotonic() + 3
while ctrl.lidar_puber.get_subscription_count() == 0 and time.monotonic() < deadline:
    rclpy.spin_once(listener, timeout_sec=0.05)
mujoco.set_mjcb_control(ctrl.get_control)
origin = data.qpos[:3].copy()
min_z = np.inf
ticks = []
t0 = time.monotonic()
try:
    for i in range(750):
        mujoco.mj_step(model,data)
        rclpy.spin_once(listener, timeout_sec=0)
        if i % 25 == 24:
            ticks.append([round(data.time,4), *data.qpos[:3].round(5)])
        min_z = min(min_z, data.qpos[2])
    for i in range(5):
        rclpy.spin_once(listener, timeout_sec=0.03)
    print(json.dumps(dict(stand=args.stand, engine=mujoco.__version__, numpy=np.__version__,
          providers=ctrl._policy.get_providers(), sim_s=data.time, wall_s=time.monotonic()-t0,
          qstart=origin.tolist(), qend=data.qpos[:3].tolist(), min_z=min_z,
          samples=len(received), first_msg=received[0] if received else None, trajectory=ticks,
          distances_valid=int(np.count_nonzero(ctrl.lidar.get_distances()>=0)),
          raw_dtype=str(ctrl.lidar.get_hit_points().dtype),
          observation_shape=ctrl.get_obs(model,data).shape),ensure_ascii=False))
finally:
    mujoco.set_mjcb_control(None)
    listener.destroy_node()
    ctrl.destroy_node()
    rclpy.shutdown()
