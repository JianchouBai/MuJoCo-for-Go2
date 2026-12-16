"""Capture the three physical sites together, without querying services on the physics thread."""
import mujoco
import numpy as np
from geometry_msgs.msg import Point, Pose, PoseArray, TransformStamped
from nav_msgs.msg import Odometry

from .state_messages import _site_pose_in_base, quaternion, time_message, vector3


GAS_SITES = ('gas_left', 'gas_right')
WIND_SITE = 'wind'
PERIOD_NS = 500_000_000
PHASE_NS = 150_000_000


def probe_transforms(model):
    mounts = []
    for name in (*GAS_SITES, WIND_SITE):
        pos, quat = _site_pose_in_base(model, model.site(name))
        msg = TransformStamped(child_frame_id=name)
        msg.header.frame_id = 'base_link'
        msg.transform.translation = vector3(pos)
        msg.transform.rotation = quaternion(quat)
        mounts.append(msg)
    return mounts


def site_pose(data, site_id):
    xyz = data.site_xpos[site_id]
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, data.site_xmat[site_id])
    return Pose(position=Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2])),
                orientation=quaternion(quat))


def attach_probes(sim, publish_gas, publish_wind):
    model, data = sim.model, sim.data
    gas_ids = [model.site(name).id for name in GAS_SITES]
    wind_id = model.site(WIND_SITE).id

    def capture(sample):
        gas = PoseArray()
        gas.header.stamp = time_message(sample.stamp_ns)
        gas.header.frame_id = 'ground_truth/odom'
        gas.poses = [site_pose(data, site) for site in gas_ids]
        wind = Odometry(header=gas.header, child_frame_id=WIND_SITE)
        wind.pose.pose = site_pose(data, wind_id)
        # Local site velocity includes the lever arm during pitch and turns.
        twist = np.empty(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, wind_id, twist, 1)
        wind.twist.twist.angular = vector3(twist[:3])
        wind.twist.twist.linear = vector3(twist[3:])
        publish_gas(gas)
        publish_wind(wind)

    sim.extensions.register(WIND_SITE, 1_000_000_000 // PERIOD_NS, capture, phase_ns=PHASE_NS)
