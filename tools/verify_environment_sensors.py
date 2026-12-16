#!/usr/bin/env python3
"""Passively verify synchronized Go2 gas, wind, ground truth poses and static TF."""
import argparse
from functools import partial
import json
import math
import time

from geometry_msgs.msg import PoseArray
from nav_msgs.msg import Odometry
import numpy as np
from olfaction_msgs.msg import Anemometer, GasSensor
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from tf2_msgs.msg import TFMessage


TOPICS = {'/gas/left': GasSensor, '/gas/right': GasSensor, '/wind': Anemometer,
          '/go2_mujoco_sim/gas_poses': PoseArray, '/go2_mujoco_sim/wind_odom': Odometry}
MOUNTS = {'gas_left': (-.144955819, .25, .430753167),
          'gas_right': (-.144955819, -.25, .430753167),
          'wind': (-.144955819, 0., .430752177)}


def xyz(p):
    return np.array([p.x, p.y, p.z])


def check_frame(stamp_ns, left, right, wind, poses, odom):
    phase = stamp_ns % 500_000_000
    assert phase in (150_000_000, 152_000_000), stamp_ns
    for msg, frame in ((left, 'gas_left'), (right, 'gas_right')):
        assert msg.header.frame_id == frame and msg.raw_units == GasSensor.UNITS_PPM, msg
        assert math.isfinite(msg.raw) and msg.raw >= 0., msg
    assert wind.header.frame_id == odom.child_frame_id == 'wind'
    assert math.isfinite(wind.wind_speed) and wind.wind_speed >= 0., wind
    assert abs(wind.wind_direction) <= math.pi + 1e-6, wind  # float32 rounds pi up
    assert poses.header.frame_id == odom.header.frame_id == 'ground_truth/odom'
    a, b = (xyz(p.position) for p in poses.poses)
    centre = xyz(odom.pose.pose.position)
    np.testing.assert_allclose((a + b) / 2, centre, atol=2e-6, rtol=0.)
    # Local +Y in the world frame also catches reversed gas probes during turns.
    q = odom.pose.pose.orientation
    x, y, z, w = q.x, q.y, q.z, q.w
    np.testing.assert_allclose(x*x + y*y + z*z + w*w, 1., atol=1e-7)
    axis = np.array([2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w)])
    np.testing.assert_allclose(a - b, .5 * axis, atol=1e-6, rtol=0.)
    return dict(stamp_ns=stamp_ns, phase_ms=phase / 1e6, spacing_m=float(np.linalg.norm(a-b)),
                left_ppm=left.raw, right_ppm=right.raw, wind_speed_mps=wind.wind_speed,
                wind_from_rad=wind.wind_direction, wind_xyz_m=centre.tolist())


def observe(node, count, timeout):
    pending, frames, mounts = {}, {}, {}

    def accept_tf(msg):
        for item in msg.transforms:
            name = item.child_frame_id
            if name in MOUNTS:
                assert item.header.frame_id == 'base_link', item
                pos, q = xyz(item.transform.translation), item.transform.rotation
                np.testing.assert_allclose(pos, MOUNTS[name], atol=1e-7, rtol=0.)
                np.testing.assert_allclose([q.x, q.y, q.z, abs(q.w)], [0, 0, 0, 1], atol=1e-7)
                mounts[name] = pos.tolist()

    def accept(topic, msg):
        stamp = msg.header.stamp
        ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        group = pending.setdefault(ns, {})
        group[topic] = msg
        if len(group) == len(TOPICS):
            frames[ns] = check_frame(ns, *(group[key] for key in TOPICS))
            del pending[ns]
        while len(pending) > 20:
            del pending[next(iter(pending))]

    qos = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(TFMessage, '/tf_static', accept_tf, qos)
    for topic, cls in TOPICS.items():
        node.create_subscription(cls, topic, partial(accept, topic), qos_profile_sensor_data)
    deadline = time.monotonic() + timeout
    while len(frames) < count or len(mounts) < len(MOUNTS):
        if time.monotonic() >= deadline:
            seen = set().union(*pending.values())
            raise TimeoutError(f'{len(frames)}/{count} matched frames, pending topics {sorted(seen)}, '
                               f'missing TF {sorted(MOUNTS.keys() - mounts.keys())}')
        rclpy.spin_once(node, timeout_sec=.1)
    return dict(mounts_in_base_link_m=mounts, frames=[frames[ns] for ns in sorted(frames)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=3)
    parser.add_argument('--timeout', type=float, default=20., help='wall seconds')
    args = parser.parse_args()
    if args.frames <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('frames and timeout must be positive and finite')
    rclpy.init()
    node = rclpy.create_node('verify_environment_sensors')
    try:
        print(json.dumps(observe(node, args.frames, args.timeout), allow_nan=False))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
