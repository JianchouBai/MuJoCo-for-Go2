#!/usr/bin/env python3
"""Measure Go2 motion driven by DDS Twist commands in an isolated local ROS domain."""

import argparse
from dataclasses import dataclass
import json
import math
import os
from time import monotonic
from unittest.mock import patch

from geometry_msgs.msg import Twist
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_srvs.srv import Trigger

from go2_mujoco_sim.node import SimulationNode
from go2_mujoco_sim.ros_interface import NANOSECONDS_PER_SECOND, STEP_NS


STAND_NS = 1_000_000_000
DRIVE_NS = 2_000_000_000
PUBLISH_PERIOD_NS = 40_000_000
STOP_NS = 1_600_000_000
RESIDUAL_WINDOW_NS = 500_000_000
EARLY_STOP_SAMPLE_NS = 400_000_000
COMMAND_TIMEOUT_NS = 500_000_000
POLICY_PERIOD_NS = 5 * STEP_NS
STOP_DELAY_TOLERANCE_NS = 2 * POLICY_PERIOD_NS
ZERO_COMMAND = (0.0, 0.0, 0.0)
MIN_HEIGHT_M = 0.18
MAX_TILT_RAD = 0.50
MAX_RESIDUAL_SPEED_MPS = 0.08
MAX_RESIDUAL_YAW_RATE_RADPS = 0.12


@dataclass(frozen=True)
class Pose:
    stamp_ns: int
    x: float
    y: float
    height: float
    roll: float
    pitch: float
    yaw: float

    def displacement_from(self, reference):
        dx = self.x - reference.x
        dy = self.y - reference.y
        c, s = math.cos(reference.yaw), math.sin(reference.yaw)
        return (
            c * dx + s * dy,
            -s * dx + c * dy,
            math.remainder(self.yaw - reference.yaw, math.tau),
        )


def read_pose(simulator):
    # Phase 2 uses the root free joint as ground truth until the ROS truth interface exists.
    x, y, height, qw, qx, qy, qz = map(float, simulator.data.qpos[:7])
    if not all(map(math.isfinite, (x, y, height, qw, qx, qy, qz))):
        raise ValueError(f'nonfinite base pose at physics step {simulator.steps}')
    roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    sin_pitch = 2.0 * (qw * qy - qz * qx)
    pitch = math.asin(max(-1.0, min(1.0, sin_pitch)))
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return Pose(simulator.steps * STEP_NS, x, y, height, roll, pitch, yaw)


def check_policy_stop(updates, command, start_ns, stop_reference_ns, expected_delay_ns):
    def matches(observed):
        # Simulation.step converts the Twist components to float32.
        return all(math.isclose(value, expected, rel_tol=1e-6)
                   for value, expected in zip(observed, command))

    first_active = next(
        (index for index, (stamp, observed) in enumerate(updates)
         if stamp >= start_ns and matches(observed)),
        None,
    )
    failures = []
    first_zero = None
    if first_active is None:
        failures.append('policy never received the requested command')
    else:
        first_zero = next(
            (index for index in range(first_active + 1, len(updates))
             if updates[index][1] == ZERO_COMMAND),
            None,
        )
        if any(not matches(observed) for _, observed in updates[first_active:first_zero]):
            failures.append('unexpected policy input during commanded motion')
        if first_zero is None:
            failures.append('policy never returned to zero')
        elif any(observed != ZERO_COMMAND for _, observed in updates[first_zero:]):
            failures.append('policy input became nonzero again after stopping')

    zero_stamp = updates[first_zero][0] if first_zero is not None else None
    zero_delay = zero_stamp - stop_reference_ns if zero_stamp is not None else None
    earliest = expected_delay_ns
    latest = earliest + STOP_DELAY_TOLERANCE_NS
    if zero_delay is not None and not earliest <= zero_delay <= latest:
        failures.append(f'first zero delay {zero_delay} ns outside [{earliest}, {latest}] ns')
    return {
        'first_active_policy_stamp_ns': updates[first_active][0] if first_active is not None else None,
        'first_zero_policy_stamp_ns': zero_stamp,
        'first_zero_delay_ns': zero_delay,
        'first_zero_delay_bounds_ns': [earliest, latest],
        'stop_reference_stamp_ns': stop_reference_ns,
    }, failures


def verify_commands(node, publisher_node, executor, policy_updates):
    publisher = publisher_node.create_publisher(
        Twist, '/cmd_vel', QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    )
    reset = publisher_node.create_client(Trigger, node.get_fully_qualified_name() + '/reset')
    simulator = node._simulation
    case_reports = []

    def spin_until(ready, deadline, label):
        while not ready():
            if not rclpy.ok():
                raise RuntimeError(f'ROS context shut down while waiting for {label}')
            if monotonic() >= deadline:
                raise TimeoutError(f'waiting for {label} at simulation step {simulator.steps}')
            executor.spin_once(timeout_sec=0.05)

    def connections_ready():
        subscribers = publisher_node.get_subscriptions_info_by_topic('/cmd_vel')
        offered = [(item.node_name, item.node_namespace) for item in subscribers]
        expected = (node.get_name(), node.get_namespace())
        if any(endpoint != expected for endpoint in offered):
            raise RuntimeError(f'use an isolated ROS domain, found /cmd_vel subscribers {offered}')
        return (
            offered == [expected]
            and publisher.get_subscription_count() == 1
            and reset.service_is_ready()
        )

    spin_until(connections_ready, monotonic() + 10, '/cmd_vel match and reset service')
    for axis, speed, minimum in [(0, 0.50, 0.30), (1, 0.35, 0.20), (2, 0.55, 0.30)]:
        for sign in (1, -1):
            name = ('vx', 'vy', 'wz')[axis] + ('+' if sign > 0 else '-')
            stop_method = 'zero_twist' if (axis % 2 == 0) == (sign > 0) else 'timeout'
            deadline = monotonic() + 60
            response = reset.call_async(Trigger.Request())
            spin_until(response.done, deadline, f'{name} reset')
            if not response.result().success:
                raise RuntimeError(f'{name} reset failed: {response.result().message}')
            spin_until(connections_ready, deadline, f'{name} post-reset /cmd_vel match')
            policy_updates.clear()

            samples = [read_pose(simulator)]

            def advance_to(target_ns, label):
                while samples[-1].stamp_ns < target_ns:
                    previous_ns = samples[-1].stamp_ns
                    spin_until(
                        lambda: simulator.steps * STEP_NS > previous_ns, deadline, label
                    )
                    samples.append(read_pose(simulator))

            advance_to(STAND_NS, f'{name} standing')
            start = samples[-1]
            command = [0.0, 0.0, 0.0]
            command[axis] = sign * speed
            twist = Twist()
            twist.linear.x, twist.linear.y, twist.angular.z = command
            for offset_ns in range(0, DRIVE_NS, PUBLISH_PERIOD_NS):
                last_nonzero_publish_ns = samples[-1].stamp_ns
                publisher.publish(twist)
                advance_to(start.stamp_ns + offset_ns + PUBLISH_PERIOD_NS, f'{name} driving')
            end = samples[-1]
            if stop_method == 'zero_twist':
                publisher.publish(Twist())
                stop_reference_ns = end.stamp_ns
                expected_delay_ns = 0
            else:
                stop_reference_ns = last_nonzero_publish_ns
                expected_delay_ns = COMMAND_TIMEOUT_NS
            advance_to(end.stamp_ns + EARLY_STOP_SAMPLE_NS, f'{name} early stop')
            early_motion = samples[-1].displacement_from(end)
            advance_to(end.stamp_ns + STOP_NS - RESIDUAL_WINDOW_NS, f'{name} settling')
            residual_start = len(samples) - 1
            advance_to(end.stamp_ns + STOP_NS, f'{name} stopped')
            residual_samples = samples[residual_start:]
            residual_seconds = RESIDUAL_WINDOW_NS / NANOSECONDS_PER_SECOND
            residual_speed = max(
                math.hypot(pose.x - residual_samples[0].x, pose.y - residual_samples[0].y)
                for pose in residual_samples
            ) / residual_seconds
            residual_yaw_rate = max(
                abs(pose.displacement_from(residual_samples[0])[2]) for pose in residual_samples
            ) / residual_seconds
            motion = end.displacement_from(start)
            signed_motion = sign * motion[axis]
            min_height = min(pose.height for pose in samples)
            max_roll = max(abs(pose.roll) for pose in samples)
            max_pitch = max(abs(pose.pitch) for pose in samples)
            policy_report, failures = check_policy_stop(
                policy_updates, command, start.stamp_ns, stop_reference_ns, expected_delay_ns
            )
            if signed_motion < minimum:
                failures.append(f'signed motion {signed_motion:.3f} below {minimum:.3f}')
            if min_height <= MIN_HEIGHT_M:
                failures.append(f'base height {min_height:.3f} m at or below {MIN_HEIGHT_M:.2f} m')
            if max(max_roll, max_pitch) >= MAX_TILT_RAD:
                failures.append(f'roll or pitch reached {MAX_TILT_RAD:.2f} rad')
            if residual_speed >= MAX_RESIDUAL_SPEED_MPS:
                failures.append(f'late planar residual {residual_speed:.3f} m/s')
            if residual_yaw_rate >= MAX_RESIDUAL_YAW_RATE_RADPS:
                failures.append(f'late heading residual {residual_yaw_rate:.3f} rad/s')
            report = {
                'case': name,
                'command_vx_vy_wz': command,
                'start_stamp_ns': start.stamp_ns,
                'drive_duration_ns': end.stamp_ns - start.stamp_ns,
                'initial_heading_rad': start.yaw,
                'drive_dx_dy_dyaw_m_m_rad': motion,
                'signed_motion_minimum': minimum,
                'stop_method': stop_method,
                'last_nonzero_publish_stamp_ns': last_nonzero_publish_ns,
                'early_stop_dx_dy_dyaw_m_m_rad': early_motion,
                'stop_dx_dy_dyaw_m_m_rad': samples[-1].displacement_from(end),
                'residual_window_ns': RESIDUAL_WINDOW_NS,
                'late_planar_residual_mps': residual_speed,
                'late_heading_residual_radps': residual_yaw_rate,
                'min_height_m': min_height,
                'max_abs_roll_rad': max_roll,
                'max_abs_pitch_rad': max_pitch,
                'failures': failures,
                **policy_report,
            }
            case_reports.append(report)
            print(json.dumps(report, sort_keys=True), flush=True)
    return all(not report['failures'] for report in case_reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if os.environ.get('ROS_LOCALHOST_ONLY') != '1' or not os.environ.get('ROS_DOMAIN_ID'):
        parser.error('set ROS_LOCALHOST_ONLY=1 and choose an isolated ROS_DOMAIN_ID')

    rclpy.init(args=[])
    executor = SingleThreadedExecutor()
    nodes = []
    try:
        simulator_node = SimulationNode()
        nodes.append(simulator_node)
        publisher_node = rclpy.create_node('go2_command_acceptance')
        nodes.append(publisher_node)
        for node in nodes:
            executor.add_node(node)
        simulator = simulator_node._simulation
        production_update = simulator.controller.update
        policy_updates = []

        def observe_policy(data, command):
            policy_updates.append((simulator.steps * STEP_NS, tuple(map(float, command))))
            return production_update(data, command)

        with patch.object(simulator.controller, 'update', new=observe_policy):
            passed = verify_commands(simulator_node, publisher_node, executor, policy_updates)
        return 0 if passed else 1
    finally:
        executor.shutdown()
        for node in reversed(nodes):
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
