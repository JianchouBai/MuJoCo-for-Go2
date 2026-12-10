#!/usr/bin/env python3
"""Run isolated real DDS LiDAR benchmarks against the sourced ROS workspace."""
import argparse
from contextlib import contextmanager, ExitStack
import csv
from functools import partial
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import time

import numpy as np
import psutil


NS = 1_000_000_000
CONFIG = {'A': ('cpu', 'timed'), 'B': ('gpu', 'timed'),
          'C': ('cpu', 'snapshot'), 'D': ('gpu', 'snapshot'),
          'E': ('gpu_optimized', 'timed')}
GPU_FIELDS = ('utilization.gpu', 'utilization.memory', 'memory.used',
              'temperature.gpu', 'power.draw')


def wall_ns():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def scan_slot(stamp, hz):
    return (stamp * hz - 1) // NS


def scenarios(worlds, modes):
    return itertools.product(worlds, modes)


def window_summary(clouds, start, end, period=10*NS):
    """Count received frames in contiguous half-open wall-clock windows."""
    counts = [0] * ((end - start + period - 1) // period)
    for wall, _, _ in clouds:
        counts[(wall - start) // period] += 1
    return counts


class Series:
    def __init__(self):
        self.count = self.rewinds = self.duplicates = 0
        self.first = self.last = None
        self.max_wall_gap_ns = self.max_sim_gap_ns = 0

    def add(self, wall, sim):
        if self.last is None:
            self.first = wall, sim
        else:
            self.rewinds += sim < self.last[1]
            self.duplicates += sim == self.last[1]
            self.max_wall_gap_ns = max(self.max_wall_gap_ns, wall - self.last[0])
            self.max_sim_gap_ns = max(self.max_sim_gap_ns, sim - self.last[1])
        self.last = wall, sim
        self.count += 1

    def report(self):
        report = dict(count=self.count, rewinds=self.rewinds, duplicates=self.duplicates,
                      wall_hz=None, sim_hz=None, rtf=None,
                      max_wall_gap_ms=self.max_wall_gap_ns / 1e6,
                      max_sim_gap_ms=self.max_sim_gap_ns / 1e6)
        if self.count >= 2:
            dw, ds = [b - a for a, b in zip(self.first, self.last)]
            if dw > 0 and ds > 0:
                report.update(wall_hz=(self.count-1)*NS/dw, sim_hz=(self.count-1)*NS/ds,
                              rtf=ds/dw)
        return report


def stats(values):
    if not values:
        return None
    return dict(count=len(values), min=min(values), mean=float(np.mean(values)),
                median=float(np.median(values)), p95=float(np.percentile(values, 95)), max=max(values))


@contextmanager
def launch(command, log, env, interrupt=signal.SIGINT):
    with log.open('x', buffering=1) as output:
        proc = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.send_signal(interrupt)
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def gpu_monitor(stack, folder):
    executable = shutil.which('nvidia-smi')
    if executable is None and Path('/usr/lib/wsl/lib/nvidia-smi').is_file():
        executable = '/usr/lib/wsl/lib/nvidia-smi'
    if executable:
        fields = ('name',) + GPU_FIELDS
        command = [executable, '-i', '0', '--query-gpu=' + ','.join(fields),
                   '--format=csv,noheader,nounits', '-l', '1']
        if shutil.which('stdbuf'):
            command = ['stdbuf', '-oL', *command]
        stack.enter_context(launch(command, folder/'gpu.csv', os.environ, signal.SIGTERM))
    if shutil.which('tegrastats'):
        stack.enter_context(launch(['tegrastats', '--interval', '1000'], folder/'tegra.txt',
                                   os.environ, signal.SIGTERM))


def gpu_report(folder):
    result = {}
    if (folder/'gpu.csv').is_file():
        with (folder/'gpu.csv').open() as file:
            rows = [row for row in csv.reader(file, skipinitialspace=True)
                    if len(row) == len(GPU_FIELDS) + 1]
        if rows:
            result['gpu_name'] = rows[0][0]
        for i, key in enumerate(GPU_FIELDS, 1):
            values = []
            for row in rows:
                try:
                    values.append(float(row[i]))
                except ValueError:
                    pass
            result[key] = stats(values)
    if (folder/'tegra.txt').is_file():
        data = (folder/'tegra.txt').read_text()
        for token in ('GR3D_FREQ', 'EMC_FREQ'):
            result[token] = stats([float(v) for v in re.findall(token + r'\s+(\d+)%', data)])
    return result


def sample_tree(pid):
    parent = psutil.Process(pid)
    cpu = rss = 0
    for process in [parent, *parent.children(recursive=True)]:
        try:
            with process.oneshot():
                times = process.cpu_times()
                cpu += times.user + times.system
                rss += process.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return wall_ns(), cpu, rss


def cdr_stamp(msg):
    endian = '<' if msg[1] & 1 else '>'
    sec, ns = struct.unpack_from(endian + 'iI', msg, 4)
    return sec*NS + ns, endian


def read_cloud_size(msg, endian):
    length, = struct.unpack_from(endian + 'I', msg, 12)
    offset = (16 + length + 3) & ~3
    h, w = struct.unpack_from(endian + 'II', msg, offset)
    return h*w


class WireAudit:
    """Check each real message pair, retaining at most half a simulated second of payloads."""
    def __init__(self):
        from rclpy.serialization import deserialize_message
        from sensor_msgs.msg import PointCloud2
        from verify_sensors import Evidence, parse_custom

        self.checks = Evidence(10, 'mps2', 2, 'imu_link', False, True)
        self.point_cloud = PointCloud2
        self.deserialize = deserialize_message
        self.parse_custom = parse_custom
        self.pending = {}
        self.first_stamp = {}
        self.last_stamp = {}
        self.pairs = self.points = self.errors = self.unpaired = self.interior_unpaired = 0
        self.min_span = self.max_span = None
        self.span_sum = 0
        self.examples = []

    def receive(self, topic, stamp, message):
        self.first_stamp.setdefault(topic, stamp)
        self.last_stamp[topic] = stamp
        pair = self.pending.setdefault(stamp, {})
        try:
            if topic == '/livox/points':
                cloud = self.deserialize(message, self.point_cloud)
                if cloud.header.frame_id != 'livox_frame':
                    raise ValueError('unexpected PointCloud2 frame')
                pair['points'] = cloud
            else:
                parsed_stamp, frame, timebase, hits = self.parse_custom(message)
                if parsed_stamp != stamp or frame != 'livox_frame':
                    raise ValueError('unexpected CustomMsg header')
                # This benchmark launch uses the 200 kHz firing grid and 10 Hz scans.
                firing_ns = stamp + hits['t'].astype(np.int64)
                if (not len(hits) or np.any(firing_ns % 5000) or
                        scan_slot(firing_ns[-1], 10) != scan_slot(stamp, 10) or
                        np.any(hits['line'] != (firing_ns // 5000 - 1) % 4)):
                    raise ValueError('unexpected firing time, scan slot or line')
                pair['custom'] = (timebase, hits)
            if len(pair) == 2:
                del self.pending[stamp]
                self.checks.compare(stamp, pair['points'], pair['custom'])
                span = self.checks.spans.pop()
                self.points += self.checks.counts.pop()
                self.checks.matches.pop()
                self.pairs += 1
                self.span_sum += span
                self.min_span = span if self.min_span is None else min(span, self.min_span)
                self.max_span = span if self.max_span is None else max(span, self.max_span)
        except (ValueError, AssertionError, struct.error) as exc:
            self.pending.pop(stamp, None)
            self.errors += 1
            if len(self.examples) < 5:
                self.examples.append(dict(stamp=stamp, error=repr(exc)))
        expired = [key for key in self.pending if key < stamp - NS // 2]
        for key in expired:
            del self.pending[key]
            self.unpaired += 1
            if len(self.first_stamp) == 2 and key >= max(self.first_stamp.values()):
                self.interior_unpaired += 1

    def report(self):
        interior = self.interior_unpaired
        if len(self.first_stamp) == 2:
            left, right = max(self.first_stamp.values()), min(self.last_stamp.values())
            interior += sum(left <= stamp <= right for stamp in self.pending)
        return dict(paired_scans=self.pairs, sample_points_checked=self.points,
                    checks_failed=self.errors, examples=self.examples,
                    unpaired_stamps=self.unpaired + len(self.pending), interior_unpaired=interior,
                    scan_offset_span_ns=dict(min=self.min_span, max=self.max_span,
                                             mean=self.span_sum/self.pairs if self.pairs else None))


def observe(node, proc, mode, args, folder):
    from geometry_msgs.msg import Twist
    from livox_ros_driver2.msg import CustomMsg
    from nav_msgs.msg import Odometry
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Imu, JointState, PointCloud2
    import rclpy

    types = {'/clock': Clock, '/livox/points': PointCloud2, '/livox/imu': Imu,
             '/ground_truth/odom': Odometry, '/joint_states': JointState}
    if mode == 'timed':
        types['/livox/lidar'] = CustomMsg
    streams = {topic: Series() for topic in types}
    cloud_times, clouds, resource_samples = [], [], []
    clock_age_ms = []
    odom_first = odom_last = None
    odom_distance = odom_yaw_travel = 0.
    last_yaw = min_height = max_height = None
    audit = WireAudit() if args.audit_timed else None
    seen = set()
    start = end = 0

    def receive(topic, message):
        nonlocal odom_first, odom_last, odom_distance, odom_yaw_travel
        nonlocal last_yaw, min_height, max_height
        wall = wall_ns()
        seen.add(topic)
        if not start or wall >= end:
            return
        if topic == '/ground_truth/odom':
            sec = message.header.stamp
            stamp = sec.sec*NS + sec.nanosec
            pose = message.pose.pose
            point = [pose.position.x, pose.position.y, pose.position.z,
                     pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
            if odom_last:
                odom_distance += math.dist(point[:2], odom_last[:2])
            else:
                odom_first = point
            q = pose.orientation
            yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
            if last_yaw is not None:
                odom_yaw_travel += abs(math.remainder(yaw - last_yaw, 2*math.pi))
            last_yaw = yaw
            z = pose.position.z
            min_height = z if min_height is None else min(min_height, z)
            max_height = z if max_height is None else max(max_height, z)
            odom_last = point
        else:
            stamp, endian = cdr_stamp(message)
            if topic == '/livox/points':
                if streams['/clock'].last is not None:
                    clock_age_ms.append((streams['/clock'].last[1] - stamp) / 1e6)
                cloud_times.append(wall)
                clouds.append((wall, stamp, read_cloud_size(message, endian)))
            if audit and topic in ('/livox/points', '/livox/lidar'):
                audit.receive(topic, stamp, message)
        streams[topic].add(wall, stamp)

    qos = QoSProfile(depth=128, reliability=ReliabilityPolicy.BEST_EFFORT)
    cloud_qos = QoSProfile(depth=128, reliability=ReliabilityPolicy.RELIABLE)
    for topic, kind in types.items():
        audited_cloud = audit and topic in ('/livox/points', '/livox/lidar')
        node.create_subscription(kind, topic, partial(receive, topic), cloud_qos if audited_cloud else qos,
                                 raw=topic != '/ground_truth/odom')
    command_publisher = None
    if args.motion != 'stand':
        command_publisher = node.create_publisher(Twist, '/cmd_vel', 10)
    next_command = 0

    def spin():
        nonlocal next_command
        if proc.poll() is not None:
            raise RuntimeError(f'ROS launch exited with {proc.returncode}; see {folder}/launch.log')
        rclpy.spin_once(node, timeout_sec=.05)
        now = wall_ns()
        if command_publisher and now >= next_command:
            twist = Twist()
            if args.motion == 'forward':
                twist.linear.x = args.speed
            else:
                twist.angular.z = args.yaw_rate
            command_publisher.publish(twist)
            next_command = now + NS//10

    deadline = wall_ns() + 120*NS
    while len(seen) < len(types):
        if wall_ns() >= deadline:
            raise TimeoutError(f'missing ROS topics {types.keys() - seen}; see {folder}/launch.log')
        spin()
    warm_end = wall_ns() + round(args.warmup*NS)
    while wall_ns() < warm_end:
        spin()
    with ExitStack() as stack:
        gpu_monitor(stack, folder)
        resource_samples.append(sample_tree(proc.pid))
        next_sample = wall_ns() + NS
        start = wall_ns()
        end = start + round(args.seconds*NS)
        while wall_ns() < end:
            spin()
            if wall_ns() >= next_sample:
                resource_samples.append(sample_tree(proc.pid))
                next_sample += NS

    with (folder/'cloud.csv').open('x') as file:
        writer = csv.writer(file)
        writer.writerow(['receiver_monotonic_raw_ns', 'header_ns', 'points'])
        writer.writerows(clouds)
    with (folder/'process.csv').open('x') as file:
        writer = csv.writer(file)
        writer.writerow(['receiver_monotonic_raw_ns', 'tree_cpu_seconds', 'tree_rss_bytes'])
        writer.writerows(resource_samples)
    cpu = [100*NS*(b[1]-a[1])/(b[0]-a[0]) for a,b in zip(resource_samples, resource_samples[1:])]
    rss = [sample[2]/(1024**2) for sample in resource_samples]
    slots = [scan_slot(row[1], 10) for row in clouds]
    intervals = [(b-a)/1e6 for a,b in zip(cloud_times,cloud_times[1:])]
    return dict(wall_clock='CLOCK_MONOTONIC_RAW', start_ns=start, end_ns=end, seconds=args.seconds,
                warmup_seconds=args.warmup, topics={k:v.report() for k,v in streams.items()},
                points_per_scan=stats([row[2] for row in clouds]),
                latest_clock_minus_cloud_header_ms=stats(clock_age_ms),
                first_100_clock_age_ms=stats(clock_age_ms[:100]), last_100_clock_age_ms=stats(clock_age_ms[-100:]),
                returns_per_sim_s=(sum(row[2] for row in clouds[1:])*NS/(clouds[-1][1]-clouds[0][1])
                                   if len(clouds)>1 and clouds[-1][1]>clouds[0][1] else None),
                cloud_interval_ms=stats(intervals), frames_per_10s=window_summary(clouds, start, end),
                timed_wire_audit=audit.report() if audit else None, odom_height_min_m=min_height, odom_height_max_m=max_height,
                odom_yaw_travel_rad=odom_yaw_travel,
                missing_scan_slots=sum(max(0,b-a-1) for a,b in zip(slots,slots[1:])),
                repeated_or_reversed_scan_slots=sum(b<=a for a,b in zip(slots,slots[1:])),
                cpu_percent_one_core=stats(cpu), tree_rss_MiB=stats(rss),
                first_tree_rss_MiB=rss[0], last_tree_rss_MiB=rss[-1],
                gpu=gpu_report(folder), first_odom_xyz_xyzw=odom_first,
                last_odom_xyz_xyzw=odom_last, odom_xy_path_length_m=odom_distance)


def main():
    import rclpy
    from ament_index_python.packages import get_package_prefix
    import go2_mujoco_sim.node as simulator_node

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--world', action='append', help='flat, building, factory, two_floor_stairs, factory_with_stairs, or absolute MJCF path')
    parser.add_argument('--case', dest='cases', choices=list(CONFIG), action='append',
                        help='A CPU timed, B GPU timed, C CPU snapshot, D GPU snapshot, E optimized GPU timed')
    parser.add_argument('--seconds', type=float, default=20.)
    parser.add_argument('--warmup', type=float, default=8.)
    parser.add_argument('--domain', type=int, default=120, help='first isolated localhost ROS domain')
    parser.add_argument('--motion', choices=['stand','forward','turn'], default='stand')
    parser.add_argument('--speed', type=float, default=.35, help='forward speed, m/s')
    parser.add_argument('--yaw-rate', type=float, default=.5, help='turn rate, rad/s')
    parser.add_argument('--controller', choices=['default','terrain'], default='default')
    parser.add_argument('--audit-timed', action='store_true',
                        help='check each paired Livox/PC2 wire frame and per-point time offsets')
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--rviz', action='store_true')
    parser.add_argument('--launch-arg', action='append', default=[], help='extra launch argument, e.g. lidar_batch_ms:=40')
    args = parser.parse_args()
    if not (math.isfinite(args.seconds) and args.seconds>0 and math.isfinite(args.warmup) and args.warmup>=0):
        parser.error('provide finite positive seconds and nonnegative warmup')
    matrix = list(scenarios(args.world or ['flat','building','factory'], args.cases or ['A', 'B', 'C', 'D']))
    if args.audit_timed and (not __debug__ or any(CONFIG[case][1] != 'timed' for _, case in matrix)):
        parser.error('--audit-timed requires timed cases and enabled Python assertions')
    if args.domain < 0 or args.domain + len(matrix)-1 > 232:
        parser.error('requested case domains must lie within 0 to 232')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for index, (world, case) in enumerate(matrix):
        folder = output / f'{index+1:02d}-{Path(world).stem}-{case}'
        folder.mkdir()
        backend, mode = CONFIG[case]
        os.environ.update(ROS_DOMAIN_ID=str(args.domain+index), ROS_LOCALHOST_ONLY='1',
                          ROS_LOG_DIR=str(folder/'ros-logs'), PYTHONUNBUFFERED='1')
        command = ['ros2','launch','go2_mujoco_sim','only_robot.launch.py',
                   f'world:={world}',f'lidar_backend:={backend}',f'sensor_mode:={mode}','scan_hz:=10',
                   f'controller:={args.controller}',f'gui:={str(args.gui).lower()}',
                   f'rviz:={str(args.rviz).lower()}',*args.launch_arg]
        print(f'{folder.name} running', flush=True)
        rclpy.init(args=[])
        try:
            observer = rclpy.create_node('go2_lidar_benchmark')
            try:
                with launch(command,folder/'launch.log',os.environ) as proc:
                    report = observe(observer,proc,mode,args,folder)
            finally:
                observer.destroy_node()
        finally:
            rclpy.try_shutdown()
        report.update(launch_exit_code=proc.returncode, case=case, world=world, mode=mode, backend=backend, motion=args.motion,
                      command=command, domain=int(os.environ['ROS_DOMAIN_ID']),
                      requested_vx=args.speed if args.motion=='forward' else 0.,
                      requested_wz=args.yaw_rate if args.motion=='turn' else 0.,
                      source=str(Path(simulator_node.__file__).resolve()),
                      prefix=get_package_prefix('go2_mujoco_sim'))
        (folder/'report.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
        audit = report['timed_wire_audit']
        if audit and (audit['checks_failed'] or audit['paired_scans'] < 2 or audit['interior_unpaired']
                      or report['missing_scan_slots'] or report['repeated_or_reversed_scan_slots']):
            raise RuntimeError(f'timed wire audit failed in {folder}')
        result = report['topics']['/livox/points']
        if any(v['count']<2 for v in report['topics'].values()):
            raise RuntimeError(f'insufficient messages in {folder}')
        print(f"{folder.name} {result['wall_hz']:.3f} wall Hz, RTF {report['topics']['/clock']['rtf']:.3f}", flush=True)


if __name__ == '__main__':
    main()
