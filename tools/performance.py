#!/usr/bin/env python3
"""Measure an active ROS simulation without commanding it, or time the actual CPU policy offline."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import time

import numpy as np
import psutil


ROOT = Path(__file__).resolve().parents[1]
SECOND = 1_000_000_000


class Stream:
    def __init__(self):
        self.count = self.total_hits = self.first_hits = 0
        self.first_sim = self.last_sim = self.first_wall = self.last_wall = None

    def add(self, stamp_ns, wall_ns, hits=0):
        if not self.count:
            self.first_sim, self.first_wall, self.first_hits = stamp_ns, wall_ns, hits
        elif stamp_ns < self.last_sim:
            raise ValueError('simulation stamp rewound inside measurement interval')
        self.count += 1
        self.total_hits += hits
        self.last_sim, self.last_wall = stamp_ns, wall_ns

    def result(self):
        stats = {'count': self.count, 'total_hits': self.total_hits}
        if self.count >= 2:
            for label, delta in [('sim', self.last_sim-self.first_sim), ('wall', self.last_wall-self.first_wall)]:
                if delta:
                    stats[f'{label}_hz'] = (self.count - 1) * SECOND / delta
                    stats[f'hits_per_{label}_s'] = (self.total_hits-self.first_hits) * SECOND / delta
        return stats


def inference(samples):
    from go2_mujoco_sim.core import Simulation

    assets = Path(os.environ.get('GO2_MUJOCO_ASSETS', ROOT / '.assets'))
    scene = ROOT / 'src/go2_mujoco_description/worlds/flat.xml'
    sim = Simulation(assets, scene, (.19, 0., .12), (0., 0., 0.))
    predict = sim.controller.predict
    times = []

    def measured(observation):
        start = time.perf_counter_ns()
        actions = predict(observation)
        times.append((time.perf_counter_ns() - start) / 1e6)
        return actions

    sim.controller.predict = measured
    for i in range((samples + 10) * 5):
        sim.step((.3, 0., 0.) if i < 750 else (0., 0., .3))
    data = times[10:]
    return {'backend': 'OpenCV DNN CPU', 'warmup_calls': 10, 'measured_calls': len(data),
            'median_ms': float(np.median(data)), 'p95_ms': float(np.percentile(data, 95)),
            'max_ms': max(data)}


class ProcessMeter:
    """Measure CPU seconds and RSS of the given process trees or same-domain processes."""
    def __init__(self, domain, roots):
        self.domain, self.roots = domain, roots
        self.previous = {}

    def sample(self):
        now = time.monotonic()
        selected = []
        if self.roots:
            for pid in self.roots:
                try:
                    parent = psutil.Process(pid)
                    selected.extend([parent, *parent.children(recursive=True)])
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        else:
            for p in psutil.process_iter():
                try:
                    if p.environ().get('ROS_DOMAIN_ID') == self.domain:
                        selected.append(p)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        rows = []
        for p in set(selected):
            if p.pid == os.getpid():
                continue
            try:
                with p.oneshot():
                    ident = (p.pid, p.create_time())
                    cpu = p.cpu_times()
                    total = cpu.user + cpu.system
                    first = self.previous.get(ident)
                    cpu_pct = 100 * (total - first[1]) / (now - first[0]) if first else None
                    self.previous[ident] = (now, total)
                    rows.append({'pid': p.pid, 'name': p.name(), 'process_group': os.getpgid(p.pid),
                                 'cpu_percent_one_core': cpu_pct, 'rss_B': p.memory_info().rss})
            except (psutil.NoSuchProcess, psutil.AccessDenied, ProcessLookupError):
                continue
        return {'wall_monotonic_s': now, 'rss_sum_B': sum(p['rss_B'] for p in rows),
                'cpu_sum_percent_one_core': sum(p['cpu_percent_one_core'] or 0. for p in rows),
                'host_cpu_percent': psutil.cpu_percent(), 'processes': sorted(rows, key=lambda p: p['pid'])}


def host_report():
    def run(cmd):
        return subprocess.check_output(cmd, text=True).strip()

    local = [p for p in ('.venv', '.assets', 'src', 'build', 'install', 'log') if (ROOT / p).exists()]
    return {'free_bytes': run(['free', '-b']), 'df_bytes': run(['df', '-B1', str(ROOT)]),
            'du_allocated_bytes': run(['du', '-s', '-B1', *(str(ROOT / p) for p in local)])}


def observe(args):
    import rclpy
    from livox_ros_driver2.msg import CustomMsg
    from nav_msgs.msg import Odometry
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Imu, JointState, PointCloud2

    domain = os.environ.get('ROS_DOMAIN_ID')
    if not domain:
        raise ValueError('set ROS_DOMAIN_ID to the isolated simulation domain')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ('report.json', 'tegrastats.log')):
        raise FileExistsError(f'choose a fresh run directory under {output.parent}')
    types = {'/clock': Clock, '/livox/points': PointCloud2, '/livox/lidar': CustomMsg,
             '/livox/imu': Imu, '/joint_states': JointState, '/ground_truth/odom': Odometry}
    required = {'/clock', '/livox/points'}
    if args.wait_odom:
        required.add(args.wait_odom)
        types[args.wait_odom] = Odometry
    streams = {topic: Stream() for topic in types}
    ready = set()
    measuring = False

    def receive(topic, msg):
        ready.add(topic)
        if not measuring:
            return
        arrival = time.monotonic_ns()
        if topic == '/livox/points':
            stamp = msg.header.stamp
            streams[topic].add(stamp.sec*SECOND + stamp.nanosec, arrival, msg.width * msg.height)
        else:
            # CDR1: clock stamp / Header is first in all these types. Keep CustomMsg serialized.
            sec, ns = struct.unpack_from('<iI' if msg[1] & 1 else '>iI', msg, 4)
            streams[topic].add(sec*SECOND + ns, arrival)

    meter = ProcessMeter(domain, args.root_pid)
    gpu_log = output / 'tegrastats.log'
    samples = []
    rclpy.init(args=[])
    with ExitStack() as stack:
        stack.callback(rclpy.try_shutdown)
        node = rclpy.create_node('go2_performance_observer')
        stack.callback(node.destroy_node)
        qos = QoSProfile(depth=128, reliability=ReliabilityPolicy.BEST_EFFORT)
        for topic, kind in types.items():
            node.create_subscription(kind, topic, partial(receive, topic), qos,
                                     raw=(topic != '/livox/points'))
        until = time.monotonic() + args.wait_seconds
        while required - ready and time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=.1)
        if required - ready:
            raise TimeoutError(f'missing input topics: {required - ready}')
        gpu = None
        executable = shutil.which('tegrastats')
        if executable:
            file = stack.enter_context(gpu_log.open('x'))
            gpu_cmd = [executable, '--interval', '1000']
            if shutil.which('stdbuf'):
                gpu_cmd = ['stdbuf', '-oL', *gpu_cmd]
            gpu = subprocess.Popen(gpu_cmd, stdout=file, stderr=subprocess.STDOUT)

            def stop_gpu():
                if gpu.poll() is None:
                    gpu.terminate()
                    try:
                        gpu.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        gpu.kill()
                        gpu.wait()

            stack.callback(stop_gpu)
        meter.sample()
        start = time.monotonic()
        next_sample = start + 1
        measuring = True
        while time.monotonic() - start < args.seconds:
            rclpy.spin_once(node, timeout_sec=.05)
            if time.monotonic() >= next_sample:
                samples.append(meter.sample())
                next_sample += 1
        duration = time.monotonic() - start
    if any(streams[t].count < 2 for t in required):
        raise RuntimeError('measurement window did not contain two samples per required topic')
    clock = streams['/clock']
    gpu_text = gpu_log.read_text() if gpu_log.is_file() else ''
    loads = [int(n) for n in re.findall(r'GR3D_FREQ\s+(\d+)%', gpu_text)]
    process_cpu = [s['cpu_sum_percent_one_core'] for s in samples if s['processes']]
    process_rss = [s['rss_sum_B'] for s in samples if s['processes']]
    report = {
        'wall_duration_s': duration, 'ros_domain_id': domain, 'root_pids': args.root_pid,
        'rtf': (clock.last_sim-clock.first_sim)/(clock.last_wall-clock.first_wall),
        'topics': {name: stream.result() for name, stream in streams.items()},
        'process_samples': samples,
        'process_summary': {'samples': len(process_cpu),
                            'mean_cpu_percent_one_core': float(np.mean(process_cpu)) if process_cpu else None,
                            'peak_cpu_percent_one_core': max(process_cpu, default=None),
                            'peak_rss_sum_B': max(process_rss, default=None)},
        'gpu_load_percent': {'samples': len(loads), 'mean': float(np.mean(loads)) if loads else None,
                             'max': max(loads, default=None)},
        'host': host_report(),
    }
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return {k: v for k, v in report.items() if k not in ('host', 'process_samples')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    cpu = sub.add_parser('policy', help='isolated CPU inference latency on real simulation observations')
    cpu.add_argument('--samples', type=int, default=250)
    live = sub.add_parser('observe', help='passively measure the current ROS domain')
    live.add_argument('output', type=Path)
    live.add_argument('--seconds', type=float, default=15.)
    live.add_argument('--wait-seconds', type=float, default=90.)
    live.add_argument('--wait-odom', help='include and wait for this SLAM odometry topic')
    live.add_argument('--root-pid', action='append', type=int, default=[],
                      help='limit process stats to this PID and children (repeatable)')
    args = parser.parse_args()
    if args.mode == 'policy':
        if args.samples < 1:
            parser.error('samples must be positive')
        result = inference(args.samples)
    else:
        if not np.isfinite([args.seconds, args.wait_seconds]).all() or min(args.seconds, args.wait_seconds) <= 0:
            parser.error('durations must be finite and positive')
        result = observe(args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
