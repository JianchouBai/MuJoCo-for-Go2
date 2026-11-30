#!/usr/bin/env python3
"""Feed a simulated rosbag to a local mapper or saved-map localizer and observe its outputs."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

TOOLS = Path(__file__).resolve().parent
PROFILE_NAMES = ('glim', 'fastlio', 'funny-mapping', 'funny-localization')
INPUTS = ('/livox/points', '/livox/lidar', '/livox/imu', '/clock', '/tf_static')


def stop(process):
    if process.poll() is not None:
        return
    # Ask the node to flush persistent maps before stopping its process group.
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=45)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def wait_for_inputs(process, profile, native_points):
    import rclpy
    rclpy.init()
    node = rclpy.create_node('go2_slam_replay')
    cloud = '/livox/points' if profile == 'glim' else '/livox/lidar'
    if native_points:
        cloud = '/go2/funny/points'
    try:
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline and process.poll() is None:
            if (node.count_subscribers(cloud) and node.count_subscribers('/livox/imu')
                    and (not native_points or node.count_publishers(cloud))):
                return
            rclpy.spin_once(node, timeout_sec=0.2)
        raise RuntimeError(f'{profile} input discovery failed, process status {process.poll()}')
    finally:
        node.destroy_node()
        rclpy.shutdown()


def consumer(args):
    if args.profile == 'glim':
        # This installed executable requires the workspace's GTSAM library order.
        return ['/bin/bash', '-c', 'source "$1" && shift && exec /usr/bin/python3 "$@"',
                'glim', str(args.glim_setup), str(TOOLS / 'glim.py'), str(args.output),
                '--backend', args.backend]
    if args.profile == 'fastlio':
        return ['/usr/bin/python3', str(TOOLS / 'fastlio.py'), str(args.output),
                '--scan-hz', str(args.scan_hz)]
    return ['/usr/bin/python3', str(TOOLS / 'funny.py'), args.profile.split('-')[1],
            str(args.output), *(['--native-points'] if args.native_points else [])]


def save_map(args):
    if args.profile == 'fastlio':
        return ['ros2', 'service', 'call', '/map_save', 'std_srvs/srv/Trigger', '{}']
    if args.profile == 'funny-mapping':
        return ['/usr/bin/python3', str(TOOLS / 'funny.py'), 'save', str(args.output)]
    return None


def run(args):
    evidence = args.output / args.profile
    evidence.mkdir(parents=True, exist_ok=False)
    os.environ.update(ROS_DOMAIN_ID=str(args.domain), ROS_LOCALHOST_ONLY='1',
                      ROS_LOG_DIR=str(evidence / 'ros-logs'))
    with ExitStack() as stack:
        def launch(command, name):
            log = stack.enter_context((evidence / f'{name}.log').open('w'))
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            stack.callback(stop, proc)
            return proc

        node = launch(consumer(args), 'node')
        if args.native_points:
            launch([sys.executable, str(TOOLS / 'funny_points.py')], 'points-bridge')
        wait_for_inputs(node, args.profile, args.native_points)
        observer = launch([sys.executable, str(TOOLS / 'observe.py'), args.profile,
                           str(evidence)], 'observe')
        if args.profile == 'funny-localization':
            initial = launch(['/usr/bin/python3', str(TOOLS / 'funny.py'), 'init',
                              str(args.output)], 'initial')
            if initial.wait(timeout=20):
                raise RuntimeError('initial pose delivery failed')
        player = launch(['ros2', 'bag', 'play', str(args.bag), '--rate', str(args.rate),
                         '--delay', '2', '--topics', *INPUTS], 'replay')
        if player.wait(timeout=args.timeout):
            raise RuntimeError('bag replay failed')
        time.sleep(args.drain)
        if node.poll() is not None or observer.poll() is not None:
            raise RuntimeError(f'early exit: estimator {node.poll()}, observer {observer.poll()}')
        save = save_map(args)
        if save and launch(save, 'save').wait(timeout=30):
            raise RuntimeError('map save service failed')
        stop(node)
        time.sleep(1)
        stop(observer)
    trajectory = evidence / 'trajectory.csv'
    if not trajectory.exists() or len(trajectory.read_text().splitlines()) <= 2:
        raise RuntimeError(f'no usable trajectory in {evidence}')
    if args.profile == 'glim':
        expected = args.output / 'map' / 'graph.bin'
    elif args.profile == 'fastlio':
        expected = args.output / 'map.pcd'
    else:
        expected = args.output / 'data/map.pcd'
    if not expected.is_file() or not expected.stat().st_size:
        raise RuntimeError(f'missing or empty map at {expected}')
    print(json.dumps({'profile': args.profile, 'evidence': str(evidence),
                      'map_bytes': expected.stat().st_size, 'node_exit': node.returncode}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=PROFILE_NAMES)
    parser.add_argument('bag', type=Path)
    parser.add_argument('output', type=Path, help='fresh run directory; reuse for Funny localization')
    parser.add_argument('--rate', type=float, default=0.65)
    parser.add_argument('--drain', type=float, default=3, help='wall seconds to drain estimator backlog')
    parser.add_argument('--timeout', type=float, default=240, help='maximum wall seconds for bag playback')
    parser.add_argument('--scan-hz', type=int, choices=(10,20), default=20)
    parser.add_argument('--native-points', action='store_true', help='use Funny native MID360 PC2 input')
    parser.add_argument('--domain', type=int, default=168)
    parser.add_argument('--backend', choices=('cpu','gpu'), default='gpu', help='GLIM only')
    parser.add_argument('--glim-setup', type=Path,
                        default=Path('/home/bjc/WorkSpace/ws_glim/setup_glim.bash'))
    args = parser.parse_args()
    if not args.bag.is_dir() or args.rate <= 0 or args.timeout <= 0 or args.drain < 0:
        parser.error('supply a rosbag directory, a positive rate/timeout and nonnegative drain time')
    if args.native_points and not args.profile.startswith('funny-'):
        parser.error('--native-points requires a Funny profile')
    args.output = args.output.resolve()
    run(args)


if __name__ == '__main__':
    main()
