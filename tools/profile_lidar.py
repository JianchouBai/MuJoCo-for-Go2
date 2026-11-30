"""Measure legacy MID360 per-frame costs on deterministic physics trajectories.

Use a separate run for instrumented timings. Warp's synchronous waits include
device work already queued by AABB updates, refits and ray kernels.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from go2_mujoco_sim.core import Simulation

ROOT = Path(__file__).resolve().parents[1]
CLOCK = getattr(time, 'CLOCK_MONOTONIC_RAW', time.CLOCK_MONOTONIC)


def now():
    return time.clock_gettime_ns(CLOCK)


class Sections:
    def __init__(self):
        self.ns = defaultdict(int)
        self.calls = defaultdict(int)

    def wrap(self, function, label, fence=None):
        def measured(*args, **kwargs):
            start = now()
            result = function(*args, **kwargs)
            if fence:
                fence()
            self.ns[label] += now() - start
            self.calls[label] += 1
            return result
        return measured


def instrument(stack, sim, sections, fenced):
    import warp as wp
    import mujoco_lidar.core_warp.mjlidar_warp as upstream

    device = sim.lidar.environment.device
    fence = (lambda: wp.synchronize_device(device)) if fenced else None

    class WarpTiming:
        def __getattr__(self, name):
            return getattr(wp, name)

        def launch(self, kernel, *args, **kwargs):
            label = 'bvh' if kernel.key.startswith('update_aabbs') else 'ray_kernel'
            return sections.wrap(wp.launch, label, fence)(kernel, *args, **kwargs)

    timing = WarpTiming()
    for name, label in [('array', 'input_alloc_upload'), ('zeros', 'output_alloc_zero'),
                        ('synchronize_device', 'explicit_wait')]:
        setattr(timing, name, sections.wrap(getattr(wp, name), label,
                                           None if name == 'synchronize_device' else fence))
    stack.enter_context(patch.object(upstream, 'wp', timing))
    for caster in (sim.lidar.environment, sim.lidar.robot):
        for name in ('get_distances', 'get_hit_points'):
            stack.enter_context(patch.object(caster, name, sections.wrap(getattr(caster, name), 'readback')))
        for name in ('refit', 'rebuild'):
            stack.enter_context(patch.object(caster._bvh, name,
                                            sections.wrap(getattr(caster._bvh, name), 'bvh', fence)))


def run_case(world, backend, mode, frames, detail, window):
    kwargs = {'lidar_batch_ms': window} if backend == 'gpu_optimized' else {}
    sim = Simulation(Path(os.environ['GO2_MUJOCO_ASSETS']),
                     ROOT / 'src/go2_mujoco_description/worlds' / f'{world}.xml',
                     (.19, 0, .12), (0, 0, 0), lidar_backend=backend, **kwargs)
    steps = 100_000_000 // sim.step_ns
    sections = Sections()
    traces = Sections()

    def frame():
        total = hits = 0
        for i in range(steps):
            sim.step((0., 0., 0.))
            if mode == 'timed' or i == steps - 1:
                start = now()
                if mode == 'timed':
                    scan = sim.timed_scan(sim.steps * sim.step_ns)
                    if scan is not None:
                        hits = len(scan.xyz)
                else:
                    hits = len(sim.scan())
                total += now() - start
        return total, hits

    for _ in range(4):
        frame()
    gpu_events = defaultdict(lambda: [0, 0.])
    with ExitStack() as stack:
        if detail == 'device':
            import warp as wp

            def collect():
                for event in wp.timing_end():
                    totals = gpu_events[event.name]
                    totals[0] += 1
                    totals[1] += event.elapsed
            wp.timing_begin()
            stack.callback(collect)
        elif detail != 'normal':
            if backend == 'gpu':
                instrument(stack, sim, sections, detail == 'fenced')
            for label, caster in [('environment', sim.lidar.environment), ('robot', sim.lidar.robot)]:
                stack.enter_context(patch.object(caster, 'trace_rays',
                                                 traces.wrap(caster.trace_rays, label)))
        times, hits = zip(*(frame() for _ in range(frames)))
    ms = sum(times) / frames / 1e6
    per_frame = {k: v / frames / 1e6 for k, v in sections.ns.items()}
    if per_frame:
        per_frame['other_host'] = ms - sum(per_frame.values())
    return dict(world=world, backend=backend, mode=mode, window_ms=window, profile=detail,
                frames=frames, hits=sum(hits), frame_ms=ms,
                lidar_call_ms=ms / (steps if mode == 'timed' else 1),
                frame_p95_ms=float(np.percentile(times, 95)) / 1e6, frame_max_ms=max(times) / 1e6,
                trace_ms_per_call={k: v / traces.calls[k] / 1e6 for k, v in traces.ns.items()},
                trace_ms_per_frame={k: v / frames / 1e6 for k, v in traces.ns.items()},
                sections_ms_per_frame=per_frame,
                gpu_events_per_frame={k: {'calls': n/frames, 'ms': t/frames}
                                      for k, (n, t) in gpu_events.items()},
                calls_per_frame={k: n / frames for k, n in sections.calls.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--frames', type=int, default=20)
    parser.add_argument('--device-events-only', action='store_true',
                        help='record Warp CUDA-event durations in a separate instrumented run')
    parser.add_argument('--modes', nargs='+', default=['timed', 'snapshot'],
                        choices=['timed', 'snapshot'])
    parser.add_argument('--backends', nargs='+', default=['cpu', 'gpu'],
                        choices=['cpu', 'gpu', 'gpu_optimized'])
    parser.add_argument('--worlds', nargs='+', default=['flat', 'building', 'factory'])
    parser.add_argument('--windows', nargs='+', type=int, default=[20])
    args = parser.parse_args()
    if args.device_events_only and 'cpu' in args.backends:
        parser.error('device events require --backends gpu or gpu_optimized')
    if args.frames <= 0:
        parser.error('frames must be positive')
    with args.output.open('x') as out:
        for world in args.worlds:
            for backend in args.backends:
                details = {'gpu': ['normal', 'passive', 'fenced'], 'cpu': ['normal', 'passive']}
                for mode in args.modes:
                    for detail in (['device'] if args.device_events_only else details.get(backend, ['normal'])):
                        for window in (args.windows if backend == 'gpu_optimized' else [None]):
                            row = run_case(world, backend, mode, args.frames, detail, window)
                            print(json.dumps(row), file=out, flush=True)
                            print(world, backend, mode, detail, round(row['frame_ms'], 3), flush=True)


if __name__ == '__main__':
    main()
