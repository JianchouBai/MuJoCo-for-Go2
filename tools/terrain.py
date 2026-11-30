#!/usr/bin/env python3
"""Measure the default Go2 policy crossing modelled terrain without ROS or a viewer."""

import argparse
import json
import math
import os
from pathlib import Path

import mujoco
import numpy as np

from go2_mujoco_sim.core import Simulation
from go2_mujoco_sim.node import terrain_clearance


ROOT = Path(__file__).resolve().parents[1]
# Each approach starts standing on a landing. Columns are x, y, heading, goal x.
ROUTES = {
    'flat': (0., 0., 0., 3.0),
    'ramp': (0.25, 1.6, 0., 16.75),
    'stairs-up': (6.25, -1.6, 0., 16.75),
    'stairs-down': (16.75, -1.6, math.pi, 6.25),
}


def traverse(sim, route):
    """Steer a body-velocity reference along one lane using measured pose as feedback."""
    start_x, lane_y, heading, goal = ROUTES[route]
    direction = 1. if goal > start_x else -1.
    sim.reset()
    pose = sim.data.qpos[:7]
    # Select this trial's initial condition before its first physics step.
    ground_z = 3.0 - terrain_clearance(sim.model, sim.data, [start_x, lane_y, 3.0])
    pose[:3] = [start_x, lane_y, ground_z + pose[2]]
    pose[3:] = [math.cos(heading / 2), 0., 0., math.sin(heading / 2)]
    mujoco.mj_forward(sim.model, sim.data)
    start = pose[:3].tolist()
    command = (0., 0., 0.)
    result = 'timeout'
    maximum_cross_track = maximum_tilt = maximum_progress = 0.
    minimum_clearance = float('inf')
    stopping_at = None
    time_limit = 8.0 + abs(goal - start_x) / .17
    while sim.data.time < time_limit:
        sim.step(command)
        x, y, z = pose[:3]
        elapsed = sim.data.time
        matrix = sim.data.body('base').xmat.reshape(3, 3)
        clearance = terrain_clearance(sim.model, sim.data, pose[:3])
        tilt = math.acos(np.clip(matrix[2, 2], -1, 1))
        minimum_clearance = min(minimum_clearance, clearance)
        maximum_tilt = max(maximum_tilt, tilt)
        maximum_cross_track = max(maximum_cross_track, abs(y - lane_y))
        maximum_progress = max(maximum_progress, direction * (x - start_x))
        if tilt > math.radians(60) or clearance < .15:
            result = 'fallen'
            break
        if abs(y - lane_y) > .70:
            result = 'left_lane'
            break
        if elapsed < 1.0:
            continue
        if stopping_at is not None:
            if elapsed - stopping_at >= 1.0:
                result = 'reached' if abs(goal - x) < .25 and abs(y - lane_y) < .25 else 'missed_goal'
                break
            continue
        if abs(goal - x) < .10 and abs(y - lane_y) < .20:
            stopping_at = elapsed
            command = (0., 0., 0.)
            continue
        if sim.steps % sim.decimation == 0:
            yaw = math.atan2(matrix[1, 0], matrix[0, 0])
            yaw_error = math.remainder(heading - yaw, 2 * math.pi)
            # Small velocity references leave this pretrained policy standing.
            wx = math.copysign(np.clip(.9 * abs(goal - x), .25, .55), goal - x)
            wy = np.clip(1.5 * (lane_y - y), -.35, .35)
            c, s = math.cos(yaw), math.sin(yaw)
            command = (c * wx + s * wy, -s * wx + c * wy, np.clip(2.4 * yaw_error, -.8, .8))
    return {
        'route': route, 'result': result, 'start_xyz_m': start, 'end_xyz_m': pose[:3].tolist(),
        'goal_xy_m': [goal, lane_y], 'elapsed_sim_s': round(sim.data.time, 6),
        'max_along_lane_progress_m': float(maximum_progress), 'max_cross_track_m': float(maximum_cross_track),
        'minimum_clearance_m': float(minimum_clearance), 'max_tilt_deg': math.degrees(maximum_tilt),
        'start_support_z_m': ground_z,
        'end_support_z_m': float(pose[2] - terrain_clearance(sim.model, sim.data, pose[:3])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller',choices=('default','terrain'),default='default')
    parser.add_argument('routes', nargs='*', help='flat, ramp, stairs-up, stairs-down (default all)')
    args = parser.parse_args()
    routes = args.routes or list(ROUTES)
    if set(routes) - ROUTES.keys():
        parser.error('unknown route. Choose from ' + ', '.join(ROUTES))
    assets = Path(os.environ.get('GO2_MUJOCO_ASSETS', ROOT / '.assets'))
    world = ROOT / 'src/go2_mujoco_description/worlds/building.xml'
    sim = Simulation(assets, world, (.19, 0., .12), (0., 0., 0.), controller=args.controller)
    for route in routes:
        print(json.dumps(dict(controller=args.controller, **traverse(sim, route)), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
