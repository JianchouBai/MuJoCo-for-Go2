#!/usr/bin/env python3
"""Run the deployed Go2 policy from home along the measured stairs, without ROS."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path

import mujoco
import numpy as np
from ament_index_python.packages import get_package_share_path

from go2_mujoco_sim.core import Simulation
from go2_mujoco_sim.node import terrain_clearance


FOOT_NAMES = ('FL', 'FR', 'RL', 'RR')
STAIR_SITES = ('stairs_approach', 'stairs_turn1', 'stairs_turn2', 'stairs_exit')
ROOF_SITES = ('stairs_approach', 'stairs_turn1', 'stairs_turn1_out', 'stairs_turn2',
              'stairs_turn2_out', 'stairs_threshold', 'stairs_exit')
END_SUPPORT = {'two_floor_stairs': 'stairs_upper_deck', 'factory_with_stairs': 'northeast_building'}
STOP = (0., 0., 0.)


def route_for(world, sim):
    home = sim.data.qpos[:3].copy()
    home[2] -= terrain_clearance(sim.model, sim.data, home)
    if world == 'flat':
        waypoints = [[3., 0., 0.]]
    elif world == 'building':
        waypoints = [[1., -1.6, 0.], [6.25, -1.6, 0.], [17.5, -1.6, 1.8]]
    else:
        sites = ROOF_SITES if world == 'factory_with_stairs' else STAIR_SITES
        waypoints = [sim.data.site(name).xpos.copy() for name in sites]
        entry_direction = waypoints[1][:2] - waypoints[0][:2]
        entry_direction /= np.linalg.norm(entry_direction)
        approach = waypoints[0].copy()
        approach[:2] -= (2.5 if world == 'factory_with_stairs' else 1.) * entry_direction
        waypoints.insert(0, approach)
    return np.vstack((home, waypoints))


def body_command(xy, rotation, start, goal, speed):
    """Track a straight segment with sideways feedback, turning on each landing."""
    tangent = goal - start
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])
    remaining = goal - xy
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    error = math.remainder(math.atan2(tangent[1], tangent[0]) - yaw, 2 * math.pi)
    if abs(error) > .42:
        velocity = np.zeros(2)
    else:
        along = np.clip(1.7 * np.dot(remaining, tangent), -.30, speed)
        across = np.clip(1.8 * np.dot(remaining, normal), -.36, .36)
        velocity = along * tangent + across * normal
    c, s = math.cos(yaw), math.sin(yaw)
    return (c*velocity[0] + s*velocity[1], -s*velocity[0] + c*velocity[1],
            float(np.clip(2.6 * error, -1., 1.)))


def walk(sim, route, speed, required_support=None):
    data, model = sim.data, sim.model
    robot = model.body_rootid[model.geom_bodyid] == model.body('base').id
    feet = {model.geom(name).id: name for name in FOOT_NAMES}
    support_id = model.geom(required_support).id if required_support is not None else None
    contact_force = np.zeros(6)
    command = STOP
    target = 1
    last_progress = settle_at = 0.
    stable_since = None
    nearest = float('inf')
    peak_contacts = peak_self_contacts = 0
    min_clearance = float('inf')
    peak_tilt = peak_support = 0.
    footsteps = set()
    nonfoot_ticks = 0
    nonfoot_counts = Counter()
    first_nonfoot = {}
    last_nonfoot = {}
    waypoints_reached = []
    route_length = np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1).sum()
    traveled_xy = 0.
    previous_xy = data.qpos[:2].copy()
    while data.time < 20. + route_length / .11:
        sim.step(command)
        pos = data.qpos[:3]
        traveled_xy += math.hypot(*(pos[:2] - previous_xy))
        previous_xy[:] = pos[:2]
        rotation = data.body('base').xmat.reshape(3, 3)
        clearance = terrain_clearance(model, data, pos)
        support = float(pos[2] - clearance)
        tilt = math.degrees(math.acos(np.clip(rotation[2, 2], -1., 1.)))
        peak_tilt = max(peak_tilt, tilt)
        min_clearance = min(min_clearance, clearance)
        peak_support = max(peak_support, support)
        pairs = data.contact.geom
        peak_contacts = max(peak_contacts, data.ncon)
        peak_self_contacts = max(peak_self_contacts, int(np.count_nonzero(robot[pairs].all(axis=1))))
        grounded, loaded_feet, nonfoot_now = set(), set(), set()
        for contact_id, (a, b) in enumerate(pairs):
            if robot[a] == robot[b]:
                continue
            part, ground = (a, b) if robot[a] else (b, a)
            if part in feet:
                grounded.add(feet[part])
                footsteps.add(model.geom(ground).name)
                if settle_at and ground == support_id:
                    mujoco.mj_contactForce(model, data, contact_id, contact_force)
                    if contact_force[0] > .001:
                        loaded_feet.add(feet[part])
            else:
                nonfoot_now.add((part, ground))
        if nonfoot_now:
            nonfoot_ticks += 1
            nonfoot_counts.update(nonfoot_now)
            for pair in nonfoot_now:
                first_nonfoot.setdefault(pair, data.time)
                last_nonfoot[pair] = data.time
        if tilt > 60 or clearance < .15:
            status = 'fallen'
            break
        distance = np.linalg.norm(route[target, :2] - pos[:2])
        if settle_at:
            stable = (distance < .25 and abs(support - route[-1, 2]) < .04
                      and np.linalg.norm(data.qvel[:3]) < .15 and len(grounded) >= 3)
            if support_id is None and data.time - settle_at >= 1.:
                status = 'reached' if stable else 'did_not_settle'
                break
            if support_id is not None:
                # The terrain policy levels the base after stopping. Require a full
                # second of loaded contact on the target surface after that transition.
                if stable and len(loaded_feet) >= 3:
                    if stable_since is None:
                        stable_since = data.time
                    if data.time - stable_since >= 1.:
                        status = 'reached'
                        break
                else:
                    stable_since = None
                if data.time - settle_at >= 6.:
                    status = 'did_not_settle'
                    break
        elif distance < .12 and abs(support - route[target, 2]) < .08:
            waypoints_reached.append(round(data.time, 3))
            command = STOP
            if target == len(route) - 1:
                settle_at = data.time
            else:
                target += 1
                nearest = float('inf')
                last_progress = data.time
        elif data.time >= 1. and sim.steps % sim.decimation == 0:
            if distance < nearest - .04:
                nearest, last_progress = distance, data.time
            if data.time - last_progress > 10.:
                status = 'stalled'
                break
            command = body_command(pos[:2], rotation, route[target-1, :2], route[target, :2], speed)
    else:
        status = 'timeout'
    normal_forces = Counter()
    for contact_id, (a, b) in enumerate(data.contact.geom):
        if robot[a] == robot[b]:
            continue
        part, ground = (a, b) if robot[a] else (b, a)
        mujoco.mj_contactForce(model, data, contact_id, contact_force)
        normal_forces[part, ground] += float(contact_force[0])
    support_check = {}
    if required_support is not None:
        support_check = {'required_end_support': required_support, 'feet_on_end_support': sorted(loaded_feet),
                         'stable_end_support_s': round(data.time - stable_since, 3) if stable_since else 0.}
    return {
        **support_check,
        'result': status, 'elapsed_sim_s': round(data.time, 3), 'target_index': target,
        'start_waypoints_xyz_m': route.round(4).tolist(), 'arrival_times_sim_s': waypoints_reached,
        'end_xyz_m': pos.round(4).tolist(), 'end_support_z_m': round(support, 4),
        'end_target_xy_error_m': round(float(np.linalg.norm(pos[:2] - route[target, :2])), 4),
        'end_linear_speed_mps': round(float(np.linalg.norm(data.qvel[:3])), 4),
        'traveled_xy_m': round(traveled_xy, 4),
        'max_support_z_m': round(peak_support, 4), 'min_base_clearance_m': round(min_clearance, 4),
        'max_tilt_deg': round(peak_tilt, 2), 'peak_contacts': peak_contacts,
        'peak_robot_self_contacts': peak_self_contacts, 'end_feet_in_contact': sorted(grounded),
        'end_world_contact_forces': [
            {'robot_geom': model.geom(part).name or f'geom#{part}', 'world_geom': model.geom(ground).name,
             'summed_normal_n': round(normal, 2)}
            for (part, ground), normal in normal_forces.most_common()
        ],
        'foot_contact_geoms': sorted(footsteps),
        'nonfoot_world_contact_sim_s': round(nonfoot_ticks * model.opt.timestep, 3),
        'most_frequent_nonfoot_world_contacts': [
            {'robot_geom': model.geom(part).name or f'geom#{part}', 'world_geom': model.geom(ground).name,
             'contact_sim_s': round(ticks * model.opt.timestep, 3),
             'first_sim_s': round(first_nonfoot[part, ground], 3),
             'last_sim_s': round(last_nonfoot[part, ground], 3)}
            for (part, ground), ticks in nonfoot_counts.most_common(5)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worlds', nargs='+', choices=('flat', 'building', 'two_floor_stairs', 'factory_with_stairs'))
    parser.add_argument('--controller', choices=('default', 'terrain'), default='terrain')
    parser.add_argument('--collision-profile', choices=('sparse', 'full'), default='full')
    parser.add_argument('--speed', type=float, default=.83, help='Maximum forward speed reference (m/s)')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 0 < args.speed <= 1:
        parser.error('--speed must be between zero (exclusive) and 1 m/s')
    description = get_package_share_path('go2_mujoco_description')
    assets = Path(os.environ['GO2_MUJOCO_ASSETS'])
    results = []
    for world in args.worlds:
        sim = Simulation(assets, description/'worlds'/f'{world}.xml', payload_dir=description/'payload',
                         controller=args.controller, collision_profile=args.collision_profile)
        required_support = END_SUPPORT.get(world)
        report = dict(world=world, robot_model='assembly', controller=args.controller,
                      collision_profile=args.collision_profile,
                      max_forward_reference_mps=args.speed,
                      **walk(sim, route_for(world, sim), args.speed, required_support))
        print(json.dumps(report, allow_nan=False), flush=True)
        results.append(report)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
