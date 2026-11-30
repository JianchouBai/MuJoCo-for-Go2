#!/usr/bin/env python3
"""Drive one real DDDMR action against the simulated Go2 and independently measure arrival."""
import argparse
import json
import math
from pathlib import Path
import time

import rclpy
from action_msgs.msg import GoalStatus
from dddmr_sys_core.action import PToPMoveBase
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import PointCloud2


def planar(msg):
    pose = msg.pose.pose
    q = pose.orientation
    yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    return pose.position.x, pose.position.y, yaw


def rotate_xy(x, y, angle):
    return x*math.cos(angle)-y*math.sin(angle), x*math.sin(angle)+y*math.cos(angle)


def verify(args):
    rclpy.init()
    node = rclpy.create_node('go2_dddmr_acceptance')
    stats = dict(truth=None, estimated=None, map_points=0, ground_points=0,
                 path_poses=0, path_messages=0, moving_cmds=0, last_cmd=None,
                 last_moving_cmd_ns=None, first_stationary_after_ns=None,
                 obstacle_frames=0, clock=0)
    def clock(msg):
        stats['clock'] = msg.clock.sec * 10**9 + msg.clock.nanosec
    def path(msg):
        stats['path_messages'] += 1
        stats['path_poses'] = max(stats['path_poses'], len(msg.poses))
    def twist(msg):
        velocity = (msg.linear.x,msg.linear.y,msg.angular.z)
        stats['last_cmd'] = velocity
        if max(abs(x) for x in velocity) > .01:
            stats['moving_cmds'] += 1
            stats['last_moving_cmd_ns'] = stats['clock']
            stats['first_stationary_after_ns'] = None
        elif stats['moving_cmds'] and stats['first_stationary_after_ns'] is None:
            stats['first_stationary_after_ns'] = stats['clock']
    best = QoSProfile(depth=30, reliability=ReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(Clock, '/clock', clock, best)
    node.create_subscription(Twist, '/cmd_vel', twist, 50)
    node.create_subscription(PathMsg, '/global_path', path, best)
    for topic, key in [('/ground_truth/odom','truth'),('/funny_odom','estimated')]:
        node.create_subscription(Odometry,topic,lambda m,k=key: stats.update({k:planar(m)}),best)
    for topic, key in [('/mapcloud','map_points'),('/mapground','ground_points')]:
        node.create_subscription(PointCloud2,topic,lambda m,k=key:stats.update({k:m.width*m.height}),
                                 QoSProfile(depth=2,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_subscription(PointCloud2,'/livox/non_ground',
                             lambda m:stats.update(obstacle_frames=stats['obstacle_frames']+int(m.width>0)),best)
    client = ActionClient(node, PToPMoveBase, '/p2p_move_base')
    handle = None
    started = time.monotonic()
    def spin_until(predicate, limit):
        while not predicate():
            if time.monotonic() > limit:
                raise TimeoutError(json.dumps(stats))
            rclpy.spin_once(node,timeout_sec=.1)
    try:
        spin_until(lambda: client.server_is_ready() and stats['truth'] and stats['estimated'] and
                   stats['ground_points'] and stats['map_points'] and stats['obstacle_frames']>=6,
                   started+60)
        # Allow map/perception plugins and static graph to finish startup.
        warm = stats['clock'] + 2_000_000_000
        spin_until(lambda: stats['clock']>=warm, started+75)
        for topic in ['/funny_odom','/livox/non_ground']:
            pubs=node.get_publishers_info_by_topic(topic)
            stats[topic+'_publishers']=[p.node_name for p in pubs]
            if len(pubs)!=1:
                raise RuntimeError(f'{topic} requires a single publisher: {pubs}')
        estimate, truth = stats['estimated'], stats['truth']
        dx,dy = rotate_xy(args.x-estimate[0],args.y-estimate[1], truth[2]-estimate[2])
        physical_target = (truth[0]+dx,truth[1]+dy)
        goal = PToPMoveBase.Goal()
        pose = goal.target_pose
        pose.header.frame_id='map'
        pose.header.stamp.sec,pose.header.stamp.nanosec = divmod(stats['clock'],10**9)
        pose.pose.position.x,pose.pose.position.y,pose.pose.position.z = args.x,args.y,args.z
        pose.pose.orientation.w = 1.
        send = client.send_goal_async(goal)
        spin_until(send.done, time.monotonic()+8)
        handle=send.result()
        if not handle.accepted:
            raise RuntimeError('DDDMR rejected goal')
        result=handle.get_result_async()
        sim_start=stats['clock']
        spin_until(result.done, time.monotonic()+args.timeout)
        settle=stats['clock']+900_000_000
        spin_until(lambda:stats['clock']>=settle,time.monotonic()+8)
        truth = stats['truth']
        error=math.dist(truth[:2],physical_target)
        stats.update(action_status=result.result().status, ground_truth_goal_xy_m=physical_target,
                     final_error_xy_m=error, elapsed_sim_s=(stats['clock']-sim_start)*1e-9,
                     goal_map_xyz_m=(args.x,args.y,args.z))
        if (result.result().status != GoalStatus.STATUS_SUCCEEDED or error > .25
                or not stats['moving_cmds'] or not stats['path_poses']
                or stats['first_stationary_after_ns'] is None):
            raise RuntimeError('goal acceptance criteria failed')
    finally:
        if handle is not None and handle.accepted and stats.get('action_status') is None:
            handle.cancel_goal_async()
        args.output.write_text(json.dumps(stats, indent=2)+'\n')
        print(json.dumps(stats),flush=True)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--x',type=float,default=0.9)
    parser.add_argument('--y',type=float,default=0.)
    parser.add_argument('--z',type=float,required=True)
    parser.add_argument('--timeout',type=float,default=90)
    verify(parser.parse_args())
