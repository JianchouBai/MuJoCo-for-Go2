#!/usr/bin/env python3
"""Compare chip-frame odometry with the standard Go2 mount in a simulated ROS bag."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


COLUMNS = ('t_ns', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')
BASE_TO_CHIP_M = (0.201, 0.02329, 0.07588)


def read_csv(path):
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        if not set(COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError(f'{path} must contain columns {COLUMNS}')
        return [(int(r['t_ns']), *(float(r[k]) for k in COLUMNS[1:])) for r in reader]


def read_truth(bag):
    import rosbag2_py
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=['/ground_truth/odom']))
    rows = []
    while reader.has_next():
        _, data, _ = reader.read_next()
        msg = deserialize_message(data, Odometry)
        if (msg.header.frame_id, msg.child_frame_id) != ('ground_truth/odom', 'base_link'):
            raise ValueError('unexpected ground-truth odometry frame')
        stamp = msg.header.stamp
        pose = msg.pose.pose
        p, q = pose.position, pose.orientation
        rows.append((stamp.sec * 1_000_000_000 + stamp.nanosec, p.x, p.y, p.z, q.x, q.y, q.z, q.w))
    return rows


def unpack(rows, name):
    if len(rows) < 2:
        raise ValueError(f'{name}: at least two poses are required')
    stamps = np.asarray([row[0] for row in rows])
    if stamps.dtype.kind not in 'iu' or np.any(stamps < 0) or np.any(stamps[1:] <= stamps[:-1]):
        raise ValueError(f'{name}: stamps must be nonnegative, strictly increasing integer nanoseconds')
    poses = np.asarray([row[1:] for row in rows], dtype=float)
    if poses.shape != (len(stamps), 7) or not np.isfinite(poses).all():
        raise ValueError(f'{name}: expected a finite position and quaternion per stamp')
    if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1.0, rtol=0, atol=1e-3):
        raise ValueError(f'{name}: expected unit quaternions')
    return stamps, poses[:, :3], Rotation.from_quat(poses[:, 3:])


def heading(rotations):
    forward = rotations.apply([1.0, 0.0, 0.0])
    return np.arctan2(forward[:, 1], forward[:, 0])


def compare(truth_rows, estimate_rows):
    times, positions, orientations = unpack(truth_rows, 'truth')
    est_times, est_pos, est_rot = unpack(estimate_rows, 'estimate')
    paired = (est_times >= times[0]) & (est_times <= times[-1])
    stamps = est_times[paired]
    if len(stamps) < 2:
        raise ValueError('fewer than two estimates overlap the ground-truth interval')
    # Subtract int ns before converting so interpolation also works on epoch-stamped bags.
    elapsed = (times - times[0]) * 1e-9
    slerp = Slerp(elapsed, orientations)

    def chip_pose(at):
        seconds = (at - times[0]) * 1e-9
        base = np.column_stack([np.interp(seconds, elapsed, axis) for axis in positions.T])
        rotation = slerp(seconds)
        return base + rotation.apply(BASE_TO_CHIP_M), rotation

    chip_pos, chip_rot = chip_pose(stamps)
    est_pos, est_rot = est_pos[paired], est_rot[paired]
    rotation = chip_rot[0] * est_rot[0].inv()
    aligned_pos = rotation.apply(est_pos - est_pos[0]) + chip_pos[0]
    errors = np.linalg.norm(aligned_pos - chip_pos, axis=1)
    yaw = heading(rotation * est_rot) - heading(chip_rot)
    yaw = np.rad2deg(np.arctan2(np.sin(yaw), np.cos(yaw)))

    inside = times[(times > stamps[0]) & (times < stamps[-1])]
    path, _ = chip_pose(np.r_[stamps[0], inside, stamps[-1]])
    return {
        'truth_samples': len(times), 'estimate_samples': len(est_times), 'paired_samples': len(stamps),
        'tracked_start_ns': int(stamps[0]), 'tracked_end_ns': int(stamps[-1]),
        'tracked_duration_s': float((stamps[-1] - stamps[0]) * 1e-9),
        'tracked_time_coverage': float((stamps[-1] - stamps[0]) / (times[-1] - times[0])),
        'max_estimate_gap_s': float(np.max(np.diff(stamps)) * 1e-9),
        'truth_travel_m': float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))),
        'truth_max_distance_from_start_m': float(np.max(np.linalg.norm(path - path[0], axis=1))),
        'ate_rmse_m': float(np.sqrt(np.mean(errors**2))),
        'end_position_error_m': float(errors[-1]), 'yaw_rmse_deg': float(np.sqrt(np.mean(yaw**2))),
        'end_yaw_error_deg': float(yaw[-1]),
    }


def compare_saved_map(mapping_rows, localization_rows):
    """Compare chip poses in the same saved map without fitting any transform."""
    t, xyz, rot = unpack(mapping_rows, 'mapping')
    stamps, poses, attitudes = unpack(localization_rows, 'localization')
    keep = (stamps >= t[0]) & (stamps <= t[-1])
    if np.count_nonzero(keep) < 2:
        raise ValueError('saved-map comparison needs overlapping mapping and localization times')
    elapsed = (t-t[0])*1e-9
    sample = (stamps[keep]-t[0])*1e-9
    reference = np.column_stack([np.interp(sample, elapsed, axis) for axis in xyz.T])
    residual = np.linalg.norm(poses[keep]-reference, axis=1)
    yaw = heading(attitudes[keep])-heading(Slerp(elapsed,rot)(sample))
    yaw = np.rad2deg(np.arctan2(np.sin(yaw),np.cos(yaw)))
    return dict(paired_samples=len(sample), position_rmse_m=float(np.sqrt(np.mean(residual**2))),
                first_error_m=float(residual[0]), end_error_m=float(residual[-1]),
                yaw_rmse_deg=float(np.sqrt(np.mean(yaw**2))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--map-reference', type=Path, help='mapping trajectory for this saved-map replay')
    args = parser.parse_args()
    estimates = read_csv(args.csv)
    result = compare(read_truth(args.bag), estimates)
    if args.map_reference:
        result['same_map'] = compare_saved_map(read_csv(args.map_reference), estimates)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
