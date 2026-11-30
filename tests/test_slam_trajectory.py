import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/slam'))
from trajectory import compare, read_csv


def row(ns, position, yaw=0):
    return (ns, *position, *Rotation.from_euler('z', yaw, degrees=True).as_quat())


def test_sensor_arm_interpolation_first_pose_alignment_and_precise_times():
    epoch = 1_800_000_000_000_000_000
    truth = [row(epoch + n, [0, 0, 0], n / 2) for n in (0, 90, 180)]
    offset = [0.201, 0.02329, 0.07588]
    first_rotation = Rotation.from_euler('xyz', [13, 7, 35], degrees=True)
    estimates = []
    for n in (-5, 5, 50, 115, 165, 185):
        chip_rot = Rotation.from_euler('z', n / 2, degrees=True)
        estimates.append((epoch + n, *(first_rotation.apply(chip_rot.apply(offset)) + [5, 6, 8]),
                          *(first_rotation * chip_rot).as_quat()))
    result = compare(truth, estimates)
    assert result['paired_samples'] == 4 and result['estimate_samples'] == 6
    assert result['tracked_start_ns'] == epoch + 5
    assert result['tracked_end_ns'] == epoch + 165
    assert result['tracked_time_coverage'] == pytest.approx(160 / 180)
    assert result['ate_rmse_m'] < 1e-10 and result['yaw_rmse_deg'] < 1e-9


def test_no_trajectory_fit_after_initial_alignment():
    truth = [row(n, [n, 0, 0]) for n in (1, 2, 3)]
    est = [row(n, [10 + 2 * n, 0, 0], 10 * n) for n in (1, 2, 3)]
    result = compare(truth, est)
    # The first estimate's heading determines the entire rigid alignment.
    residual = 2 * math.sqrt(5 - 4 * math.cos(math.radians(10)))
    assert result['end_position_error_m'] == pytest.approx(residual)
    assert result['ate_rmse_m'] == pytest.approx(residual * math.sqrt(5 / 12))
    assert result['end_yaw_error_deg'] == pytest.approx(20)
    assert result['truth_travel_m'] == pytest.approx(2)


@pytest.mark.parametrize('bad', [
    [row(1, [0, 0, 0]), row(1, [0, 0, 0])],
    [row(2, [0, 0, 0]), row(1, [0, 0, 0])],
    [row(1, [0, 0, 0]), row(2, [np.nan, 0, 0])],
    [row(1, [0, 0, 0]), (2, 0, 0, 0, 0, 0, 0, 0)],
    [row(7, [0, 0, 0]), row(8, [0, 0, 0])],
])
def test_reject_invalid_and_disjoint_input(bad):
    with pytest.raises(ValueError):
        compare([row(1, [0, 0, 0]), row(2, [0, 0, 0])], bad)


def test_csv_requires_integer_time_and_complete_pose(tmp_path):
    path = tmp_path / 'poses.csv'
    path.write_text('t_ns,x,y,z,qx,qy,qz,qw\n1.2,0,0,0,0,0,0,1\n')
    with pytest.raises(ValueError):
        read_csv(path)
