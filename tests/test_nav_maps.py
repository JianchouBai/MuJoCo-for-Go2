import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/nav"))
from maps import build_flat_maps, read_cloud


def test_flat_floor_interpolated_inside_observed_hull_with_obstacle_mask():
    x, y = np.meshgrid(np.linspace(-3, 3, 13), np.linspace(-3, 3, 13))
    xy = np.column_stack((x.ravel(), y.ravel()))
    xy = xy[np.linalg.norm(xy, axis=1) > 1.8]
    floor = np.column_stack((xy, 0.01 * xy[:, 0] - 0.02 * xy[:, 1] - 0.35))
    obstacle = np.array([[1., 0., h] for h in (-0.18, 0., 0.5)])
    points = np.vstack((floor, obstacle))
    ground, observed, report = build_flat_maps(points, (-4, 4, -4, 4))
    np.testing.assert_allclose(report["floor_z_ax_by_c"], [0.01, -0.02, -0.35])
    assert report["floor_inlier_count"] == len(floor)
    np.testing.assert_allclose(observed, obstacle)
    assert np.min(np.linalg.norm(ground[:, :2], axis=1)) < 1.e-4
    assert np.max(abs(ground[:, :2])) <= 3.001
    assert np.min(np.linalg.norm(ground[:, :2] - [1., 0.], axis=1)) > 0.19


def test_reject_wall_only_points_and_truncated_binary_pcd(tmp_path):
    z, y = np.meshgrid(np.linspace(-0.5, 0.5, 13), np.linspace(-2, 2, 13))
    with pytest.raises(ValueError, match="floor"):
        build_flat_maps(np.column_stack((np.zeros(y.size), y.ravel(), z.ravel())),
                        (-1, 1, -1, 1))
    path = tmp_path / "short.pcd"
    path.write_bytes(b"FIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\n"
                     b"COUNT 1 1 1 1\nWIDTH 3\nHEIGHT 1\nPOINTS 3\nDATA binary\n123")
    with pytest.raises(ValueError, match="payload"):
        read_cloud(path)
