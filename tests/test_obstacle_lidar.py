"""Placed obstacles in real MID360 returns and the published cloud formats."""
import os
import struct
from pathlib import Path

import numpy as np
import pytest
from livox_ros_driver2.msg import CustomMsg
from rclpy.serialization import deserialize_message

from go2_mujoco_sim.core import Simulation
from go2_mujoco_sim.livox_messages import make_serialized_clouds
from go2_mujoco_sim.obstacle_geometry import Obstacle


ROOT = Path(__file__).resolve().parents[1]
DESCRIPTION = ROOT / 'src/go2_mujoco_description'
ASSETS = Path(os.environ.get('GO2_MUJOCO_ASSETS', ROOT / '.assets'))
REQUIRE_CUDA = pytest.mark.skipif(os.environ.get('GO2_TEST_GPU') != '1',
                                  reason='set GO2_TEST_GPU=1 to require CUDA')
BACKENDS = ['cpu', pytest.param('gpu', marks=REQUIRE_CUDA),
            pytest.param('gpu_optimized', marks=REQUIRE_CUDA)]


def above_ground_near(cloud, xy):
    # The factory yard is empty here. Discard the existing floor triangles.
    return cloud[(np.max(np.abs(cloud[:, :2] - xy), axis=1) < .27) & (cloud[:, 2] > .04)]


@pytest.mark.parametrize('backend', BACKENDS)
def test_factory_cloud_follows_box_and_cylinder_edits(backend):
    sim = Simulation(ASSETS, DESCRIPTION / 'worlds/factory.xml', payload_dir=DESCRIPTION / 'payload',
                     obstacle_capacity=2, lidar_backend=backend)
    # Repeat the first 20,000 shipped firing angles so deletion can be compared
    # point-for-point without resetting the raycaster or its geometry caches.
    sim.lidar.angles = sim.lidar.angles[:sim.lidar.count]
    aperture = sim.data.site('lidar')

    def world_points():
        return sim.scan() @ aperture.xmat.reshape(3, 3).T + aperture.xpos

    box = Obstacle('box', (1.4, -.25))
    moved = Obstacle('box', (1.4, -.95))
    cylinder = Obstacle('cylinder', (2., .75))
    empty = world_points()
    for obstacle in (box, moved, cylinder):
        assert not len(above_ground_near(empty, obstacle.xy))

    for current_box in (box, moved):
        sim.set_obstacles((current_box, cylinder))
        placed = world_points()
        box_hits = above_ground_near(placed, current_box.xy)
        # The aperture is below the top. Returns lie on front or side faces.
        assert len(box_hits) > 100
        box_extent = np.max(np.abs(box_hits[:, :2] - current_box.xy), axis=1)
        np.testing.assert_allclose(box_extent, .25, atol=2e-5)
        assert .46 < np.max(box_hits[:, 2]) <= .50002
        cylinder_hits = above_ground_near(placed, cylinder.xy)
        assert len(cylinder_hits) > 100
        radii = np.linalg.norm(cylinder_hits[:, :2] - cylinder.xy, axis=1)
        np.testing.assert_allclose(radii, .25, atol=2e-5)
        assert .75 < np.max(cylinder_hits[:, 2]) <= .80002
        if current_box == moved:
            assert not len(above_ground_near(placed, box.xy))

    sim.set_obstacles(())
    np.testing.assert_allclose(world_points(), empty, rtol=0, atol=2e-5)


@pytest.mark.parametrize('backend', BACKENDS)
def test_timed_clouds_use_the_obstacle_pose_at_each_firing(backend):
    # One 20 ms frame fits inside one 40 ms optimized submission. Hold the
    # Go2 still and sight straight ahead from its x=.19 m aperture.
    sim = Simulation(ASSETS, DESCRIPTION / 'worlds/flat.xml', obstacle_capacity=2,
                     lidar_backend=backend, lidar_batch_ms=40, point_rate=1000, scan_hz=50)
    sim.lidar.angles = np.zeros((sim.lidar.count, 2))
    edits = [(), (Obstacle('box', (2., 0.)),), (Obstacle('box', (3., 0.)),),
             (Obstacle('cylinder', (2., .15)),), ()]
    for step, obstacles in enumerate(edits, start=1):
        sim.set_obstacles(obstacles)
        frame = sim.timed_scan(step * sim.step_ns)
        assert (frame is not None) == (step == len(edits))

    # Wall at x=5; box front at center-.25; cylinder chord at y=0
    # cuts .20 m ahead of its center because its axis is offset by .15 m.
    x = np.repeat([4.81, 1.56, 2.56, 1.61, 4.81], 4)
    expected = np.column_stack((x, np.zeros((len(x), 2))))
    np.testing.assert_allclose(frame.xyz, expected, rtol=0, atol=3e-6)
    times = np.arange(1, 21) * 1_000_000
    np.testing.assert_array_equal(frame.stamp_ns + frame.offset_ns, times)
    np.testing.assert_array_equal(frame.pose_stamp_ns, np.repeat(times[3::4], 4))

    pc2, cdr = make_serialized_clouds(frame, 'livox_frame')
    custom = deserialize_message(cdr, CustomMsg)
    assert custom.header == pc2.header and custom.header.frame_id == 'livox_frame'
    assert custom.header.stamp.sec == 0 and custom.header.stamp.nanosec == custom.timebase == times[0]
    assert len(custom.points) == custom.point_num == pc2.width == len(x)
    rows = list(struct.iter_unpack('<fffIfBB', pc2.data))
    assert pc2.point_step == 22 and len(rows) == len(x)
    for i, (point, row) in enumerate(zip(custom.points, rows)):
        assert (point.x, point.y, point.z) == row[:3]
        np.testing.assert_allclose(row[:3], expected[i], rtol=0, atol=3e-6)
        assert point.offset_time == row[3] == times[i] - times[0]
        assert point.reflectivity == row[4] == round(255 / (1 + x[i] ** 2 / 25))
        assert point.tag == row[5] == 0x10
        assert point.line == row[6] == i % 4
