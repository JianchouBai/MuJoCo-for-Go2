"""Physics-only measurements on the real Go2 geometry and CPU raycaster."""
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest
import xacro

from go2_mujoco_sim.core import Simulation


ROOT = Path(__file__).resolve().parents[1]
WORLD = ROOT / "src/go2_mujoco_description/worlds/flat.xml"
ASSETS = Path(os.environ.get("GO2_MUJOCO_ASSETS", ROOT / ".assets"))
STEP = 4_000_000
ZERO = (0, 0, 0)


def simulation(**kwargs):
    return Simulation(ASSETS, WORLD, (0.19, 0, 0.12), ZERO, **kwargs)


def scan_steps(sim, count, speed=0.0):
    # Prescribe the base trajectory exactly, retaining the real articulated
    # meshes, environment, BVH, aperture transform and ray intersections.
    frames = []
    for _ in range(count):
        sim.step(ZERO)
        stamp = sim.steps * STEP
        sim.data.qpos[:7] = (speed * stamp / 1e9, 0, 0.278, 1, 0, 0, 0)
        mujoco.mj_forward(sim.model, sim.data)
        frame = sim.timed_scan(stamp)
        if frame is not None:
            frames.append((stamp, frame))
    return frames


@pytest.mark.parametrize("backend", [
    "cpu",
    pytest.param("gpu_optimized", marks=pytest.mark.skipif(
        os.environ.get("GO2_TEST_GPU") != "1", reason="set GO2_TEST_GPU=1 to require CUDA")),
])
def test_actual_wall_distorts_and_deskews_with_point_time(backend):
    sim = simulation(lidar_backend=backend)
    for speed in (0.0, 2.0):
        sim.reset()
        [(end, frame)] = scan_steps(sim, 25, speed)
        x, y, z = frame.xyz.T
        wall = (x > 1) & (abs(y) < 0.5) & (z > 0) & (z < 0.7)
        assert np.count_nonzero(wall) > 25
        stamp = frame.stamp_ns + frame.offset_ns.astype(np.int64)
        assert 0 < stamp[0] < end and stamp[-1] <= end
        assert np.all(np.diff(stamp) > 0)
        assert frame.offset_ns[0] == 0
        assert (frame.line == (stamp // 5000 - 1) % 4).all()
        assert (stamp % 5000 == 0).all()
        assert (frame.tag == 0x10).all()
        assert frame.reflectivity.ptp() > 0
        for column in (frame.tag, frame.reflectivity, frame.line):
            assert column.dtype == np.uint8
        assert frame.xyz.dtype == np.float32 and frame.offset_ns.dtype == np.uint32
        assert np.isfinite(frame.xyz).all()
        # The end-of-step pose is used for every firing in that 4 ms batch.
        pose_time = (stamp[wall] + STEP - 1) // STEP * STEP
        np.testing.assert_array_equal(frame.pose_stamp_ns[wall], pose_time)
        assert np.all((frame.pose_stamp_ns - stamp >= 0) & (frame.pose_stamp_ns - stamp < STEP))
        np.testing.assert_allclose(x[wall] + 0.19 + speed * pose_time / 1e9, 5, atol=2e-6)
        np.testing.assert_allclose(x[wall] + 0.19 + speed * stamp[wall] / 1e9, 5,
                                   atol=speed * 0.004 + 2e-6)
        if speed:
            # The first pattern sweep crosses this narrow wall strip over 28 ms.
            assert np.ptp(x[wall]) > 0.04


def test_20hz_split_and_wrap_preserve_every_firing_and_direction():
    # A five-direction sequence wraps partway through batches and frames.
    # Its small forward angles all intersect the flat interior of the wall.
    sim = simulation(scan_hz=20, point_rate=2220)
    angles = np.array([0, .01, .02, .03, .04])
    sim.lidar.angles = np.column_stack([angles, np.zeros(5)])
    frames = scan_steps(sim, 50)
    assert [t for t, _ in frames] == [52_000_000, 100_000_000, 152_000_000, 200_000_000]
    for i, (_, frame) in enumerate(frames):
        assert len(frame.xyz) == 111
        ordinal = np.arange(i * 111, (i + 1) * 111)
        stamp = frame.stamp_ns + frame.offset_ns.astype(np.int64)
        expected = ((ordinal + 1) * 1_000_000_000 + 2219) // 2220
        np.testing.assert_array_equal(stamp, expected)
        np.testing.assert_array_equal(frame.line, ordinal % 4)
        np.testing.assert_allclose(frame.xyz[:, 1], 4.81 * np.tan(angles[ordinal % 5]), atol=2e-6)


def test_empty_frame_and_reset_reproducible_range_noise():
    sim = simulation(point_rate=2000, scan_hz=20, range_noise_std=0.025, sensor_seed=321)
    sim.lidar.angles = np.zeros((100, 2))
    [(end, first)] = scan_steps(sim, 13)
    assert first.xyz[:, 0].std() == pytest.approx(.025, abs=.008)
    assert first.xyz[:, 0].mean() == pytest.approx(4.81, abs=.008)
    sim.reset()
    [(repeated_end, repeated)] = scan_steps(sim, 13)
    assert end == repeated_end and first.stamp_ns == repeated.stamp_ns
    np.testing.assert_array_equal(first.xyz, repeated.xyz)
    sim.reset()
    sim.lidar.angles[:, 1] = np.pi / 2
    [(_, empty)] = scan_steps(sim, 13)
    assert empty.xyz.shape == (0, 3)
    assert not len(empty.offset_ns) and empty.stamp_ns == 500_000


def test_imu_gravity_and_rotating_lever_arm_with_interpolation():
    sim = simulation(imu_offset=(0.1, 0, 0), imu_rpy=(0, 0, np.pi / 2))
    np.testing.assert_allclose(sim.model.site('mid360_imu').pos, [.29, 0, .12])
    measured = []
    for i in range(1, 6):
        sim.step(ZERO)
        # Prescribed rigid trajectory at this instant. The generalized
        # accelerations are supplied to MuJoCo's real site sensor equations.
        sim.data.qpos[:7] = (0, 0, 2, 1, 0, 0, 0)
        sim.data.qvel[:] = 0
        omega = 0 if i <= 2 else 2 * i
        alpha = 0 if i <= 2 else 3
        sim.data.qvel[5] = omega
        mujoco.mj_forward(sim.model, sim.data)
        sim.data.qacc[:] = 0
        sim.data.qacc[5] = alpha
        mujoco.mj_rnePostConstraint(sim.model, sim.data)
        mujoco.mj_sensorAcc(sim.model, sim.data)
        sample = sim.imu_sample(i * STEP)
        if sample is not None:
            measured.append(sample)
    assert [t for t, _, _ in measured] == [5_000_000, 10_000_000, 15_000_000, 20_000_000]
    _, gyro, accel = measured[0]
    np.testing.assert_allclose(gyro, [0, 0, 0], atol=1e-8)
    np.testing.assert_allclose(accel, [0, 0, 9.81], atol=1e-8)
    # 10 ms interpolates halfway between zero spin at 8 ms and 6 rad/s
    # at 12 ms. The chip's x axis is base y; its y axis is negative base x.
    _, gyro, accel = measured[1]
    np.testing.assert_allclose(gyro, [0, 0, 3], atol=1e-8)
    np.testing.assert_allclose(accel, [.5 * 3 * .29, .5 * 36 * .29, 9.81], atol=1e-8)
    _, gyro, accel = measured[-1]
    np.testing.assert_allclose(gyro, [0, 0, 10], atol=1e-8)
    np.testing.assert_allclose(accel, [3 * .29, 100 * .29, 9.81], atol=1e-8)
    sim.reset()
    sim.step(ZERO)
    assert sim.imu_sample(STEP) is None


@pytest.mark.parametrize("frame_arg, expected", [(None, "imu_link"), ("chip", "chip"),
                                                  ("livox_frame", "livox_frame")])
def test_description_uses_selected_imu_frame(frame_arg, expected):
    args = {"assets": str(ASSETS)}
    if frame_arg:
        args["imu_frame"] = frame_arg
    if frame_arg == "livox_frame":
        args["imu_offset"] = "0 0 0"
    path = ROOT / "src/go2_mujoco_description/urdf/go2.urdf.xacro"
    robot = ET.fromstring(xacro.process_file(str(path), mappings=args).toxml())
    links = [link.get("name") for link in robot.findall("link")]
    assert links.count(expected) == 1
    assert links.count("imu_link") == int(expected == "imu_link")
    joint = robot.find("joint[@name='mid360_imu_mount']")
    if expected == "livox_frame":
        assert joint is None
    else:
        assert joint.find("child").get("link") == expected
        assert joint.find("parent").get("link") == "livox_frame"
