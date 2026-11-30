"""MID360 CUDA parity tests. Set GO2_TEST_GPU=1 to require a working CUDA backend."""
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from go2_mujoco_sim.core import Simulation


ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / 'src/go2_mujoco_description/worlds'
ASSETS = Path(os.environ.get('GO2_MUJOCO_ASSETS', ROOT / '.assets'))
REQUIRE_CUDA = pytest.mark.skipif(os.environ.get('GO2_TEST_GPU') != '1',
                                  reason='set GO2_TEST_GPU=1 to run the CUDA acceptance tests')


def simulation(world, backend, mount=(.19, 0, .12), **kwargs):
    return Simulation(ASSETS, WORLDS / f'{world}.xml', mount, (0, 0, 0),
                      lidar_backend=backend, **kwargs)


def test_simulation_rejects_unknown_lidar_backend():
    with pytest.raises(ValueError, match='(?i)backend'):
        simulation('flat', 'unknown')


def moving_frame(sim):
    # Prescribe identical poses for both backends, including a varying yaw.
    for step in range(1, 26):
        stamp_ns = step * sim.step_ns
        time_s = stamp_ns / 1e9
        sim.data.qpos[:2] = (time_s, -.3 * time_s)
        sim.data.qpos[3:7] = (np.cos(.4 * time_s), 0, 0, np.sin(.4 * time_s))
        mujoco.mj_forward(sim.model, sim.data)
        frame = sim.timed_scan(stamp_ns)
        assert (frame is not None) == (step == 25)
    return frame


def firing_times(frame):
    times = frame.stamp_ns + frame.offset_ns.astype(np.int64)
    assert len(times) > 1000 and np.all(np.diff(times) > 0)
    assert np.all(times % 5000 == 0) and 0 < times[0] <= times[-1] <= 100_000_000
    np.testing.assert_array_equal(frame.line, (times // 5000 - 1) % 4)
    np.testing.assert_array_equal(frame.pose_stamp_ns, (times + 3_999_999) // 4_000_000 * 4_000_000)
    assert frame.xyz.dtype == np.float32 and np.isfinite(frame.xyz).all()
    return times


@REQUIRE_CUDA
@pytest.mark.parametrize('world', ['flat', 'building', 'factory'])
def test_gpu_preserves_timed_cpu_returns(world, monkeypatch):
    cpu = moving_frame(simulation(world, 'cpu'))

    def unexpected_cpu_ray(*args, **kwargs):
        pytest.fail('GPU scan called the MuJoCo CPU raycaster')

    monkeypatch.setattr(mujoco, 'mj_multiRay', unexpected_cpu_ray)
    gpu = moving_frame(simulation(world, 'gpu'))
    cpu_times, gpu_times = firing_times(cpu), firing_times(gpu)
    common, cpu_idx, gpu_idx = np.intersect1d(cpu_times, gpu_times, return_indices=True)
    # Compare the same emitted beams. A silhouette can flip on a float32 boundary.
    assert len(common) / len(np.union1d(cpu_times, gpu_times)) >= .999
    error = np.linalg.norm(gpu.xyz[gpu_idx] - cpu.xyz[cpu_idx], axis=1)
    assert np.quantile(error, .999) < .005, (world, np.max(error))
    np.testing.assert_array_equal(gpu.tag[gpu_idx], cpu.tag[cpu_idx])


@REQUIRE_CUDA
def test_gpu_snapshot_drops_robot_occlusions_and_retains_ground_after_reset():
    sim = simulation('flat', 'gpu', mount=(-.5, 0, 0), point_rate=150, scan_hz=10)
    # From behind the trunk, +X hits the trunk. Looking backwards at -45°
    # hits the top of the housing within the blind zone. A shallower ray clears it.
    sim.lidar.angles = np.tile([[0, 0], [np.pi, -np.pi / 4], [np.pi, -.3]], (5, 1))
    housing_group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    geom_id = np.array([-1], dtype=np.int32)
    site = sim.data.site('lidar')
    backward_down = np.array([-1., 0., -1.]) / np.sqrt(2.)
    hit = mujoco.mj_ray(sim.model, sim.data, site.xpos, backward_down,
                        housing_group, True, -1, geom_id)
    assert geom_id[0] == sim.model.geom('lidar_housing').id and 0 < hit < sim.lidar.minimum
    height = site.xpos[2]
    expected = np.tile([-height / np.tan(.3), 0., -height], (5, 1))
    np.testing.assert_allclose(sim.scan(), expected, atol=1e-5)
    sim.reset()
    np.testing.assert_allclose(sim.scan(), expected, atol=1e-5)
