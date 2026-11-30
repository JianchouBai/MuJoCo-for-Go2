"""Multi-pose MID360 geometry, firing-time and reset regressions."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from go2_mujoco_sim.lidar import Mid360


REQUIRE_CUDA = pytest.mark.skipif(os.environ.get('GO2_TEST_GPU') != '1',
                                  reason='set GO2_TEST_GPU=1 for the two CUDA raycasters')


@pytest.fixture
def scene(tmp_path):
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <body name="scanner" mocap="true"><site name="lidar"/></body>
      <geom group="1" pos="5 0 0" type="box" size=".1 4 4"/>
      <geom group="3" pos=".2 0 0" type="box" size=".02 1 1"/>
      <body name="target" mocap="true" pos="2 0 0">
        <body name="welded_target"><geom group="1" type="box" size=".06 .21 .5"/></body>
      </body>
      <body name="leg" pos=".5 0 0">
        <joint type="slide" axis="0 1 0"/>
        <geom group="0" type="sphere" size=".06"/>
      </body>
    </worldbody></mujoco>
    """)
    angles = np.array([[0, 0], [.35, 0], [-.35, 0], [0, np.pi / 2], [.08, 0], [-.08, 0]])
    pattern = tmp_path / 'angles.npy'
    np.save(pattern, np.resize(angles, (113, 2)))
    return model, mujoco.MjData(model), pattern


@pytest.mark.parametrize('invalid', [0, -1, 1.5, True])
def test_requires_positive_integer_batch_window(scene, invalid):
    model, _, pattern = scene
    with pytest.raises(ValueError, match='lidar_batch_ms'):
        Mid360(model, pattern, 2220, 20, .1, 10, backend='gpu_optimized', lidar_batch_ms=invalid)


@pytest.mark.parametrize(('step_ms', 'window_ms', 'batch_sizes_per_frame'), [
    (4, 4, [800] * 25), (5, 4, [1000] * 20),
    (4, 20, [4000] * 5), (5, 20, [4000] * 5),
    (4, 40, [8000, 8000, 4000]), (5, 40, [8000, 8000, 4000]),
    (4, 100, [20000]), (5, 100, [20000]),
])
def test_timed_scheduler_submissions_and_firings(tmp_path, monkeypatch, step_ms, window_ms,
                                                batch_sizes_per_frame):
    captures, submissions = [], []

    class RecordingRaycaster:
        device = SimpleNamespace(name='CPU test double')

        def __init__(self, *args):
            self.reset()

        def reset(self):
            self.pending = 0

        def capture(self, data, angles, start, count):
            captures.append((start, count, data.stamp_ns))
            self.pending += count

        def trace(self):
            count = self.pending
            self.pending = 0
            submissions.append(count)
            return np.ones((count, 3), np.float32), np.arange(count), np.ones(count, np.float32)

    # Replacing the module also allows this scheduler test to run without Warp installed.
    monkeypatch.setitem(sys.modules, 'go2_mujoco_sim.optimized_lidar',
                        SimpleNamespace(OptimizedRaycaster=RecordingRaycaster))
    pattern = tmp_path / 'angles.npy'
    np.save(pattern, np.zeros((20000, 2), np.float32))
    dt = step_ms * 1_000_000
    scanner = Mid360(None, pattern, 200_000, 10, .1, 10, step_ns=dt,
                     backend='gpu_optimized', lidar_batch_ms=window_ms)
    frame_ends, firing_times, pose_times = [], [], []
    data = SimpleNamespace()
    for stamp in range(dt, 1_000_000_001, dt):
        data.stamp_ns = stamp
        frame = scanner.timed_scan(data, stamp)
        if frame is not None:
            assert len(frame.xyz) == 20_000
            frame_ends.append(stamp)
            firing_times.append(frame.stamp_ns + frame.offset_ns.astype(np.int64))
            pose_times.append(frame.pose_stamp_ns)

    per_step = 200 * step_ms
    assert captures == [(start, per_step, (step + 1) * dt)
                        for step, start in enumerate(range(0, 200_000, per_step))]
    assert submissions == batch_sizes_per_frame * 10
    assert frame_ends == list(range(100_000_000, 1_000_000_001, 100_000_000))
    firings = np.arange(1, 200_001, dtype=np.int64) * 5000
    np.testing.assert_array_equal(np.concatenate(firing_times), firings)
    np.testing.assert_array_equal(np.concatenate(pose_times), ((firings - 1) // dt + 1) * dt)


def set_pose(model, data, step):
    phase = step * .24
    yaw = .08 * np.sin(phase)
    data.mocap_pos[model.body('scanner').mocapid[0]] = [.12 * np.sin(phase), .03, 0]
    data.mocap_quat[model.body('scanner').mocapid[0]] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    data.mocap_pos[model.body('target').mocapid[0]] = [2 + .3 * np.sin(phase), .3 * np.cos(phase), 0]
    data.qpos[0] = .24 * np.sin(phase)
    mujoco.mj_forward(model, data)


def assert_same_frame(expected, actual):
    assert expected.stamp_ns == actual.stamp_ns
    for field in ('offset_ns', 'line', 'tag', 'pose_stamp_ns', 'reflectivity'):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
    np.testing.assert_allclose(actual.xyz, expected.xyz, rtol=0, atol=3e-6)


@REQUIRE_CUDA
@pytest.mark.parametrize(('step_ns', 'window_ms'), [
    (4_000_000, 4), (4_000_000, 20), (4_000_000, 40), (4_000_000, 50), (4_000_000, 100),
    (5_000_000, 4), (5_000_000, 20), (5_000_000, 40), (5_000_000, 37), (5_000_000, 50), (5_000_000, 100),
])
def test_windows_preserve_moving_welded_target_and_articulated_occlusion(scene, step_ns, window_ms):
    model, data, pattern = scene
    optimized = Mid360(model, pattern, 2220, 20, .1, 10, .02, 89, step_ns=step_ns,
                       backend='gpu_optimized', lidar_batch_ms=window_ms)
    legacy = Mid360(model, pattern, 2220, 20, .1, 10, .02, 89, step_ns=step_ns, backend='gpu')
    for step in range(1, 200_000_000 // step_ns + 1):
        stamp = step * step_ns
        set_pose(model, data, step)
        reference = legacy.timed_scan(data, stamp)
        frame = optimized.timed_scan(data, stamp)
        assert (frame is None) == (reference is None)
        if frame is not None:
            assert_same_frame(reference, frame)
            assert 10 < len(frame.xyz) < 111
            assert np.any(frame.xyz[:, 0] < 3) and np.any(frame.xyz[:, 0] > 4)
            times = frame.stamp_ns + frame.offset_ns.astype(np.int64)
            np.testing.assert_array_equal(frame.pose_stamp_ns, ((times - 1) // step_ns + 1) * step_ns)


@REQUIRE_CUDA
def test_snapshot_preserves_queued_timed_scan_and_reset_discards_partial_batch(scene):
    model, data, pattern = scene
    optimized = Mid360(model, pattern, 2220, 20, .1, 10, .01, 132,
                       backend='gpu_optimized', lidar_batch_ms=100)
    legacy = Mid360(model, pattern, 2220, 20, .1, 10, .01, 132, backend='gpu')
    # A split at 52 ms both completes the first scan and starts the second scan.
    for steps in (13, 25):
        for step in range(1, steps + 1):
            set_pose(model, data, step)
            stamp = step * 4_000_000
            frame = optimized.timed_scan(data, stamp)
            reference = legacy.timed_scan(data, stamp)
            if reference is not None:
                assert_same_frame(reference, frame)
            if step == 5:
                np.testing.assert_allclose(optimized.scan(data), legacy.scan(data), rtol=0, atol=3e-6)
        optimized.reset()
        legacy.reset()
        set_pose(model, data, 0)
        np.testing.assert_allclose(optimized.scan(data), legacy.scan(data), rtol=0, atol=3e-6)


@REQUIRE_CUDA
def test_all_misses_and_first_firing_after_reset(scene):
    model, data, pattern = scene
    scanner = Mid360(model, pattern, 2220, 20, .1, 10, backend='gpu_optimized', lidar_batch_ms=100)
    scanner.angles = np.array([[0, np.pi / 2]])
    set_pose(model, data, 1)
    for step in range(1, 14):
        empty = scanner.timed_scan(data, step * 4_000_000)
    assert empty.xyz.shape == (0, 3)
    assert not len(empty.offset_ns) and empty.stamp_ns == 450_451
    scanner.reset()
    scanner.angles = np.array([[0, np.pi / 2], [.35, 0]])
    for step in range(1, 14):
        frame = scanner.timed_scan(data, step * 4_000_000)
    assert frame.stamp_ns == 900_901 and frame.offset_ns[0] == 0
    np.testing.assert_array_equal(frame.line[:3], [1, 3, 1])


@REQUIRE_CUDA
def test_sparse_firings_flush_on_simulation_time_between_emissions(scene, monkeypatch):
    from go2_mujoco_sim.optimized_lidar import OptimizedRaycaster

    model, data, pattern = scene
    set_pose(model, data, 0)
    scanner = Mid360(model, pattern, 10, 2, .1, 10, backend='gpu_optimized', lidar_batch_ms=20)
    traced_at = []
    original_trace = OptimizedRaycaster.trace

    def record_trace(caster):
        traced_at.append(stamp)
        return original_trace(caster)

    monkeypatch.setattr(OptimizedRaycaster, 'trace', record_trace)
    for step in range(1, 126):
        stamp = step * 4_000_000
        frame = scanner.timed_scan(data, stamp)
    assert frame is not None
    # Each 100 ms gap contains a firing; the final firing also closes the frame.
    assert len(traced_at) == 5 and traced_at[-1] == 500_000_000
    for firing, launch in zip(range(100_000_000, 500_000_000, 100_000_000), traced_at):
        assert firing <= launch <= firing + 20_000_000


@REQUIRE_CUDA
@pytest.mark.parametrize(('world', 'controller'), [('factory', 'default'), ('building', 'terrain'), ('flat', 'default')])
def test_real_go2_moving_yaw_and_legs_preserve_returns(world, controller):
    from go2_mujoco_sim.core import Simulation

    root = Path(__file__).resolve().parents[1]
    assets = Path(os.environ.get('GO2_MUJOCO_ASSETS', root / '.assets'))
    if controller == 'terrain' and not (assets / 'go2_rl_lab/policy.onnx').is_file():
        pytest.skip('optional terrain weights are not installed')
    scene_path = root / f'src/go2_mujoco_description/worlds/{world}.xml'
    options = dict(scan_hz=20, controller=controller)
    optimized = Simulation(assets, scene_path, (.19, 0, .12), (0, 0, 0),
                           lidar_backend='gpu_optimized', lidar_batch_ms=100, **options)
    legacy = Simulation(assets, scene_path, (.19, 0, .12), (0, 0, 0), lidar_backend='gpu', **options)
    dt = optimized.step_ns
    home = optimized.data.qpos.copy()
    for step in range(1, 100_000_000 // dt + 1):
        yaw = .008 * step
        qpos = home.copy()
        qpos[:2] += (.002 * step, -.001 * step)
        qpos[3:7] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        qpos[7:] += .1 * np.sin(step * .22 + np.arange(12))
        for sim in (optimized, legacy):
            sim.data.qpos[:] = qpos
            mujoco.mj_forward(sim.model, sim.data)
        frame = optimized.timed_scan(step * dt)
        expected = legacy.timed_scan(step * dt)
        assert (frame is None) == (expected is None)
        if frame is not None:
            assert len(frame.xyz) > 1000
            assert_same_frame(expected, frame)
