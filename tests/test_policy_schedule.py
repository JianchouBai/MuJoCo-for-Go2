"""Keep sensor output schedules independent of a policy's MuJoCo step size."""
import mujoco
import numpy as np
import pytest

from go2_mujoco_sim.extensions import SiteSensors
from go2_mujoco_sim.lidar import Mid360
from go2_mujoco_sim.ros_interface import SimulationTimeline


@pytest.fixture
def scene(tmp_path):
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><site name="lidar"/>
    <geom group="1" type="box" pos="2 0 0" size=".1 1 1"/>
    </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pattern = tmp_path / 'straight.npy'
    np.save(pattern, np.zeros((20000, 2)))
    return model, data, pattern


@pytest.mark.parametrize('dt', [4_000_000, 5_000_000])
@pytest.mark.parametrize('hz', [10, 20])
def test_consecutive_pose_batches_and_topic_deadlines(scene, dt, hz):
    model, data, pattern = scene
    clock = SimulationTimeline(hz, step_ns=dt)
    lidar = Mid360(model, pattern, 200_000, hz, .1, 5., step_ns=dt)
    sensors = SiteSensors(model, step_ns=dt)
    site_samples = []
    sensors.register('lidar', 30, site_samples.append)
    times, clock_stamps, frame_stamps = [], [], []
    for n in range(1, 1_000_000_000 // dt + 1):
        tick = clock.advance()
        assert tick.stamp_ns == dt*n
        if tick.publish_clock:
            clock_stamps.append(tick.stamp_ns)
        sensors.sample(data, n)
        frame = lidar.timed_scan(data, tick.stamp_ns)
        assert (frame is not None) == tick.publish_cloud
        if frame is not None:
            fire = frame.stamp_ns + frame.offset_ns.astype('i8')
            np.testing.assert_array_equal(frame.pose_stamp_ns, (fire + dt - 1)//dt*dt)
            assert len(fire) == 200_000 // hz
            frame_stamps.append(tick.stamp_ns)
            times.extend(fire)
    np.testing.assert_array_equal(times, np.arange(1, 200_001) * 5000)
    assert len(clock_stamps) == 100 and len(frame_stamps) == hz and len(site_samples) == 30
    assert site_samples[0].stamp_ns == (33_333_334 + dt - 1)//dt*dt
    assert site_samples[-1].stamp_ns == clock_stamps[-1] == frame_stamps[-1] == 1_000_000_000
    lidar.reset()
    assert lidar.timed_scan(data, dt) is None
    with pytest.raises(ValueError, match='consecutive'):
        lidar.timed_scan(data, dt * 3)


def test_frequency_limit_uses_configured_physics_step(scene):
    model, _, pattern = scene
    with pytest.raises(ValueError):
        SimulationTimeline(201, step_ns=5_000_000)
    with pytest.raises(ValueError):
        Mid360(model, pattern, 201000, 201, .1, 5., step_ns=5_000_000)
    sensors = SiteSensors(model, step_ns=5_000_000)
    with pytest.raises(ValueError):
        sensors.register('lidar', 201, lambda _: None)
    for bad_step in (0, -1, .005, True):
        with pytest.raises(ValueError):
            SimulationTimeline(10, step_ns=bad_step)
