"""Check the F4 probe geometry, clock, units and response rejection."""
import os
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from go2_mujoco_sim.core import Simulation
from go2_mujoco_sim.probes import attach_probes, probe_transforms
from go2_mujoco_sim.environment_sensor import (
    FieldSensor, field_request, gas_readings, wind_reading, in_frame,
)


ROOT = Path(__file__).resolve().parents[1]
DESC = ROOT / 'src/go2_mujoco_description'


@pytest.fixture(scope='module')
def sim():
    return Simulation(Path(os.environ.get('GO2_MUJOCO_ASSETS', ROOT / '.assets')),
                      DESC / 'worlds/factory.xml', payload_dir=DESC / 'payload',
                      spawn_x=60., spawn_y=-20., spawn_yaw=np.pi)


def test_post_step_probes_match_sites_and_keep_phase_after_reset(sim):
    gas, wind = [], []
    attach_probes(sim, gas.append, wind.append)
    for _ in range(2):
        sim.reset()
        gas.clear()
        wind.clear()
        for step in range(163):
            sim.step((0., 0., 0.))
            if step not in (37, 162):
                continue
            assert gas[-1].header == wind[-1].header
            assert gas[-1].header.frame_id == 'ground_truth/odom'
            assert wind[-1].child_frame_id == 'wind'
            for name, pose in zip(('gas_left', 'gas_right', 'wind'), [*gas[-1].poses, wind[-1].pose.pose]):
                p = pose.position
                np.testing.assert_allclose([p.x, p.y, p.z], sim.data.site(name).xpos, atol=1e-10)
        assert [msg.header.stamp.nanosec for msg in gas] == [152_000_000, 652_000_000]
        assert len(wind) == 2
    transforms = probe_transforms(sim.model)
    assert [m.child_frame_id for m in transforms] == ['gas_left', 'gas_right', 'wind']
    assert all(m.header.frame_id == 'base_link' for m in transforms)
    assert [m.transform.translation.y for m in transforms] == pytest.approx([.25, -.25, 0])


def test_wind_uses_probe_velocity_during_turn(sim):
    wind = []
    attach_probes(sim, lambda _: None, wind.append)
    sim.reset()
    sim.data.qpos[3:7] = (1., 0., 0., 0.)
    sim.data.qvel[:6] = (1., 0., 0., 0., 0., 2.)
    mujoco.mj_forward(sim.model, sim.data)
    sim.extensions.sample(sim.data, 38)
    velocity = wind[0].twist.twist.linear
    np.testing.assert_allclose([velocity.x, velocity.y, velocity.z], [1., -2 * .144955819, 0.], atol=1e-8)
    sim.reset()


def test_imu_cannot_take_a_probe_frame(sim):
    from go2_mujoco_sim.node import SimulationNode
    with pytest.raises(ValueError, match='imu_frame'):
        SimulationNode._configure_transforms(None, sim.model, dict(
            environment_sensors=True, robot_model='assembly', imu_frame='wind'))


def test_f4_query_uses_both_actual_heights_and_single_wind_point():
    from geometry_msgs.msg import Pose
    from gaden_msgs.srv import GasPosition, WindPosition

    poses = [Pose(), Pose(), Pose()]
    for pose, y, z in zip(poses, (-20.25, -19.75, -20.), (.72, .78, .75)):
        pose.position.x, pose.position.y, pose.position.z = 60.145, y, z
    gas = field_request(GasPosition, poses[:2])
    assert list(gas.x) == pytest.approx([153.145, 153.145])
    assert list(gas.y) == [61.75, 62.25]
    assert list(gas.z) == [.72, .78]
    assert list(field_request(WindPosition, poses[2:]).y) == [62.]
    for bad_z in (-.1, 9., np.nan):
        poses[0].position.z = bad_z
        with pytest.raises(ValueError):
            field_request(GasPosition, poses[:2])


def test_gas_preserves_raw_ppm_and_rejects_partial_responses():
    from builtin_interfaces.msg import Time
    from olfaction_msgs.msg import GasSensor

    stamp = Time(sec=2, nanosec=150_000_000)
    def cell(*values):
        return SimpleNamespace(concentration=values)
    response = SimpleNamespace(gas_type=['a', 'b'], positions=[cell(.01, .02), cell(3., 0.)])
    result = gas_readings(stamp, response)
    assert [msg.header.frame_id for msg in result] == ['gas_left', 'gas_right']
    assert [msg.raw for msg in result] == pytest.approx([.03, 3.])
    assert all(msg.header.stamp == stamp and msg.raw_units == GasSensor.UNITS_PPM for msg in result)
    for invalid in ([], [cell(1., 0.)], [cell(), cell()], [cell(1., -1.), cell(0., 0.)],
                    [cell(1., 2.), cell(1., np.nan)]):
        response.positions = invalid
        with pytest.raises(ValueError):
            gas_readings(stamp, response)


def test_anemometer_uses_local_apparent_wind_and_reports_from_direction():
    from nav_msgs.msg import Odometry

    odom = Odometry()
    odom.header.stamp.sec = 5
    q = odom.pose.pose.orientation
    q.z = q.w = float(np.sqrt(.5))  # facing world +Y
    odom.twist.twist.linear.x = 1.
    response = SimpleNamespace(u=[4.], v=[4.], w=[0.])
    msg = wind_reading(odom, response)
    assert msg.header.stamp == odom.header.stamp and msg.header.frame_id == 'wind'
    assert msg.wind_speed == pytest.approx(5.)
    assert msg.wind_direction == pytest.approx(np.arctan2(4., -3.))
    response.u, response.v = [0.], [1.]
    assert wind_reading(odom, response).wind_speed == pytest.approx(0., abs=1e-9)
    for bad in ([], [1., 2.], [np.nan]):
        response.u = bad
        with pytest.raises(ValueError):
            wind_reading(odom, response)


def test_drop_response_after_clock_reset_or_next_playback_frame():
    assert in_frame(650_000_000, 650_000_000)
    assert in_frame(650_000_000, 999_999_999)
    assert not in_frame(650_000_000, 1_000_000_000)
    assert not in_frame(650_000_000, 0)
    assert not in_frame(650_000_000, 520_000_000)


def test_only_query_loaded_step_and_cancel_after_rollover():
    from unittest.mock import Mock
    from geometry_msgs.msg import PoseArray, Pose
    from gaden_msgs.srv import GasPosition

    sensor = SimpleNamespace(is_gas=True, client=Mock(srv_type=GasPosition), report=Mock(),
                             sample=PoseArray(poses=[Pose(), Pose()]), stamp_ns=650_000_000,
                             future=None, loaded_step=0)
    sensor.clear = lambda: FieldSensor.clear(sensor)
    sensor.client.call_async.return_value.done.return_value = False
    now = SimpleNamespace(nanoseconds=670_000_000)
    sensor.get_clock = lambda: SimpleNamespace(now=lambda: now)
    FieldSensor.poll(sensor)
    sensor.client.call_async.assert_not_called()
    sensor.loaded_step = 1
    FieldSensor.poll(sensor)
    sensor.client.call_async.assert_called_once()
    now.nanoseconds = 1_000_000_000
    FieldSensor.poll(sensor)
    sensor.client.remove_pending_request.assert_called_once()
    assert sensor.sample is None and sensor.future is None


@pytest.mark.parametrize('enabled,world,model,count', [
    ('true', 'factory_with_stairs', '', 2), ('false', 'factory', '', 0),
    ('true', 'factory', 'stock', 0), ('true', 'building', '', 0),
])
def test_environment_nodes_only_in_registered_factory_worlds(tmp_path, monkeypatch, enabled, world, model, count):
    from launch import LaunchContext
    from go2_mujoco_sim.environment_launch import environment_nodes
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path))
    context = LaunchContext()
    context.launch_configurations.update(environment_sensors=enabled, world=world, robot_model=model)
    assert len(environment_nodes(context)) == count


def test_factory_xml_and_stock_parameters(tmp_path, monkeypatch):
    from launch import LaunchContext
    from go2_mujoco_sim.environment_launch import environment_nodes
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path))
    context = LaunchContext()
    context.launch_configurations.update(environment_sensors='true', world=str(DESC / 'worlds/factory.xml'))
    assert len(environment_nodes(context)) == 2
    config = tmp_path / 'params.yaml'
    config.write_text('/go2_mujoco_sim:\n  ros__parameters:\n    robot_model: stock\n')
    context.launch_configurations.update(params_file=str(config))
    assert not environment_nodes(context)
    context.launch_configurations.update(robot_model='assembly')
    assert len(environment_nodes(context)) == 2
