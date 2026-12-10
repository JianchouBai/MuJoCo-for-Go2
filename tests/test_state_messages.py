from types import SimpleNamespace

import numpy as np
import pytest

from go2_mujoco_sim.state_messages import (
    ImuMeasurementModel, joint_state_message, mount_transforms, odometry_message, truth_transform,
)


def xyz(vector):
    return [vector.x, vector.y, vector.z]


def test_imu_has_native_si_units_stamp_chip_frame_and_unknown_orientation():
    model = ImuMeasurementModel(frame='imu_link', accel_unit='mps2')
    msg = model.message(1_015_000_000, [1, -2, 3], [0, 0, 9.80665])

    assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (1, 15_000_000)
    assert msg.header.frame_id == 'imu_link'
    assert msg.orientation_covariance[0] == -1.0
    assert xyz(msg.angular_velocity) == [1, -2, 3]
    assert xyz(msg.linear_acceleration) == [0, 0, 9.80665]


def test_bias_and_noise_stay_in_si_before_conversion_and_reset_replays_noise():
    config = dict(frame='imu_link', gyro_bias=[1, 2, 3], accel_bias=[4, 5, 6],
                  gyro_noise_std=[0.1, 0.2, 0.3], accel_noise_std=[0.4, 0.5, 0.6], seed=83)
    si = ImuMeasurementModel(accel_unit='mps2', **config)
    g = ImuMeasurementModel(accel_unit='g', **config)

    def sample(model):
        return model.message(5_000_000, [0, 0, 0], [0, 0, 9.80665])

    baseline = ImuMeasurementModel(frame='imu_link', accel_unit='g',
                                 gyro_bias=[1, 2, 3], accel_bias=[4, 5, 6])
    assert xyz(sample(baseline).angular_velocity) == [1, 2, 3]
    np.testing.assert_allclose(xyz(sample(baseline).linear_acceleration),
                               np.array([4, 5, 6 + 9.80665]) / 9.80665)
    si_msg, g_msg = sample(si), sample(g)
    assert xyz(si_msg.angular_velocity) == xyz(g_msg.angular_velocity)
    np.testing.assert_allclose(xyz(si_msg.linear_acceleration),
                               np.array(xyz(g_msg.linear_acceleration)) * 9.80665)
    np.testing.assert_allclose(np.array(g_msg.angular_velocity_covariance).reshape(3, 3),
                               np.diag(np.square(config['gyro_noise_std'])))
    np.testing.assert_allclose(np.array(g_msg.linear_acceleration_covariance).reshape(3, 3),
                               np.diag(np.square(np.array(config['accel_noise_std']) / 9.80665)))
    assert xyz(sample(si).angular_velocity) != xyz(si_msg.angular_velocity)
    si.reset()
    assert sample(si) == si_msg


@pytest.mark.parametrize('config', [
    {'accel_unit': 'mg'}, {'gyro_noise_std': [-1, 0, 0]}, {'gyro_bias': [1, 2]},
    {'accel_bias': [1, 2, float('nan')]},
])
def test_imu_rejects_invalid_sensor_configuration(config):
    with pytest.raises(ValueError):
        ImuMeasurementModel(frame='imu_link', **config)


def test_odometry_reports_origin_pose_and_twist_in_child_axes_and_truth_tf_is_independent():
    half = np.sqrt(0.5)
    data = SimpleNamespace(qpos=np.array([2, 3, 4, half, 0, 0, half]),
                           qvel=np.array([2, 0, 0, 1, 2, 3]),
                           body=lambda name: SimpleNamespace(xmat=np.array([0, -1, 0, 1, 0, 0, 0, 0, 1])))
    msg = odometry_message(20_000_000, data)
    assert msg.header.frame_id == 'ground_truth/odom' and msg.child_frame_id == 'base_link'
    assert msg.header.stamp.nanosec == 20_000_000
    assert xyz(msg.pose.pose.position) == [2, 3, 4]
    assert msg.pose.pose.orientation.z == half and msg.pose.pose.orientation.w == half
    np.testing.assert_allclose(xyz(msg.twist.twist.linear), [0, -2, 0], atol=1e-14)
    assert xyz(msg.twist.twist.angular) == [1, 2, 3]
    tf = truth_transform(msg)
    assert tf.header == msg.header and tf.child_frame_id == 'ground_truth/base_link'
    assert xyz(tf.transform.translation) == [2, 3, 4]
    assert tf.transform.rotation == msg.pose.pose.orientation


def test_joint_state_uses_model_order_values_and_joint_actuator_efforts():
    names = [f'{leg}_{joint}_joint' for leg in ('FL', 'FR', 'RL', 'RR')
             for joint in ('hip', 'thigh', 'calf')]
    data = SimpleNamespace(qpos=np.arange(19), qvel=np.arange(18), qfrc_actuator=np.arange(18) + 20)
    msg = joint_state_message(80_000_000, names, data)
    assert msg.header.stamp.nanosec == 80_000_000
    assert msg.name == names
    assert list(msg.position) == list(range(7, 19))
    assert list(msg.velocity) == list(range(6, 18))
    assert list(msg.effort) == list(range(26, 38))


def test_static_tf_reads_both_compiled_site_poses_and_rejects_mismatched_alias():
    pytest.importorskip('mujoco')
    half = np.sqrt(0.5)
    sites = SimpleNamespace(site=lambda name: {
        'lidar': SimpleNamespace(pos=[3., 4., 5.], quat=[half, 0., 0., half]),
        'mid360_imu': SimpleNamespace(pos=[3., 4.2, 5.], quat=[half, 0., 0., half]),
    }[name])
    base, imu = mount_transforms(sites, 'imu_link')
    assert (base.header.frame_id, base.child_frame_id) == ('base_link', 'livox_frame')
    assert (imu.header.frame_id, imu.child_frame_id) == ('livox_frame', 'imu_link')
    np.testing.assert_allclose(xyz(imu.transform.translation), [.2, 0, 0], atol=1e-14)
    assert imu.transform.rotation.w == pytest.approx(1.)
    with pytest.raises(ValueError, match='livox_frame'):
        mount_transforms(sites, 'livox_frame')
    coincident = SimpleNamespace(site=lambda name: sites.site('lidar'))
    assert len(mount_transforms(coincident, 'livox_frame')) == 1


@pytest.mark.parametrize('mode', ['timed', 'snapshot'])
def test_sensor_dispatch_counts_post_step_samples_and_keeps_snapshot_format(mode):
    from go2_mujoco_sim.node import SimulationNode
    from go2_mujoco_sim.ros_interface import SimulationTimeline

    timed, snapshot, clouds, imus, joints, odoms = [], [], [], [], [], []
    def timed_scan(stamp_ns):
        timed.append(stamp_ns)
        if stamp_ns % 100_000_000 == 0:
            size = 0 if stamp_ns == 200_000_000 else 1
            return SimpleNamespace(stamp_ns=stamp_ns, xyz=np.zeros((size, 3)))

    data = SimpleNamespace(qpos=np.r_[0., 0., 0., 1., np.zeros(15)], qvel=np.zeros(18),
                           qfrc_actuator=np.zeros(18), body=lambda name: SimpleNamespace(xmat=np.eye(3)))
    sim = SimpleNamespace(data=data, timed_scan=timed_scan, scan=lambda: snapshot.append(True),
                          imu_sample=lambda ns: (ns, [0., 0., 0.], [0., 0., 9.81]) if ns % 20_000_000 == 0 else None)
    stub = SimpleNamespace(_sensor_mode=mode, _simulation=sim, _publish_timed_cloud=clouds.append,
                           _publish_cloud=lambda ns, points: clouds.append(ns),
                           _imu_model=ImuMeasurementModel('imu_link'), _joint_names=['joint'] * 12,
                           _imu_publisher=SimpleNamespace(publish=imus.append),
                           _joint_publisher=SimpleNamespace(publish=joints.append),
                           _odom_publisher=SimpleNamespace(publish=odoms.append), _truth_broadcaster=None)
    timeline = SimulationTimeline(scan_hz=10)
    for _ in range(75):
        SimulationNode._publish_sensors(stub, timeline.advance())
    if mode == 'timed':
        assert timed == list(range(4_000_000, 300_000_001, 4_000_000))
        assert [frame.stamp_ns for frame in clouds] == [100_000_000, 300_000_000] and not snapshot
    else:
        assert not timed and len(snapshot) == 3 and clouds == [100_000_000, 200_000_000, 300_000_000]
    for stream in (imus, joints, odoms):
        assert [msg.header.stamp.nanosec for msg in stream] == list(range(20_000_000, 300_000_001, 20_000_000))


@pytest.mark.parametrize('filename', ['only_robot.launch.py', 'only_robot_withstair.launch.py'])
def test_sensor_launch_overrides_preserve_parameter_file_when_omitted(tmp_path, monkeypatch, filename):
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path
    from launch import LaunchContext

    path = Path(__file__).resolve().parents[1] / 'src/go2_mujoco_sim/launch' / filename
    spec = spec_from_file_location('sensor_launch', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path))
    context = LaunchContext()
    assert module.sensor_overrides(context) == {}
    context.launch_configurations.update(sensor_mode='snapshot', scan_hz='20', lidar_backend='cpu',
                                         imu_accel_unit='g', publish_ground_truth_tf='false',
                                         publish_sensor_tf='false', gui_fps='45', gui_shadows='true',
                                         collision_profile='sparse')
    params = module.sensor_overrides(context)
    assert {k: value.evaluate(context) for k, value in params.items()} == {
        'sensor_mode': 'snapshot', 'scan_hz': 20, 'lidar_backend': 'cpu', 'imu_accel_unit': 'g',
        'publish_ground_truth_tf': False, 'publish_sensor_tf': False, 'gui_fps': 45, 'gui_shadows': True,
        'collision_profile': 'sparse',
    }
    context.launch_configurations['gui_shadows'] = 'false'
    assert module.sensor_overrides(context)['gui_shadows'].evaluate(context) is False


def test_lidar_and_imu_noise_streams_are_independent_and_repeatable():
    from go2_mujoco_sim.node import sensor_noise_seeds

    def sample(seed):
        lidar_seed, imu_seed = sensor_noise_seeds(seed)
        lidar_draws = np.random.default_rng(lidar_seed).normal(size=6)
        imu = ImuMeasurementModel('imu_link', gyro_noise_std=[1.] * 3,
                                  accel_noise_std=[1.] * 3, seed=imu_seed)
        msg = imu.message(5_000_000, [0.] * 3, [0.] * 3)
        return np.array([lidar_draws, xyz(msg.angular_velocity) + xyz(msg.linear_acceleration)])

    first = sample(123)
    np.testing.assert_array_equal(first, sample(123))
    assert not np.array_equal(first[0], first[1])
    assert np.all(first != sample(124))


@pytest.mark.parametrize('sensor_tf', [False, True])
@pytest.mark.parametrize('truth_tf', [False, True])
def test_transform_ownership_switches_are_independent(monkeypatch, sensor_tf, truth_tf):
    from unittest.mock import Mock
    from go2_mujoco_sim import node

    static, dynamic = Mock(), Mock()
    mounts = [object(), object()]
    model, sim = object(), SimpleNamespace()
    monkeypatch.setattr(node, 'StaticTransformBroadcaster', static)
    monkeypatch.setattr(node, 'TransformBroadcaster', dynamic)
    monkeypatch.setattr(node, 'mount_transforms', Mock(return_value=mounts))
    node.SimulationNode._configure_transforms(sim, model, {
        'imu_frame': 'imu_link', 'publish_sensor_tf': sensor_tf, 'publish_ground_truth_tf': truth_tf,
    })
    node.mount_transforms.assert_called_once_with(model, 'imu_link')
    if sensor_tf:
        static.assert_called_once_with(sim)
        static.return_value.sendTransform.assert_called_once_with(mounts)
    else:
        static.assert_not_called()
    if truth_tf:
        dynamic.assert_called_once_with(sim)
        assert sim._truth_broadcaster is dynamic.return_value
    else:
        dynamic.assert_not_called()
        assert sim._truth_broadcaster is None
