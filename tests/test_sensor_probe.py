"""Validate the acceptance probe against the generated ROS type and skewed startup."""
from pathlib import Path
import sys

import pytest
from builtin_interfaces.msg import Time
from livox_ros_driver2.msg import CustomMsg, CustomPoint
from rclpy.serialization import serialize_message
from std_msgs.msg import Header

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from verify_sensors import Evidence, parse_custom


@pytest.mark.parametrize('n,frame', [(0, 'short'), (1, 'livox_frame'), (5, '测试雷达')])
def test_raw_scan_matches_official_ros_serializer(n, frame):
    rows = [CustomPoint(x=2.25, y=-3., z=float(i), offset_time=i*5000,
                        reflectivity=i+1, tag=16, line=i % 4) for i in range(n)]
    msg = CustomMsg(header=Header(stamp=Time(sec=5, nanosec=39), frame_id=frame),
                    timebase=5_000_000_039, point_num=n, points=rows)
    encoded = serialize_message(msg)
    stamp, got_frame, timebase, points = parse_custom(encoded)
    assert (stamp, got_frame, timebase) == (5_000_000_039, frame, msg.timebase)
    assert points.tolist() == [(r.offset_time,r.x,r.y,r.z,r.reflectivity,r.tag,r.line) for r in rows]
    if rows:
        assert not points.flags.owndata
        assert parse_custom(encoded + b'\x00')[3].tolist() == points.tolist()
        with pytest.raises(ValueError, match='length'):
            parse_custom(encoded[:-1])


def fake_evidence(imu_hz):
    e = Evidence(10, 'mps2', 10, 'imu_link', False, False)
    for topic, freq in [('/livox/lidar',10),('/livox/points',10),('/clock',100),
                        ('/joint_states',50),('/ground_truth/odom',50),('/livox/imu',imu_hz)]:
        since_one_sec = list(range(1_000_000_000,3_000_000_001, int(1e9/freq)))
        e.stamps[topic] = ([5_000_000] if topic == '/livox/imu' else []) + since_one_sec
    e.matches = e.stamps['/livox/lidar'][:]
    e.counts = [100]*len(e.matches)
    e.spans = [50_000_000]*len(e.matches)
    e.acceleration = [9.81]*len(e.stamps['/livox/imu'])
    return e


def test_shared_live_window_excludes_handshake_and_waits_for_last_imu():
    e = fake_evidence(200)
    imu = e.stamps['/livox/imu']
    e.stamps['/livox/imu'] = imu[:30]
    assert e.live_window() is None
    e.stamps['/livox/imu'] = imu
    e.trim(*e.live_window())
    result = e.summarize()
    assert result['rates']['/livox/imu'] == 200
    assert result['paired_scans'] == 10


def test_sustained_imu_loss_in_shared_window_is_still_rejected():
    e = fake_evidence(100)
    e.trim(*e.live_window())
    with pytest.raises(AssertionError, match='/livox/imu'):
        e.summarize()
