"""Compare the simulator adapter with the Driver2 packed XYZRTLT wire profile."""

from pathlib import Path
import struct
import sys

import numpy as np
import pytest
from builtin_interfaces.msg import Time
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/slam'))
from funny_points import to_mid360
from funny import node_command


def source(offsets):
    rows = [struct.pack('<fffIfBB', 2.25, -1., 3.5, t, 12., 0x10, i % 4)
            for i, t in enumerate(offsets)]
    fields = [('x', 0, 7), ('y', 4, 7), ('z', 8, 7), ('t', 12, 6),
              ('intensity', 16, 7), ('tag', 20, 2), ('line', 21, 2)]
    return PointCloud2(header=Header(stamp=Time(sec=12, nanosec=987654321), frame_id='livox_frame'),
                       height=1, width=len(rows), point_step=22, row_step=len(rows)*22,
                       fields=[PointField(name=n, offset=o, datatype=d, count=1) for n,o,d in fields],
                       data=b''.join(rows), is_dense=True)


def test_driver2_layout_and_funny_per_point_time():
    offsets = [0, 65539, 0x1234567, 49_995_000]
    cloud = source(offsets)
    out = deserialize_message(serialize_message(to_mid360(cloud)), PointCloud2)
    assert out.header == cloud.header
    assert (out.point_step, out.row_step, out.width, out.height) == (26, 104, 4, 1)
    assert [(f.name, f.offset, f.datatype, f.count) for f in out.fields] == [
        ('x', 0, 7, 1), ('y', 4, 7, 1), ('z', 8, 7, 1), ('intensity', 12, 7, 1),
        ('tag', 16, 2, 1), ('line', 17, 2, 1), ('timestamp', 18, 8, 1)]
    rows = list(struct.iter_unpack('<ffffBBd', out.data))
    assert rows == [(2.25, -1., 3.5, 12., 0x10, i, float(12_987_654_321+t))
                    for i, t in enumerate(offsets)]
    # Same subtraction and scale as PreProcessing::ConvertMessageToCloud.
    times = np.array([(r[-1] - rows[0][-1])*1e-9 for r in rows], dtype='f4')
    np.testing.assert_array_equal(times, (np.array(offsets)*1e-9).astype('f4'))


def test_empty_scan_is_skipped_for_funny_min_max_check():
    assert to_mid360(source([])) is None


def test_reject_snapshot_layout():
    cloud = source([0])
    cloud.fields = cloud.fields[:3]
    with pytest.raises(ValueError, match='timed'):
        to_mid360(cloud)


@pytest.mark.parametrize('mode', ['mapping', 'localization'])
def test_native_profile_opt_in(mode):
    assert 'sensor_topic.lidar_topic:=/go2/funny/points' not in node_command(mode)
    args = node_command(mode, native_points=True)
    assert 'sensor_topic.lidar_topic:=/go2/funny/points' in args
    assert 'lidar.lidar_sensor_type:=Livox_Mid_360' in args
    assert 'lidar.lidar_point_time_scale:=1.0e-9' in args
