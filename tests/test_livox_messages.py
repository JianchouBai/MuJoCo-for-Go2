"""Wire compatibility with the Livox ROS driver and NavTest02 converter."""

import struct
from types import SimpleNamespace

import numpy as np
import pytest
from builtin_interfaces.msg import Time
from livox_ros_driver2.msg import CustomMsg, CustomPoint
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header


@pytest.mark.parametrize('serialized', [False, True])
@pytest.mark.parametrize('count,frame', [(0, 'lidar'), (1, 'livox_frame'), (3, 'robot/lidar'), (3, '前雷达')])
def test_clouds_match_native_livox_and_packed_navtest_points(count, frame, serialized):
    from go2_mujoco_sim.livox_messages import make_clouds

    rows = [(0, 1.5, -2.0, 3.25, 255, 16, 3),
            (5000, -7.0, 1.0, 0.0, 0, 0, 0),
            (99995000, 0.5, 0.25, -0.125, 123, 17, 2)][:count]
    scan = SimpleNamespace(
        stamp_ns=12_000_000_045,
        xyz=np.asarray([r[1:4] for r in rows], dtype='f4').reshape(-1, 3),
        offset_ns=np.array([r[0] for r in rows], dtype='u4'),
        reflectivity=np.array([r[4] for r in rows], dtype='u1'),
        tag=np.array([r[5] for r in rows], dtype='u1'),
        line=np.array([r[6] for r in rows], dtype='u1'),
    )
    header = Header(stamp=Time(sec=12, nanosec=45), frame_id=frame)
    reference = CustomMsg(header=header, timebase=scan.stamp_ns, point_num=count, points=[
        CustomPoint(offset_time=t, x=x, y=y, z=z, reflectivity=i, tag=tag, line=line)
        for t, x, y, z, i, tag, line in rows
    ])

    if serialized:
        from go2_mujoco_sim.livox_messages import make_serialized_clouds
        pc2, cdr = make_serialized_clouds(scan, frame)
        assert isinstance(cdr, bytes)
    else:
        pc2, custom = make_clouds(scan, frame)
        cdr = serialize_message(custom)
    native_cdr = serialize_message(reference)
    assert cdr[:4] == native_cdr[:4] == bytes.fromhex('00 01 00 00')
    assert len(cdr) == len(native_cdr)
    # This header ends on an 8-byte boundary, and a single point has no
    # inter-point alignment. All bytes here are values, including the last line.
    if frame == 'livox_frame' and count == 1:
        assert cdr == native_cdr
    decoded = deserialize_message(cdr, CustomMsg)
    assert decoded == reference
    pc2 = deserialize_message(serialize_message(pc2), PointCloud2)
    assert pc2.header == header
    assert (pc2.height, pc2.width, pc2.point_step, pc2.row_step) == (1, count, 22, 22 * count)
    assert not pc2.is_bigendian and pc2.is_dense
    assert [(f.name, f.offset, f.datatype, f.count) for f in pc2.fields] == [
        ('x', 0, PointField.FLOAT32, 1), ('y', 4, PointField.FLOAT32, 1),
        ('z', 8, PointField.FLOAT32, 1), ('t', 12, PointField.UINT32, 1),
        ('intensity', 16, PointField.FLOAT32, 1), ('tag', 20, PointField.UINT8, 1),
        ('line', 21, PointField.UINT8, 1),
    ]
    assert bytes(pc2.data) == b''.join(
        struct.pack('<fffIfBB', x, y, z, t, i, tag, line)
        for t, x, y, z, i, tag, line in rows)
