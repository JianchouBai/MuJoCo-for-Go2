"""Serialize one timed scan to the Livox and NavTest02 ROS interfaces."""

from array import array
import struct

import numpy as np
from builtin_interfaces.msg import Time
from livox_ros_driver2.msg import CustomMsg
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

from .ros_interface import stamp_parts


_PC2_DTYPE = np.dtype([
    ('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('t', '<u4'),
    ('intensity', '<f4'), ('tag', 'u1'), ('line', 'u1'),
])
_FIELD_TYPES = {'f': PointField.FLOAT32, 'I': PointField.UINT32, 'B': PointField.UINT8}


# CDR1 aligns each CustomPoint to 4 bytes. Only inter-point padding is sent.
_CUSTOM_DTYPE = np.dtype([
    ('offset_time', '<u4'), ('xyz', '<f4', 3), ('reflectivity', 'u1'),
    ('tag', 'u1'), ('line', 'u1'), ('padding', 'u1'),
])


def make_serialized_clouds(scan, frame_id: str) -> tuple[PointCloud2, bytes]:
    """Build PC2 and little-endian CDR1 accepted by the typed CustomMsg publisher."""
    sec, nanosec = stamp_parts(int(scan.stamp_ns))
    header = Header(stamp=Time(sec=sec, nanosec=nanosec), frame_id=frame_id)
    count = len(scan.xyz)
    packed = np.empty(count, dtype=_PC2_DTYPE)
    packed['x'], packed['y'], packed['z'] = scan.xyz.T
    packed['t'] = scan.offset_ns
    packed['intensity'] = scan.reflectivity
    packed['tag'] = scan.tag
    packed['line'] = scan.line
    data = array('B')
    data.frombytes(memoryview(packed).cast('B'))
    fields = [PointField(name=name, offset=offset, datatype=_FIELD_TYPES[dtype.char], count=1)
              for name, (dtype, offset) in _PC2_DTYPE.fields.items()]
    pc2 = PointCloud2(header=header, height=1, width=count, fields=fields,
                      point_step=packed.itemsize, row_step=packed.nbytes,
                      data=data, is_bigendian=False, is_dense=True)

    # The CDR encapsulation is outside the alignment origin. Within the body,
    # Header ends with a NUL-terminated string and timebase starts on 8 bytes.
    frame = frame_id.encode('utf-8') + b'\x00'
    body = struct.pack('<iII', sec, nanosec, len(frame)) + frame
    padding = bytes(-len(body) % 8)
    # timebase, point_num, lidar_id/reserved (four zero bytes), sequence length
    prefix = b'\x00\x01\x00\x00' + body + padding + struct.pack(
        '<QI4xI', int(scan.stamp_ns), count, count)
    if not count:
        return pc2, prefix

    records = np.zeros(count, dtype=_CUSTOM_DTYPE)
    records['offset_time'] = scan.offset_ns
    records['xyz'] = scan.xyz
    records['reflectivity'] = scan.reflectivity
    records['tag'] = scan.tag
    records['line'] = scan.line
    return pc2, b''.join((prefix, memoryview(records).cast('B')[:-1]))


def make_clouds(scan, frame_id: str) -> tuple[PointCloud2, CustomMsg]:
    """Return both generated ROS messages for callers that need point objects."""
    pc2, cdr = make_serialized_clouds(scan, frame_id)
    return pc2, deserialize_message(cdr, CustomMsg)
