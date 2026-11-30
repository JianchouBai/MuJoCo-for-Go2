#!/usr/bin/env python3
"""Bridge simulator timed PointCloud2 to the Livox Driver2 native MID360 layout."""

from array import array

import numpy as np
from sensor_msgs.msg import PointCloud2, PointField


# Names, wire offsets and ROS types follow Driver2 Lddc::InitPointcloud2MsgHeader.
_INPUT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("t", "<u4"),
                   ("intensity", "<f4"), ("tag", "u1"), ("line", "u1")])
_OUTPUT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"),
                    ("tag", "u1"), ("line", "u1"), ("timestamp", "<f8")])
_ROS_TYPES = {"f": PointField.FLOAT32, "d": PointField.FLOAT64,
              "I": PointField.UINT32, "B": PointField.UINT8}


def fields(dtype):
    return [PointField(name=name, offset=offset, datatype=_ROS_TYPES[field.char], count=1)
            for name, (field, offset) in dtype.fields.items()]


_TIMED_FIELDS = fields(_INPUT)
_NATIVE_FIELDS = fields(_OUTPUT)


def to_mid360(cloud):
    """Convert one unorganized timed scan; Funny's min/max scan check requires a hit."""
    if (cloud.is_bigendian or cloud.fields != _TIMED_FIELDS or cloud.height != 1
            or cloud.point_step != _INPUT.itemsize or cloud.row_step != cloud.width * cloud.point_step
            or len(cloud.data) != cloud.row_step):
        raise ValueError("expected the simulator timed 22-byte PointCloud2 layout")
    if not cloud.width:
        return None
    source = np.frombuffer(cloud.data, dtype=_INPUT)
    native = np.empty(cloud.width, dtype=_OUTPUT)
    for name in ("x", "y", "z", "intensity", "tag", "line"):
        native[name] = source[name]
    stamp = cloud.header.stamp
    start_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
    native["timestamp"] = start_ns + source["t"].astype(np.int64)
    data = array("B")
    data.frombytes(memoryview(native).cast("B"))
    return PointCloud2(header=cloud.header, height=1, width=cloud.width, is_bigendian=False,
                       fields=_NATIVE_FIELDS, point_step=_OUTPUT.itemsize, row_step=native.nbytes,
                       data=data, is_dense=cloud.is_dense)


def main():
    import rclpy
    from rclpy.executors import ExternalShutdownException

    rclpy.init()
    node = rclpy.create_node("go2_funny_mid360_bridge")
    output = node.create_publisher(PointCloud2, "/go2/funny/points", 10)

    def receive(cloud):
        try:
            native = to_mid360(cloud)
        except ValueError as error:
            node.get_logger().error(str(error), throttle_duration_sec=5.0)
            return
        if native is not None:
            output.publish(native)

    node.create_subscription(PointCloud2, "/livox/points", receive, 10)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
