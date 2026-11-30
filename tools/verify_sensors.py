#!/usr/bin/env python3
"""Check the timed Livox ROS interfaces live or in a rosbag2 recording."""
import argparse
from collections import defaultdict
import json
import struct
import time

import numpy as np
import rclpy
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy)
from rclpy.serialization import deserialize_message
from livox_ros_driver2.msg import CustomMsg
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState, PointCloud2, PointField
from tf2_msgs.msg import TFMessage

TYPES = {'/livox/points': PointCloud2, '/livox/lidar': CustomMsg, '/livox/imu': Imu,
         '/joint_states': JointState, '/ground_truth/odom': Odometry,
         '/clock': Clock, '/tf_static': TFMessage}
LAYOUT = np.dtype([('x','<f4'), ('y','<f4'), ('z','<f4'), ('t','<u4'),
                   ('intensity','<f4'), ('tag','u1'), ('line','u1')])
FIELDS = [(name, LAYOUT.fields[name][1], typ, 1)
          for name, typ in zip(LAYOUT.names, [PointField.FLOAT32]*3 +
                               [PointField.UINT32, PointField.FLOAT32, PointField.UINT8, PointField.UINT8])]


def ns(t):
    return t.sec * 1_000_000_000 + t.nanosec


CUSTOM_POINT = np.dtype([('t','<u4'), ('x','<f4'), ('y','<f4'), ('z','<f4'),
                         ('intensity','u1'), ('tag','u1'), ('line','u1')])


def parse_custom(data):
    """Read a typed ROS CDR1 CustomMsg without allocating one Python object per hit."""
    if len(data) < 16 or data[:2] != b'\x00\x01':
        raise ValueError('expected little-endian CDR1 CustomMsg')
    sec, nano, name_size = struct.unpack_from('<iII', data, 4)
    end = 16 + name_size
    if not name_size or end > len(data) or data[end-1] != 0:
        raise ValueError('invalid frame_id length')
    frame = data[16:end-1].decode('utf8')
    # Alignment is relative to the end of the four-byte encapsulation header.
    metadata = 4 + ((end - 4 + 7) // 8) * 8
    if metadata + 20 > len(data):
        raise ValueError('invalid CustomMsg metadata length')
    timebase, declared, count = struct.unpack_from('<QI4xI', data, metadata)
    first = metadata + 20
    size = (count - 1)*20 + CUSTOM_POINT.itemsize if count else 0
    # Fast DDS can pad the final record to a four-byte boundary when taking it
    # through DDS or rosbag2. rclpy.serialize_message omits that transport byte.
    trailing = len(data) - first - size
    if count != declared or (trailing != 0 and not (count > 0 and trailing == 1)):
        raise ValueError('invalid CustomPoint sequence length')
    points = np.ndarray((count,), dtype=CUSTOM_POINT, buffer=data, offset=first, strides=(20,))
    return sec*1_000_000_000 + nano, frame, timebase, points


class Evidence:
    def __init__(self, hz, unit, minimum_frames, imu_frame, truth_tf, sensor_tf):
        self.hz, self.unit, self.minimum_frames = hz, unit, minimum_frames
        self.imu_frame, self.truth_tf, self.sensor_tf = imu_frame, truth_tf, sensor_tf
        self.stamps = defaultdict(list)
        self.frames = defaultdict(dict)
        self.matches, self.counts, self.spans, self.acceleration = [], [], [], []
        self.transforms = set()
        self.dynamic = set()
        self.static_values = {}

    def accept(self, topic, msg):
        if topic == '/tf':
            self.dynamic.update((x.header.frame_id, x.child_frame_id) for x in msg.transforms)
            return
        if topic == '/tf_static':
            for item in msg.transforms:
                edge = item.header.frame_id, item.child_frame_id
                t, q = item.transform.translation, item.transform.rotation
                values = (t.x,t.y,t.z,q.x,q.y,q.z,q.w)
                assert edge not in self.static_values or self.static_values[edge] == values
                self.static_values[edge] = values
                self.transforms.add(edge)
            return
        if topic == '/livox/lidar':
            stamp, frame, timebase, hits = parse_custom(msg)
            assert frame == 'livox_frame'
            msg = (timebase, hits)
        else:
            stamp = ns(msg.clock if topic == '/clock' else msg.header.stamp)
        self.stamps[topic].append(stamp)
        if topic in ('/livox/points','/livox/lidar'):
            if topic == '/livox/points':
                assert msg.header.frame_id == 'livox_frame'
            pair = self.frames[stamp]
            pair[topic] = msg
            if len(pair) == 2:
                cloud, custom = pair['/livox/points'], pair['/livox/lidar']
                self.compare(stamp, cloud, custom)
                del self.frames[stamp]
            # A subscriber can first match in the middle of a frame.
            for expired in [t for t in self.frames if t < stamp - 500_000_000]:
                del self.frames[expired]
        elif topic == '/livox/imu':
            assert msg.header.frame_id == self.imu_frame
            assert msg.orientation_covariance[0] == -1
            a, g = msg.linear_acceleration, msg.angular_velocity
            assert np.isfinite([a.x,a.y,a.z,g.x,g.y,g.z]).all()
            self.acceleration.append(np.linalg.norm([a.x,a.y,a.z]))
        elif topic == '/joint_states':
            assert len(set(msg.name)) == len(msg.velocity) == len(msg.position) == 12
        elif topic == '/ground_truth/odom':
            assert (msg.header.frame_id, msg.child_frame_id) == ('ground_truth/odom','base_link')
            assert msg.pose.pose.position.z > 0.18

    def compare(self, stamp, cloud, custom):
        timebase, hits = custom
        assert stamp == timebase
        assert cloud.width == len(hits) and cloud.width > 50
        assert cloud.height == 1 and cloud.is_dense and not cloud.is_bigendian
        assert cloud.point_step == LAYOUT.itemsize and len(cloud.data) == cloud.row_step == 22*cloud.width
        assert [(f.name, f.offset, f.datatype, f.count) for f in cloud.fields] == FIELDS
        points = np.frombuffer(cloud.data, dtype=LAYOUT)
        offsets = points['t'].astype(np.int64)
        assert offsets[0] == 0 and np.all(np.diff(offsets) > 0)
        # The stamp is the first surviving return. Misses at either edge of
        # the firing window shorten the span in this partially open scene.
        assert 4_000_000 < offsets[-1] < 1.01e9 / self.hz, offsets[-1]
        lines = np.bincount(points['line'])
        assert len(lines) == 4 and np.all(lines > 0)
        assert all(np.isfinite(points[k]).all() for k in ('x','y','z'))
        for key in LAYOUT.names:
            assert np.array_equal(points[key], hits[key]), key
        self.counts.append(len(points))
        self.spans.append(int(offsets[-1]))
        self.matches.append(stamp)

    def live_window(self):
        """A single established interval that all dynamic subscriptions have received."""
        topics = [k for k in TYPES if k != '/tf_static']
        if not self.ready():
            return None
        # Ignore discovery and one initial scan cycle, then use consecutive pairs.
        start = max(self.stamps[k][0] for k in topics) + int(1e9/self.hz)
        pairs = [stamp for stamp in self.matches if stamp >= start]
        target = max(3, self.minimum_frames)
        if len(pairs) < target:
            return None
        end = pairs[target-1]
        if min(self.stamps[k][-1] for k in topics) < end:
            return None
        return start, end

    def trim(self, start, end):
        self.acceleration = [v for v,t in zip(self.acceleration, self.stamps['/livox/imu'])
                             if start <= t <= end]
        selected = [i for i,t in enumerate(self.matches) if start <= t <= end]
        self.counts = [self.counts[i] for i in selected]
        self.spans = [self.spans[i] for i in selected]
        self.matches = [self.matches[i] for i in selected]
        for topic, stamps in self.stamps.items():
            self.stamps[topic] = [s for s in stamps if start <= s <= end]

    def ready(self):
        return (len(self.matches) >= self.minimum_frames and
                all(len(self.stamps[t]) >= 3 for t in TYPES if t != '/tf_static') and
                (not self.sensor_tf or ('base_link','livox_frame') in self.transforms) and
                (not self.truth_tf or ('ground_truth/odom','ground_truth/base_link') in self.dynamic))

    def summarize(self):
        assert self.ready(), (dict((k,len(v)) for k,v in self.stamps.items()),self.transforms)
        rates = {}
        for key, stamps in self.stamps.items():
            gaps = np.diff(stamps)
            assert np.all(gaps > 0), (key,gaps.min())
            rate = 1e9 / np.mean(gaps)
            expected = {'/clock':100,'/joint_states':50,'/ground_truth/odom':50,
                        '/livox/imu':200}.get(key,self.hz)
            # Best-effort clock samples can occasionally be lost during bag recording.
            assert 0.88*expected < rate < 1.12*expected, (key,rate)
            rates[key] = round(float(rate),2)
        assert (('ground_truth/odom','ground_truth/base_link') in self.dynamic) == self.truth_tf
        assert not any(p == 'ground_truth/odom' and c == 'base_link' for p,c in self.dynamic)
        if self.sensor_tf:
            assert np.allclose(self.static_values[('base_link','livox_frame')][:3],(0.19,0,0.12))
            if self.imu_frame != 'livox_frame':
                assert np.allclose(self.static_values[('livox_frame',self.imu_frame)][:3],(.011,.02329,-.04412))
        else:
            assert not self.transforms
        pairs = set(self.stamps['/joint_states']) & set(self.stamps['/ground_truth/odom'])
        assert len(pairs) >= len(self.stamps['/joint_states'])*0.75
        assert np.all(np.asarray(self.stamps['/livox/imu']) % 5_000_000 == 0)
        clock = np.asarray(self.stamps['/clock'])
        for key, stamps in self.stamps.items():
            if key == '/clock':
                continue
            # Allow asynchronous discovery, but each topic must share the clock
            # epoch and its entire observed window must substantially overlap.
            overlap = min(stamps[-1], clock[-1]) - max(stamps[0], clock[0])
            assert overlap > 0.75*(stamps[-1]-stamps[0]), (key,overlap)
        expected_g = 9.81 if self.unit == 'mps2' else 1.
        median = float(np.median(self.acceleration))
        assert 0.82*expected_g < median < 1.18*expected_g, median
        return dict(rates=rates, paired_scans=len(self.counts), mean_hits=round(np.mean(self.counts)),
                    last_offset_ns=[min(self.spans),max(self.spans)], median_accel_norm=median,
                    static_transforms=sorted(self.transforms))


def live(e):
    rclpy.init()
    node = rclpy.create_node('go2_sensor_acceptance')
    try:
        for topic, cls in TYPES.items():
            qos = QoSProfile(depth=300)
            if topic == '/clock':
                qos = QoSProfile(depth=300, reliability=ReliabilityPolicy.BEST_EFFORT)
            if topic == '/tf_static':
                qos = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            node.create_subscription(cls, topic, lambda msg,t=topic: e.accept(t,msg), qos,
                                     raw=topic == '/livox/lidar')
        node.create_subscription(TFMessage, '/tf', lambda msg: e.accept('/tf', msg), 10)
        deadline = time.monotonic()+45
        window = None
        while window is None and time.monotonic()<deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            window = e.live_window()
        if window is None:
            raise TimeoutError(f'no common sensor window: {[(k,len(v)) for k,v in e.stamps.items()]}')
        e.trim(*window)
        static_pubs = node.get_publishers_info_by_topic('/tf_static')
        assert len(static_pubs) == int(e.sensor_tf), [p.node_name for p in static_pubs]
        truth_pubs = node.get_publishers_info_by_topic('/tf')
        assert len(truth_pubs) == int(e.truth_tf), [p.node_name for p in truth_pubs]
        for topic in ('/livox/lidar','/livox/imu'):
            pubs = node.get_publishers_info_by_topic(topic)
            assert len(pubs) == 1 and pubs[0].qos_profile.reliability == ReliabilityPolicy.RELIABLE
    finally:
        node.destroy_node()
        rclpy.shutdown()


def read_bag(e, path):
    import rosbag2_py
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path,storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr','cdr'))
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == '/livox/lidar':
            e.accept(topic, data)
        elif topic in TYPES or topic == '/tf':
            e.accept(topic, deserialize_message(data, TYPES.get(topic, TFMessage)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bag')
    ap.add_argument('--scan-hz',type=int,default=10)
    ap.add_argument('--unit',choices=['g','mps2'],default='mps2')
    ap.add_argument('--frames',type=int,default=10)
    ap.add_argument('--imu-frame',default='imu_link')
    ap.add_argument('--truth-tf',action='store_true')
    ap.add_argument('--no-sensor-tf',action='store_true')
    args=ap.parse_args()
    e=Evidence(args.scan_hz,args.unit,args.frames,args.imu_frame,args.truth_tf,not args.no_sensor_tf)
    if args.bag:
        read_bag(e,args.bag)
    else:
        live(e)
    print(json.dumps(e.summarize(), sort_keys=True))


if __name__ == '__main__':
    main()
