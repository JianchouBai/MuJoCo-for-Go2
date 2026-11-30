"""Select body-frame velocity references on the integer simulation timeline."""

from math import isfinite

import numpy as np

from .ros_interface import NANOSECONDS_PER_SECOND


MAX_FLOAT32 = float(np.finfo(np.float32).max)
MAX_DURATION_NS = (1 << 63) - 1
STOP = (0.0, 0.0, 0.0)
DEMO_DURATION_NS = 5 * NANOSECONDS_PER_SECOND


class CommandControl:
    def __init__(self, limits, timeout_sec, demo_forward):
        if not all(0 <= limit <= MAX_FLOAT32 for limit in limits):
            raise ValueError('Velocity limits must be nonnegative and representable in float32')
        timeout_ns = timeout_sec * NANOSECONDS_PER_SECOND
        if not 1 <= timeout_ns <= MAX_DURATION_NS:
            raise ValueError('command_timeout_sec must fit a positive signed 64-bit nanosecond duration')
        self._timeout_ns = round(timeout_ns)
        self._limits = limits
        self._demo_forward = demo_forward
        self.reset()

    def clear(self):
        self._command = STOP
        self._received_ns = None
        self._demo_active = False

    def reset(self):
        self.clear()
        self.fallen = False
        self._demo_active = self._demo_forward

    def receive(self, message, stamp_ns):
        self.clear()
        linear, angular = message.linear, message.angular
        if self.fallen or not all(map(isfinite, (linear.x, linear.y, linear.z,
                                                 angular.x, angular.y, angular.z))):
            return
        self._command = tuple(max(-limit, min(limit, value)) for value, limit in
                              zip((linear.x, linear.y, angular.z), self._limits))
        self._received_ns = stamp_ns

    def select(self, stamp_ns, height, quat):
        # For a unit MuJoCo wxyz quaternion, Rzz is world up dotted with body up.
        _, x, y, _ = quat
        up_projection = 1.0 - 2.0 * (x*x + y*y)
        if height < 0.15 or up_projection < 0.5:
            self.fallen = True
        if self.fallen:
            return STOP
        if self._demo_active and stamp_ns < DEMO_DURATION_NS:
            return (min(0.5, self._limits[0]), 0.0, 0.0)
        if self._received_ns is not None and stamp_ns - self._received_ns < self._timeout_ns:
            return self._command
        return STOP
