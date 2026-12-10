"""Integer simulation time and the XYZ point cloud wire representation."""

from dataclasses import dataclass
import time

import numpy as np


NANOSECONDS_PER_SECOND = 1_000_000_000
STEP_NS = 4_000_000
CLOCK_HZ = 100


def wall_time_ns() -> int:
    """Monotonic elapsed wall time, free of WSL's guest-clock rate adjustments."""
    if hasattr(time, 'CLOCK_MONOTONIC_RAW'):
        return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    return time.monotonic_ns()


def validate_step_ns(step_ns: int) -> int:
    if type(step_ns) is not int or step_ns <= 0:
        raise ValueError('step_ns must be a positive integer number of nanoseconds')
    return step_ns


@dataclass(frozen=True)
class Tick:
    stamp_ns: int
    publish_clock: bool
    publish_cloud: bool


class SimulationTimeline:
    """Schedule outputs on the first physics step at or after each deadline."""

    def __init__(self, scan_hz: int, step_ns: int = STEP_NS):
        self.step_ns = validate_step_ns(step_ns)
        max_hz = NANOSECONDS_PER_SECOND // self.step_ns
        if max_hz < CLOCK_HZ:
            raise ValueError(f'physics step must support the {CLOCK_HZ} Hz clock')
        if not 0 < scan_hz <= max_hz:
            raise ValueError(f'scan_hz must be between 1 and {max_hz}')
        self.scan_hz = scan_hz
        self.paused = False
        self.reset()

    def reset(self) -> None:
        self.steps = 0

    def advance(self) -> Tick | None:
        if self.paused:
            return None
        previous_ns = self.steps * self.step_ns
        self.steps += 1
        stamp_ns = self.steps * self.step_ns

        def crossed_deadline(hz: int) -> bool:
            return stamp_ns * hz // NANOSECONDS_PER_SECOND > previous_ns * hz // NANOSECONDS_PER_SECOND

        return Tick(stamp_ns, crossed_deadline(CLOCK_HZ), crossed_deadline(self.scan_hz))


def stamp_parts(stamp_ns: int) -> tuple[int, int]:
    return divmod(stamp_ns, NANOSECONDS_PER_SECOND)


def pack_xyz(points: np.ndarray) -> bytes:
    coordinates = np.asarray(points)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError('XYZ points must have shape (N, 3)')
    return np.asarray(coordinates, dtype='<f4', order='C').tobytes()
