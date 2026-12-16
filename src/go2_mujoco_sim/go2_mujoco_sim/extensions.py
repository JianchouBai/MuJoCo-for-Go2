"""Sample user-supplied sensors at named MuJoCo sites after a physics step."""

from dataclasses import dataclass

from .ros_interface import NANOSECONDS_PER_SECOND, STEP_NS, validate_step_ns


@dataclass(frozen=True)
class SiteSample:
    """World position in metres and row-major rotation from site to world."""
    site: str
    stamp_ns: int
    position: tuple
    rotation: tuple


class SiteSensors:
    def __init__(self, model, step_ns=STEP_NS):
        self._model = model
        self.step_ns = validate_step_ns(step_ns)
        self._sensors = ()

    def register(self, site, hz, callback, *, on_reset=None, phase_ns=0):
        """Sample on the first physical step at or after each phase-shifted deadline."""
        max_hz = NANOSECONDS_PER_SECOND // self.step_ns
        if type(hz) is not int or not 1 <= hz <= max_hz:
            raise ValueError(f'sensor frequency must be an integer from 1 to {max_hz} Hz')
        if type(phase_ns) is not int or not 0 <= phase_ns * hz < NANOSECONDS_PER_SECOND:
            raise ValueError('phase_ns must be a nonnegative integer smaller than the period')
        if not callable(callback) or (on_reset is not None and not callable(on_reset)):
            raise TypeError('sensor and reset callbacks must be callable')
        site_id = self._model.site(site).id
        self._sensors += ((site, site_id, hz, callback, on_reset, phase_ns),)

    def sample(self, data, steps):
        stamp = steps * self.step_ns
        for name, site_id, hz, callback, _, phase in self._sensors:
            elapsed = stamp - phase
            if elapsed * hz // NANOSECONDS_PER_SECOND != (elapsed - self.step_ns) * hz // NANOSECONDS_PER_SECOND:
                callback(SiteSample(name, stamp, tuple(data.site_xpos[site_id]), tuple(data.site_xmat[site_id])))

    def reset(self):
        for _, _, _, _, on_reset, _ in self._sensors:
            if on_reset is not None:
                on_reset()
