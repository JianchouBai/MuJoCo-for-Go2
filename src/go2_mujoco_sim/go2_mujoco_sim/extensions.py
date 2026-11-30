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

    def register(self, site, hz, callback, *, on_reset=None):
        """Call callback(SiteSample) at each first physical state on or after a deadline."""
        max_hz = NANOSECONDS_PER_SECOND // self.step_ns
        if type(hz) is not int or not 1 <= hz <= max_hz:
            raise ValueError(f'sensor frequency must be an integer from 1 to {max_hz} Hz')
        if not callable(callback) or (on_reset is not None and not callable(on_reset)):
            raise TypeError('sensor and reset callbacks must be callable')
        site_id = self._model.site(site).id
        self._sensors += ((site, site_id, hz, callback, on_reset),)

    def sample(self, data, steps):
        stamp = steps * self.step_ns
        for name, site_id, hz, callback, _ in self._sensors:
            if stamp * hz // NANOSECONDS_PER_SECOND != (stamp - self.step_ns) * hz // NANOSECONDS_PER_SECOND:
                callback(SiteSample(name, stamp, tuple(data.site_xpos[site_id]), tuple(data.site_xmat[site_id])))

    def reset(self):
        for _, _, _, _, on_reset in self._sensors:
            if on_reset is not None:
                on_reset()
