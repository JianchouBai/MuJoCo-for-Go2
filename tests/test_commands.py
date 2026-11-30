"""Command selection at the simulation/policy boundary, using simulated nanoseconds."""

from math import cos, radians, sin

from geometry_msgs.msg import Twist, Vector3
import pytest

from go2_mujoco_sim.commands import CommandControl


ZERO = (0.0, 0.0, 0.0)
UPRIGHT = (1.0, 0.0, 0.0, 0.0)


def commands(demo=False, limits=(1.0, 0.6, 1.0), timeout=0.5):
    return CommandControl(limits, timeout, demo)


def twist(x, y, w):
    return Twist(linear=Vector3(x=x, y=y), angular=Vector3(z=w))


def test_signed_axes_clamp_and_expire_at_deadline():
    control = commands(limits=(0.7, 0.4, 0.9))
    assert control.select(0, 0.28, UPRIGHT) == ZERO
    for sign in (1, -1):
        control.receive(twist(3.0*sign, -4.0*sign, 2.0*sign), 10_000_000)
        assert control.select(509_999_999, 0.28, UPRIGHT) == (0.7*sign, -0.4*sign, 0.9*sign)
        assert control.select(510_000_000, 0.28, UPRIGHT) == ZERO


@pytest.mark.parametrize('axis,field,value', [
    ('linear', 'y', float('nan')), ('angular', 'z', float('-inf')),
    ('angular', 'x', float('inf')),
])
def test_nonfinite_cancels_last_good_command(axis, field, value):
    control = commands()
    control.receive(twist(0.4, 0.3, -0.2), 0)
    invalid = twist(0.3, 0.1, 0.5)
    setattr(getattr(invalid, axis), field, value)
    control.receive(invalid, 1)
    assert control.select(2, 0.28, UPRIGHT) == ZERO


def test_demo_stops_on_first_external_input_or_at_five_seconds():
    control = commands(demo=True)
    assert control.select(0, 0.28, UPRIGHT) == (0.5, 0.0, 0.0)
    assert control.select(5_000_000_000, 0.28, UPRIGHT) == ZERO
    control.reset()
    control.receive(twist(0.0, 0.3, 0.0), 0)
    assert control.select(5, 0.28, UPRIGHT) == (0.0, 0.3, 0.0)
    assert control.select(600_000_000, 0.28, UPRIGHT) == ZERO


def test_interruption_clears_command_and_disables_demo():
    control = commands(demo=True)
    control.receive(twist(0.5, 0.1, 0.0), 0)
    control.clear()
    assert control.select(10, 0.28, UPRIGHT) == ZERO
    control.receive(twist(0.0, -0.1, 0.0), 12)
    assert control.select(13, 0.28, UPRIGHT) == (0.0, -0.1, 0.0)


@pytest.mark.parametrize('height,roll,expected_fall', [
    (0.15, 0, False), (0.149, 0, True), (0.28, 59, False),
    (0.28, -61, True), (0.28, 179, True),
])
def test_tilt_with_yaw_and_height_latch_until_reset(height, roll, expected_fall):
    # Quaternion for world yaw of 100 degrees followed by local roll.
    cy, sy = cos(radians(50)), sin(radians(50))
    cr, sr = cos(radians(roll/2)), sin(radians(roll/2))
    orientation = (cy*cr, cy*sr, sy*sr, sy*cr)
    control = commands()
    active = twist(0.0, 0.4, 0.0)
    control.receive(active, 0)
    expected = ZERO if expected_fall else (0.0, 0.4, 0.0)
    assert control.select(1, height, orientation) == expected
    assert control.fallen == expected_fall
    control.clear()
    control.receive(active, 2)
    assert control.select(3, 0.28, UPRIGHT) == expected
    control.reset()
    assert control.select(0, 0.28, UPRIGHT) == ZERO
    control.receive(active, 1)
    assert control.select(2, 0.28, UPRIGHT) == (0.0, 0.4, 0.0)


@pytest.mark.parametrize('limits,timeout', [
    ((-1.0, 0.4, 0.5), 0.5), ((1.0, float('nan'), 1.0), 0.5),
    ((1e39, 0.6, 1.0), 0.5), ((1.0, 0.6, 1.0), 1e300),
    ((1.0, 0.6, 1.0), 1e11), ((1.0, 0.6, 1.0), 0.0), ((1.0, 0.6, 1.0), float('inf')),
])
def test_unusable_limits_or_timeout_rejected(limits, timeout):
    with pytest.raises(ValueError):
        commands(limits=limits, timeout=timeout)


def test_pause_reset_and_resume_require_a_new_command():
    from contextlib import nullcontext
    from types import SimpleNamespace
    from go2_mujoco_sim.node import SimulationNode
    from go2_mujoco_sim.ros_interface import SimulationTimeline

    timeline = SimulationTimeline(10)
    timeline.advance()
    control = commands(demo=True)
    pending = []
    display_states = []

    class QueueHandle(nullcontext):
        def take_message(self, msg_type, raw):
            assert msg_type is Twist and raw is False
            return (pending.pop(0), {}) if pending else None

    class Simulator(SimpleNamespace):
        _drain_command_queue = SimulationNode._drain_command_queue

    simulator = Simulator(
        _timeline=timeline, _commands=control,
        _command_subscription=SimpleNamespace(handle=QueueHandle(), msg_type=Twist, raw=False),
        _publish_clock=lambda _: None,
        _simulation=SimpleNamespace(reset=lambda: None, data=object()),
        _viewer=SimpleNamespace(snapshots=SimpleNamespace(publish=display_states.append)),
        _imu_model=SimpleNamespace(reset=lambda: None),
    )
    request, response = None, SimpleNamespace()
    SimulationNode._receive_command(simulator, twist(0.2, 0.0, 0.0))
    SimulationNode._pause(simulator, request, response)
    SimulationNode._receive_command(simulator, twist(0.8, 0.0, 0.0))
    assert control.select(4_000_000, 0.28, UPRIGHT) == ZERO
    pending.extend([twist(0.8, 0.0, 0.0)] * 10)
    SimulationNode._reset(simulator, request, response)
    assert not pending
    assert display_states == [simulator._simulation.data]
    pending.append(twist(0.2, 0.0, 0.0))
    SimulationNode._resume(simulator, request, response)
    assert not pending
    assert control.select(0, 0.28, UPRIGHT) == ZERO
    SimulationNode._receive_command(simulator, twist(0.0, 0.2, 0.0))
    assert control.select(0, 0.28, UPRIGHT) == (0.0, 0.2, 0.0)
