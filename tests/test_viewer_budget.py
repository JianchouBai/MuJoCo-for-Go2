from contextlib import nullcontext
from collections import deque
from pathlib import Path
import sys
from threading import Event, Thread, current_thread, main_thread
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/go2_mujoco_sim'))
from go2_mujoco_sim import node, render_window


@pytest.fixture
def model():
    return mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <body name="base"><freejoint/><geom size=".1"/></body>
        <body name="target" mocap="true"><geom size=".1"/></body>
      </worldbody>
    </mujoco>
    """)


def test_physics_timer_does_not_service_the_window(monkeypatch):
    class Simulation(SimpleNamespace):
        @property
        def is_running(self):
            return self._viewer.is_running()

    window = Mock()
    monkeypatch.setattr(node, 'wall_time_ns', lambda: 5_000_000)
    sim = Simulation(_viewer=window, _next_step_ns=5_000_000, _obstacle_edits=deque(maxlen=1),
                     _timeline=node.SimulationTimeline(10), _advance_physics=Mock())
    node.SimulationNode._tick(sim)
    sim._advance_physics.assert_called_once()
    assert not window.mock_calls


def test_paused_physics_applies_latest_editor_layout_without_advancing_time():
    from go2_mujoco_sim.obstacle_geometry import Obstacle

    applied = []
    edits = deque(maxlen=1)
    sim = SimpleNamespace(_obstacle_edits=edits, _simulation=SimpleNamespace(
        set_obstacles=applied.append), _timeline=node.SimulationTimeline(10))
    sim._timeline.paused = True
    edits.append((Obstacle('box', (1., 0.)),))
    moved = (Obstacle('box', (2., 1.)),)
    edits.append(moved)
    node.SimulationNode._tick(sim)
    edits.append(())
    node.SimulationNode._tick(sim)
    node.SimulationNode._tick(sim)
    assert applied == [moved, ()]
    assert sim._timeline.steps == 0


def test_latest_snapshot_is_independent_and_reset_replaces_pre_pause_pose(model):
    live, display = mujoco.MjData(model), mujoco.MjData(model)
    states = render_window.LatestState(model)
    states.publish(live)
    live.time = 1.0
    live.qpos[0] = 2.0
    live.mocap_pos[0, 1] = 3.0
    states.publish(live)
    # Mutating the simulator after publication must not affect the pending snapshot.
    live.qpos[0] = 7.0
    assert states.apply(display)
    assert display.time == 1.0
    np.testing.assert_allclose(display.body('base').xpos, [2.0, 0.0, 0.0])
    np.testing.assert_allclose(display.body('target').xpos, [0.0, 3.0, 0.0])
    assert not states.apply(display)

    # A reset while paused must be visible without another physics step.
    mujoco.mj_resetData(model, live)
    states.publish(live)
    assert states.apply(display)
    assert display.time == 0.0
    np.testing.assert_allclose(display.body('base').xpos, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(display.body('target').xpos, [0.0, 0.0, 0.0])


def test_producer_can_publish_while_viewer_reconstructs_a_pose(model, monkeypatch):
    live, display = mujoco.MjData(model), mujoco.MjData(model)
    states = render_window.LatestState(model)
    states.publish(live)
    entered, released, published = Event(), Event(), Event()
    forward = mujoco.mj_forward

    def blocked_forward(model, data):
        entered.set()
        released.wait()
        forward(model, data)

    def publish_next():
        live.time = 0.004
        states.publish(live)
        published.set()

    monkeypatch.setattr(mujoco, 'mj_forward', blocked_forward)
    reader = Thread(target=states.apply, args=(display,))
    writer = Thread(target=publish_next)
    reader.start()
    try:
        assert entered.wait(2)
        writer.start()
        assert published.wait(2)
    finally:
        released.set()
        reader.join()
        if writer.ident is not None:
            writer.join()

    assert display.time == 0.0
    assert states.apply(display)
    assert display.time == 0.004


@pytest.mark.parametrize('fps', [10, 15, 20, 30])
def test_viewer_paces_frames_by_wall_clock_and_skips_missed_deadlines(fps, monkeypatch):
    period = 1.0 / fps
    now = [0.0]
    starts = []

    def wait(duration):
        assert duration > 0
        now[0] += duration

    def render():
        starts.append(now[0])
        if len(starts) == 2:
            now[0] += 3.25 * period

    window = render_window.SimulationWindow.__new__(render_window.SimulationWindow)
    window._frame_period_ns = round(period * 1e9)
    window._glfw = SimpleNamespace(wait_events_timeout=wait)
    window.is_running = lambda: True
    window.render = render
    monkeypatch.setattr(render_window, 'wall_time_ns', lambda: round(now[0] * 1e9), raising=False)
    window.run(lambda: len(starts) < 5)

    intervals = np.diff(starts)
    assert intervals[1] >= 3.25 * period - 1e-12
    np.testing.assert_allclose(intervals[[0, 2, 3]], period)


def test_window_wakeup_jitter_does_not_accumulate(monkeypatch):
    period_ns = 50_000_000
    now_ns = [0]
    starts = []

    def wake_late(seconds):
        now_ns[0] += round(seconds * 1e9) + 3_000_000

    window = render_window.SimulationWindow.__new__(render_window.SimulationWindow)
    window._frame_period_ns = period_ns
    window._glfw = SimpleNamespace(wait_events_timeout=wake_late)
    window.is_running = lambda: True
    window.render = lambda: starts.append(now_ns[0])
    monkeypatch.setattr(render_window, 'wall_time_ns', lambda: now_ns[0])
    window.run(lambda: len(starts) < 4)
    assert starts == [0, 53_000_000, 103_000_000, 153_000_000]


@pytest.mark.parametrize('worker_fails', [False, True], ids=['close-window', 'simulation-error'])
def test_gui_joins_simulation_worker_and_propagates_failure(monkeypatch, worker_fails):
    started, stop = Event(), Event()
    threads = []
    monkeypatch.setattr(node, 'Event', lambda: stop)
    monkeypatch.setattr(node.rclpy, 'ok', lambda: True)

    def spin_once(timeout_sec):
        threads.append(current_thread())
        started.set()
        if worker_fails:
            raise RuntimeError('simulation callback failed')
        assert stop.wait(2), 'closing the window did not stop the simulation'

    def run_window(keep_running):
        assert current_thread() is main_thread()
        assert started.wait(2)
        if not worker_fails:
            assert keep_running()
        # Returning from the GUI loop represents closing the window.

    sim = SimpleNamespace(_viewer=SimpleNamespace(run=run_window))
    outcome = pytest.raises(RuntimeError, match='simulation callback failed') if worker_fails else nullcontext()
    with outcome:
        node.SimulationNode.run(sim, SimpleNamespace(spin_once=spin_once))
    worker, = threads
    assert worker is not main_thread() and not worker.is_alive()
