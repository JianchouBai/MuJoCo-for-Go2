"""Drive the production timer and services with deterministic wall and simulation clocks."""
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from go2_mujoco_sim import node, ros_interface


def test_wall_clock_uses_raw_elapsed_time_and_supports_platforms_without_it(monkeypatch):
    clock = SimpleNamespace(CLOCK_MONOTONIC_RAW=7,
                            clock_gettime_ns=lambda clock_id: 100 + clock_id,
                            monotonic_ns=lambda: 200)
    monkeypatch.setattr(ros_interface, "time", clock)
    assert ros_interface.wall_time_ns() == 107
    del clock.CLOCK_MONOTONIC_RAW
    assert ros_interface.wall_time_ns() == 200


@pytest.fixture
def driver(monkeypatch):
    wall = SimpleNamespace(ns=0)
    monkeypatch.setattr(node, "wall_time_ns", lambda: wall.ns)
    monkeypatch.setattr(node, "terrain_clearance", lambda *args: 0.28)
    sim = object.__new__(node.SimulationNode)
    sim._timeline = node.SimulationTimeline(10, 5_000_000)
    sim._next_step_ns = sim._timeline.step_ns
    sim._obstacle_edits = deque()
    sim._viewer = None
    sim._commands = node.CommandControl((1., 1., 1.), 0.012, False)
    sim._drain_command_queue = lambda: None
    sim._imu_model = SimpleNamespace(reset=lambda: None)
    states, clocks, commands = [], [], []
    sim._simulation = SimpleNamespace(data=SimpleNamespace(qpos=np.array([0, 0, .28, 1, 0, 0, 0])),
                                      model=None, step=commands.append, reset=lambda: None)
    sim._publish_clock = clocks.append
    sim._publish_sensors = lambda tick: states.append(tick.stamp_ns // 1_000_000)

    def fire(ms):
        wall.ns = ms * 1_000_000
        sim._tick()

    return SimpleNamespace(sim=sim, wall=wall, fire=fire, states=states, clocks=clocks, commands=commands)


def test_early_ontime_and_merged_timer_calls_keep_every_due_sample_and_command_timeout(driver):
    command = node.Twist()
    command.linear.x = .4
    driver.sim._receive_command(command)
    for ms in (4, 5, 10, 11, 25, 26):
        driver.fire(ms)
    assert driver.states == [5, 10, 15, 20, 25]
    assert driver.clocks == [10_000_000, 20_000_000]
    assert [cmd[0] for cmd in driver.commands] == [.4, .4, .4, 0., 0.]


def test_guest_wakeups_slower_than_raw_wall_time_do_not_accumulate_simulation_drift(driver):
    for wakeup in range(1, 1001):
        driver.wall.ns = 5_300_000 * wakeup
        driver.sim._tick()
    assert driver.states == list(range(5, 5301, 5))
    assert driver.clocks[-1] == driver.wall.ns


def test_pause_resume_and_reset_reanchor_without_losing_a_simulation_step(driver):
    sim, response = driver.sim, SimpleNamespace()
    driver.fire(5)
    sim._pause(None, response)
    driver.fire(50_000)
    assert driver.states == [5]
    sim._reset(None, response)
    driver.fire(65_000)
    assert sim._timeline.paused and driver.clocks == [0]
    sim._resume(None, response)
    driver.fire(65_004)
    assert driver.states == [5]
    driver.fire(65_005)
    driver.fire(65_015)
    assert driver.states == [5, 5, 10, 15]
    driver.wall.ns += 400_000_000
    sim._reset(None, response)
    driver.fire(65_415)
    driver.fire(65_420)
    assert driver.states == [5, 5, 10, 15, 5]


def test_ordinary_backlog_is_bounded_and_machine_suspend_drops_old_debt(driver):
    driver.fire(40)
    assert driver.states == [5, 10, 15, 20]
    driver.fire(45)
    driver.fire(50)
    assert driver.states == list(range(5, 51, 5))
    driver.fire(60_000)
    assert driver.states[-1] == 55
    driver.fire(60_004)
    assert driver.states[-1] == 55
    driver.fire(60_005)
    assert driver.states[-1] == 60


def test_expensive_step_yields_to_executor_before_servicing_remaining_debt(driver):
    def publish(tick):
        driver.states.append(tick.stamp_ns // 1_000_000)
        driver.wall.ns += driver.sim._timeline.step_ns
    driver.sim._publish_sensors = publish
    driver.fire(20)
    assert driver.states == [5]
