from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from go2_mujoco_sim.ros_interface import SimulationTimeline, pack_xyz, stamp_parts


def test_xyz_is_contiguous_little_endian_float32():
    points = np.array([[1.0, 99.0, -2.0, 99.0, 0.5, 99.0],
                       [-0.5, 99.0, 4.0, 99.0, 8.0, 99.0]], dtype='>f8')[:, ::2]

    payload = pack_xyz(points)

    assert len(payload) == 24
    assert payload == bytes.fromhex('0000803f 000000c0 0000003f 000000bf 00008040 00000041')


def test_empty_xyz_has_no_payload():
    assert pack_xyz(np.empty((0, 3))) == b''


def test_xyz_rejects_extra_fields():
    with pytest.raises(ValueError, match='shape'):
        pack_xyz(np.ones((2, 4)))


def test_clock_alternates_step_intervals_and_counts_one_second_exactly():
    timeline = SimulationTimeline(scan_hz=10)
    ticks = [timeline.advance() for _ in range(250)]
    clock_time = [tick.stamp_ns for tick in ticks if tick.publish_clock]

    assert len(clock_time) == 100
    assert clock_time[:5] == [12_000_000, 20_000_000, 32_000_000, 40_000_000, 52_000_000]
    assert clock_time[-1] == 1_000_000_000
    assert [tick.stamp_ns for tick in ticks if tick.publish_cloud] == [
        100_000_000, 200_000_000, 300_000_000, 400_000_000, 500_000_000,
        600_000_000, 700_000_000, 800_000_000, 900_000_000, 1_000_000_000,
    ]


def test_scan_hz_can_use_uneven_physics_intervals():
    timeline = SimulationTimeline(scan_hz=20)
    ticks = [timeline.advance() for _ in range(50)]

    assert [tick.stamp_ns for tick in ticks if tick.publish_cloud] == [
        52_000_000, 100_000_000, 152_000_000, 200_000_000,
    ]


def test_pause_resume_and_reset_control_the_physics_timeline():
    timeline = SimulationTimeline(scan_hz=10)
    assert timeline.advance().stamp_ns == 4_000_000

    timeline.paused = True
    assert timeline.advance() is None
    assert timeline.advance() is None
    timeline.paused = False
    assert timeline.advance().stamp_ns == 8_000_000

    timeline.paused = True
    timeline.reset()
    assert timeline.advance() is None
    timeline.paused = False
    ticks = [timeline.advance() for _ in range(25)]
    assert ticks[0].stamp_ns == 4_000_000
    assert [tick.stamp_ns for tick in ticks if tick.publish_cloud] == [100_000_000]


def test_stamp_parts_normalize_nanoseconds_at_second_boundaries():
    assert stamp_parts(0) == (0, 0)
    assert stamp_parts(996_000_000) == (0, 996_000_000)
    assert stamp_parts(1_000_000_000) == (1, 0)
    assert stamp_parts(1_004_000_000) == (1, 4_000_000)



def test_both_robot_entries_share_arguments_with_distinct_factory_defaults():
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument
    from launch.utilities import perform_substitutions

    launch_dir = Path(__file__).resolve().parents[1] / 'src/go2_mujoco_sim/launch'
    context = LaunchContext()
    signatures = []
    for filename, expected in [('only_robot.launch.py', 'factory'),
                               ('only_robot_withstair.launch.py', 'factory_with_stairs')]:
        spec = spec_from_file_location('checked_robot_entry', launch_dir / filename)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        defaults = {action.name: perform_substitutions(context, action.default_value)
                    for action in module.generate_launch_description().entities
                    if isinstance(action, DeclareLaunchArgument)}
        assert defaults.pop('world') == expected
        signatures.append((defaults, module.OPTIONAL_PARAMS))
    assert signatures[0] == signatures[1]


def _run_launch_service(probe, params_file, interrupt):
    from launch import LaunchDescription, LaunchService
    from launch.actions import (
        EmitEvent, RegisterEventHandler, SetEnvironmentVariable, SetLaunchConfiguration,
    )
    from launch.event_handlers import OnProcessIO
    from launch.events import Shutdown

    launch_file = Path(__file__).resolve().parents[1] / 'src/go2_mujoco_sim/launch/only_robot.launch.py'
    spec = spec_from_file_location('go2_simulation_launch_test', launch_file)
    simulation = module_from_spec(spec)
    spec.loader.exec_module(simulation)
    os.chdir(Path(probe).parent)

    actions = [
        SetEnvironmentVariable('PYTHONPATH', '/old-assets/src:/ros-overlay'),
        SetLaunchConfiguration('python', probe),
        SetLaunchConfiguration('assets', 'selected assets'),
        SetLaunchConfiguration('params_file', params_file),
    ]
    if interrupt:
        def on_probe_ready(event):
            if b'probe-ready' in event.text:
                return [EmitEvent(event=Shutdown(reason='simulated Ctrl-C', due_to_sigint=True))]
            return None

        actions.append(RegisterEventHandler(OnProcessIO(on_stdout=on_probe_ready)))
    actions.extend(simulation.generate_launch_description().entities)
    service = LaunchService(noninteractive=True)
    service.include_launch_description(LaunchDescription(actions))
    return service.run()


def _run_launch_probe(tmp_path, returncode):
    pytest.importorskip('launch')
    probe_output = tmp_path / 'child.json'
    probe = tmp_path / 'selected python'
    probe.write_text(
        '#!/usr/bin/python3\n'
        'import json, os, signal, sys, time\n'
        f'with open({str(probe_output)!r}, "w") as result:\n'
        '    json.dump({"args": sys.argv[1:], "path": os.environ.get("PYTHONPATH")}, result)\n'
        + ('def interrupt(_signum, _frame):\n'
           '    print("probe-received-sigint", flush=True)\n'
           '    raise SystemExit(130)\n'
           'signal.signal(signal.SIGINT, interrupt)\n'
           'print("probe-ready", flush=True)\n'
           'time.sleep(10)\n'
           'raise SystemExit(97)\n'
           if returncode is None else f'raise SystemExit({returncode})\n')
    )
    probe.chmod(0o755)
    params_file = tmp_path / 'config.yaml'
    params_file.write_text('/**:\n  ros__parameters:\n    scan_hz: 10\n')
    launch_log = tmp_path / 'launch.log'
    launch_command = [sys.executable, str(Path(__file__).resolve()), str(probe),
                      str(params_file), str(returncode is None)]
    env = {
        **os.environ,
        'ROS_LOG_DIR': str(tmp_path / 'launch-logs'),
        'GO2_MUJOCO_ASSETS': '/old-assets',
        'GO2_MUJOCO_PYTHON': '/old-python',
    }
    with launch_log.open('w') as log:
        process = subprocess.Popen(
            launch_command, env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            status = process.wait(timeout=15)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            # Kill the isolated launch group so a timed-out probe cannot outlive pytest.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=2)
            if isinstance(error, KeyboardInterrupt):
                raise
            pytest.fail(f'Launch probe timed out after 15 seconds\n{launch_log.read_text()}')
    output = launch_log.read_text()
    assert probe_output.is_file(), output
    return status, json.loads(probe_output.read_text()), output


def test_launch_uses_selected_python_and_prepends_selected_asset_source(tmp_path):
    status, result, output = _run_launch_probe(tmp_path, returncode=0)

    assert status == 0, output
    assert result['args'][:2] == ['-m', 'go2_mujoco_sim.node']
    assert result['path'].split(os.pathsep) == [
        str(tmp_path / 'selected assets' / 'src'), '/old-assets/src', '/ros-overlay',
    ]


def test_launch_reports_simulator_failure(tmp_path):
    status, _, output = _run_launch_probe(tmp_path, returncode=23)

    assert 'exit code 23' in output
    assert status != 0, output


def test_launch_shutdown_preserves_success_during_ctrl_c(tmp_path):
    status, _, output = _run_launch_probe(tmp_path, returncode=None)

    assert 'probe-received-sigint' in output
    assert status == 0, output


def test_viewer_reports_unavailable_display_before_opening_a_window(monkeypatch):
    from go2_mujoco_sim.render_window import SimulationWindow

    monkeypatch.setitem(sys.modules, 'glfw', SimpleNamespace(init=lambda: False))
    monkeypatch.setitem(sys.modules, 'mujoco', SimpleNamespace())

    with pytest.raises(RuntimeError, match='GLFW.*display'):
        SimulationWindow(object(), object())


def test_viewer_releases_glfw_when_window_creation_fails(monkeypatch):
    from go2_mujoco_sim.render_window import SimulationWindow

    terminated = []
    glfw = SimpleNamespace(init=lambda: True, create_window=lambda *_args: (),
                           terminate=lambda: terminated.append(True))
    monkeypatch.setitem(sys.modules, 'glfw', glfw)
    monkeypatch.setitem(sys.modules, 'mujoco', SimpleNamespace())

    with pytest.raises(RuntimeError, match='could not create.*OpenGL window'):
        SimulationWindow(object(), object())
    assert terminated == [True]


if __name__ == '__main__':
    probe, params_file, interrupt = sys.argv[1:]
    raise SystemExit(_run_launch_service(probe, params_file, interrupt == 'True'))
