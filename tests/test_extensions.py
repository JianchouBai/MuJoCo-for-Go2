"""Step-based extension sampling and performance accounting."""

import os
from pathlib import Path
import runpy

import numpy as np
import pytest

from go2_mujoco_sim.core import Simulation


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def sim():
    return Simulation(Path(os.environ.get('GO2_MUJOCO_ASSETS', ROOT / '.assets')),
                      ROOT / 'src/go2_mujoco_description/worlds/flat.xml', (.19, 0, .12), (0, 0, 0))


def test_site_callback_uses_real_step_and_immutable_world_pose(sim):
    seen, resets = [], []
    sim.extensions.register('lidar', 30, seen.append, on_reset=lambda: resets.append(1))
    for _ in range(26):
        sim.step((.3, 0, 0))
    assert [s.stamp_ns for s in seen] == [36_000_000, 68_000_000, 100_000_000]
    assert all(s.site == 'lidar' for s in seen)
    assert isinstance(seen[0].position, tuple) and isinstance(seen[0].rotation, tuple)
    assert len(seen[0].rotation) == 9
    first = seen[0]
    sim.reset()
    for _ in range(9):
        sim.step((.3, 0, 0))
    assert resets == [1] and seen[-1] == first
    np.testing.assert_allclose(seen[-1].position, sim.data.site('lidar').xpos)
    np.testing.assert_allclose(seen[-1].rotation, sim.data.site('lidar').xmat)


def test_extension_validates_site_and_sampling_frequency(sim):
    with pytest.raises((ValueError, KeyError)):
        sim.extensions.register('unknown', 10, lambda s: None)
    for invalid in (0, 0.5, 251, True):
        with pytest.raises(ValueError):
            sim.extensions.register('imu', invalid, lambda s: None)
    for invalid in (-1, True, .5, 500_000_000):
        with pytest.raises(ValueError, match='phase_ns'):
            sim.extensions.register('lidar', 2, lambda s: None, phase_ns=invalid)


def test_observed_hz_and_hits_exclude_the_first_instantaneous_sample():
    meter = runpy.run_path(str(ROOT / 'tools/performance.py'))['Stream']()
    for i, points in enumerate([10000, 6, 8]):
        meter.add(i * 100_000_000, i * 250_000_000, points)
    stats = meter.result()
    assert stats['sim_hz'] == pytest.approx(10)
    assert stats['wall_hz'] == pytest.approx(4)
    assert stats['hits_per_sim_s'] == pytest.approx(70)
    assert stats['hits_per_wall_s'] == pytest.approx(28)
    assert stats['total_hits'] == 10014
