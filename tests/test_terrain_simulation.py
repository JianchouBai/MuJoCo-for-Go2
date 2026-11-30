import os
from pathlib import Path
import numpy as np
import pytest

mujoco=pytest.importorskip('mujoco')
from go2_mujoco_sim.core import Simulation


def test_rough_simulation_has_one_clock_and_resets_history():
    assets=Path(os.environ.get('GO2_MUJOCO_ASSETS', '.assets'))
    if not (assets/'go2_rl_lab/policy.onnx').is_file():
        pytest.skip('optional terrain weight not installed')
    sim=Simulation(assets,Path('src/go2_mujoco_description/worlds/flat.xml'),
                   (.19,0,.12),(0,0,0),controller='terrain')
    assert sim.step_ns==5_000_000 and sim.model.opt.timestep==.005
    def first_second():
        scans=[]; samples=[]
        for n in range(1,201):
            sim.step((.3,0.,0.))
            stamp=n*sim.step_ns
            sample=sim.imu_sample(stamp)
            samples.append(sample[0])
            packet=sim.timed_scan(stamp)
            if packet is not None:
                scans.append(len(packet.xyz))
        assert len(scans)==10 and min(scans)>100
        assert samples==list(range(5_000_000,1_000_000_001,5_000_000))
        assert sim.data.time==pytest.approx(1.)
        return sim.data.qpos.copy()
    first=first_second()
    sim.reset()
    np.testing.assert_allclose(first_second(),first,rtol=0,atol=1e-10)
