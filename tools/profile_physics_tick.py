"""Headless per-component timing of the go2_mujoco_sim physics tick."""
import os, sys
from pathlib import Path
import numpy as np
import mujoco
from ament_index_python.packages import get_package_share_path
from go2_mujoco_sim.core import Simulation
from go2_mujoco_sim.ros_interface import wall_time_ns
from go2_mujoco_sim.node import world_path, terrain_clearance
from go2_mujoco_sim.physical_obstacles import DEFAULT_OBSTACLE_CAPACITY

def wall_seconds():
    return wall_time_ns() * 1e-9


world = sys.argv[1] if len(sys.argv) > 1 else 'two_floor_stairs'
controller = sys.argv[2] if len(sys.argv) > 2 else 'terrain'
backend = sys.argv[3] if len(sys.argv) > 3 else 'gpu_optimized'
capacity = int(sys.argv[4]) if len(sys.argv) > 4 else DEFAULT_OBSTACLE_CAPACITY
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 2000
vx = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5

desc = get_package_share_path('go2_mujoco_description')
profile = os.environ.get('COLLISION_PROFILE', 'full')
sim = Simulation(Path(os.environ['GO2_MUJOCO_ASSETS']), world_path(world, desc / 'worlds'),
                 payload_dir=desc / 'payload', controller=controller, lidar_backend=backend,
                 collision_profile=profile, lidar_batch_ms=40, obstacle_capacity=capacity)
m, d = sim.model, sim.data
print(f'world={world} profile={profile} ctrl={controller} lidar={backend} cap={capacity} ngeom={m.ngeom} nbody={m.nbody} '
      f'nmesh={m.nmesh} solver={m.opt.solver} iter={m.opt.iterations} dt={m.opt.timestep}')

T = {k: [] for k in ('clearance', 'ctrl', 'mj_step', 'mj_forward', 'ext', 'scan', 'imu', 'getState', 'total')}
ncon, niter = [], []
cmd = np.array([vx, 0, 0], dtype=np.float32)
state = np.empty(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
view = mujoco.MjData(m)
render_side = []
stamp = 0
for i in range(steps):
    t0 = wall_seconds()
    terrain_clearance(m, d, d.qpos[:3]); t1 = wall_seconds()
    if sim.steps >= sim._first_update and sim.steps % sim.decimation == 0:
        sim.controller.update(d, cmd)
    if sim._apply_torque is not None:
        sim._apply_torque(d)
    t2 = wall_seconds()
    mujoco.mj_step(m, d); t3 = wall_seconds()
    mujoco.mj_forward(m, d); t4 = wall_seconds()
    sim.steps += 1; sim.extensions.sample(d, sim.steps); t5 = wall_seconds()
    stamp += sim.step_ns
    sim.timed_scan(stamp); t6 = wall_seconds()
    sim.imu_sample(stamp); t7 = wall_seconds()
    mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION); t8 = wall_seconds()
    if i >= 200:
        for k, v in zip(T, (t1-t0, t2-t1, t3-t2, t4-t3, t5-t4, t6-t5, t7-t6, t8-t7, t8-t0)):
            T[k].append(v * 1e3)
        ncon.append(d.ncon); niter.append(d.solver_niter[0])
    if i % 50 == 0:  # viewer-side cost (setState + forward) as GLFW thread would do
        r0 = wall_seconds()
        mujoco.mj_setState(m, view, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, view)
        render_side.append((wall_seconds() - r0) * 1e3)

budget = sim.step_ns / 1e6
print(f'step budget {budget:.1f} ms  | base z={d.qpos[2]:.3f}  ncon mean={np.mean(ncon):.1f} max={max(ncon)}  '
      f'solver iters mean={np.mean(niter):.1f} max={max(niter)}')
for k, v in T.items():
    v = np.array(v)
    print(f'  {k:10s} mean {v.mean():7.3f}  p50 {np.median(v):7.3f}  p99 {np.percentile(v, 99):7.3f}  max {v.max():7.3f} ms')
tot = np.array(T['total'])
print(f'  => achievable RTF ~ {budget / tot.mean():.2f}x  (steps over budget: {(tot > budget).mean()*100:.1f}%)')
print(f'  viewer setState+forward mean {np.mean(render_side):.3f} ms')
