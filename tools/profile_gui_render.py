"""Real window: measure render breakdown, achieved FPS and physics RTF with both threads live."""
import os, sys, time, threading
from pathlib import Path
import numpy as np
import mujoco
from ament_index_python.packages import get_package_share_path
from go2_mujoco_sim.core import Simulation
from go2_mujoco_sim.ros_interface import wall_time_ns
from go2_mujoco_sim.node import world_path, terrain_clearance
from go2_mujoco_sim.physical_obstacles import DEFAULT_OBSTACLE_CAPACITY
from go2_mujoco_sim.render_window import SimulationWindow
from go2_mujoco_sim.livox_messages import make_serialized_clouds

def wall_seconds():
    return wall_time_ns() * 1e-9


world = sys.argv[1]; fps = int(sys.argv[2]); duration = float(sys.argv[3]); backend = sys.argv[4] if len(sys.argv) > 4 else 'gpu_optimized'; nophys = len(sys.argv) > 5 and sys.argv[5] == 'nophys'
desc = get_package_share_path('go2_mujoco_description')
profile = os.environ.get('COLLISION_PROFILE', 'full')
sim = Simulation(Path(os.environ['GO2_MUJOCO_ASSETS']), world_path(world, desc / 'worlds'),
                 payload_dir=desc / 'payload', controller='terrain', lidar_backend=backend,
                 collision_profile=profile, lidar_batch_ms=40, obstacle_capacity=int(os.environ.get('CAP', DEFAULT_OBSTACLE_CAPACITY)))
if os.environ.get('QUALITY'):
    sl, st, qd = map(int, os.environ['QUALITY'].split(','))
    sim.model.vis.quality.numslices, sim.model.vis.quality.numstacks, sim.model.vis.quality.numquads = sl, st, qd
q = sim.model.vis.quality
print('quality slices/stacks/quads', q.numslices, q.numstacks, q.numquads, 'prim types',
      {int(t): int(n) for t, n in zip(*np.unique(sim.model.geom_type[sim.model.geom_group == 1], return_counts=True))}, flush=True)
toggles = set(filter(None, os.environ.get('TOGGLES', '').split(',')))
win = SimulationWindow(sim.model, sim.data, 1000 if fps <= 0 else fps,
                       physical_obstacles=sim.physical_obstacles, shadows='shadow' in toggles)
from OpenGL import GL
print('GL renderer:', GL.glGetString(GL.GL_RENDERER).decode(), flush=True)
if 'noskybox' in toggles: win._scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
if 'noshadow' in toggles: win._scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
if 'noreflect' in toggles: win._scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
if 'track' in toggles:
    win._camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING; win._camera.distance = 4.0
    win._camera.azimuth = 130.0; win._camera.elevation = -20.0
if 'norobot' in toggles: win._option.geomgroup[0] = 0; win._option.geomgroup[2] = 0
if 'noworld' in toggles: win._option.geomgroup[1] = 0
m_ = sim.model
obst = sorted(sim.physical_obstacles.geom_ids) if sim.physical_obstacles else []
if 'hideobst' in toggles: m_.geom_group[obst] = 5
if 'hideground' in toggles: m_.geom_group[m_.geom('ground').id] = 5
if 'hidemeshworld' in toggles: m_.geom_group[(m_.geom_group == 1) & (m_.geom_type == 7)] = 5
if 'hideprimworld' in toggles:
    sel = (m_.geom_group == 1) & (m_.geom_type != 7) & (m_.geom_type != 0)
    sel[obst] = False
    m_.geom_group[sel] = 5
print('toggles', sorted(toggles), 'obstacle z', m_.body_pos[m_.geom_bodyid[obst[0]]] if obst else None, flush=True)
stop = threading.Event()
phys = {'steps': 0, 'late_max': 0.0, 'pub': []}

def physics():
    step = sim.step_ns / 1e9
    nxt = wall_seconds(); stamp = 0
    cmd = np.zeros(3, dtype=np.float32)
    while not stop.is_set():
        now = wall_seconds()
        if now < nxt:
            time.sleep(nxt - now); continue
        phys['late_max'] = max(phys['late_max'], now - nxt)
        nxt += step
        terrain_clearance(sim.model, sim.data, sim.data.qpos[:3])
        sim.step(cmd); stamp += sim.step_ns
        scan = sim.timed_scan(stamp)
        if scan is not None and len(scan.xyz):
            p0 = wall_seconds(); make_serialized_clouds(scan, 'livox_frame')
            phys['pub'].append((wall_seconds() - p0) * 1e3)
        sim.imu_sample(stamp)
        win.snapshots.publish(sim.data)
        phys['steps'] += 1

# instrument render pieces
glfw = win._glfw
orig = dict(upd=mujoco.mjv_updateScene, rend=mujoco.mjr_render, swap=glfw.swap_buffers)
acc = {k: [] for k in ('apply', 'upd', 'rend', 'toolbar+rest', 'swap', 'frame')}
def timed(name, fn):
    def w(*a, **k):
        t = wall_seconds(); r = fn(*a, **k); acc[name].append((wall_seconds() - t) * 1e3); return r
    return w
import go2_mujoco_sim.render_window as rw
rw.mujoco = type('M', (), {})()  # proxy module
for n in dir(mujoco):
    if not n.startswith('__'):
        setattr(rw.mujoco, n, getattr(mujoco, n))
rw.mujoco.mjv_updateScene = timed('upd', orig['upd']); rw.mujoco.mjr_render = timed('rend', orig['rend'])
win._mujoco = rw.mujoco
glfw.swap_buffers = timed('swap', orig['swap'])
orig_apply = win.snapshots.apply
win.snapshots.apply = timed('apply', orig_apply)
orig_render = win.render
win.render = timed('frame', orig_render)

t = threading.Thread(target=physics if not nophys else (lambda: stop.wait()), daemon=True); t.start()
w0 = wall_seconds(); s0 = phys['steps']
end = w0 + duration
win.run(lambda: wall_seconds() < end)
wall = wall_seconds() - w0
stop.set(); t.join()
frames = len(acc['frame'])
print(f'world={world} profile={profile} backend={backend} nophys={nophys} fps_cap={fps} window={glfw.get_framebuffer_size(win._window)}')
print(f'  achieved render FPS {frames / wall:.1f}   physics RTF {(phys["steps"] - s0) * sim.step_ns / 1e9 / wall:.3f}  '
      f'max timer lateness {phys["late_max"]*1e3:.1f} ms')
for k in ('apply', 'upd', 'rend', 'swap', 'frame'):
    v = np.array(acc[k]) if acc[k] else np.zeros(1)
    print(f'  {k:6s} mean {v.mean():7.2f}  p50 {np.median(v):7.2f}  p95 {np.percentile(v,95):7.2f}  max {v.max():7.2f} ms')
if phys['pub']:
    print(f"  cloud serialize mean {np.mean(phys['pub']):.2f} ms  n={len(phys['pub'])}")
win.close()
