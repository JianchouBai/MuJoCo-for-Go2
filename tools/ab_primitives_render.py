"""Minimal A/B: N primitive geoms vs N mesh geoms of the same shape, rendered via GLFW on WSLg."""
import sys, time
import glfw, mujoco, numpy as np

def xml(kind, n):
    asset = ''
    if kind == 'meshbox':
        v = ' '.join(f'{x} {y} {z}' for x in (-.1, .1) for y in (-.1, .1) for z in (-.1, .1))
        asset = f'<asset><mesh name="b" vertex="{v}"/></asset>'
    geoms = []
    for i in range(n):
        x, y = (i % 15) * .4 - 3, (i // 15) * .4 - 3
        g = {'box': 'type="box" size=".1 .1 .1"', 'cylinder': 'type="cylinder" size=".1 .1"',
             'capsule': 'type="capsule" size=".05 .1"', 'meshbox': 'type="mesh" mesh="b"'}[kind]
        geoms.append(f'<geom {g} pos="{x} {y} .2"/>')
    return (f'<mujoco><statistic center="0 0 0" extent="5"/>{asset}<worldbody>'
            f'<light pos="0 0 5" dir="0 0 -1" directional="true"/><geom type="plane" size="0 0 .1"/>'
            + ''.join(geoms) + '</worldbody></mujoco>')

glfw.init()
win = glfw.create_window(1024, 768, 'ab', None, None); glfw.make_context_current(win); glfw.swap_interval(0)
for kind in ('box', 'meshbox', 'cylinder', 'capsule'):
    for n in (0, 50, 150):
        m = mujoco.MjModel.from_xml_string(xml(kind, n)); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        ctx = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_150)
        scn = mujoco.MjvScene(m, 2000); cam = mujoco.MjvCamera(); mujoco.mjv_defaultFreeCamera(m, cam); opt = mujoco.MjvOption()
        for shadow in (1, 0):
            scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadow
            t = []
            for f in range(25):
                t0 = time.perf_counter()
                mujoco.mjv_updateScene(m, d, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
                mujoco.mjr_render(mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(win)), scn, ctx)
                glfw.swap_buffers(win); glfw.poll_events()
                t.append((time.perf_counter() - t0) * 1e3)
            print(f'{kind:9s} n={n:3d} shadow={shadow}  frame {np.median(t[5:]):7.2f} ms', flush=True)
        ctx.free()
glfw.terminate()
