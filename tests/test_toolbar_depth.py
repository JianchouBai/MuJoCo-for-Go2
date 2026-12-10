"""Exercise toolbar compositing on a real framebuffer with a wall behind every button."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_toolbar_draws_over_scene_geometry_and_preserves_depth():
    # PyOpenGL picks its platform at import time. Other viewer tests can use GLFW.
    env = dict(os.environ, MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl',
               LIBGL_ALWAYS_SOFTWARE='1', GALLIUM_DRIVER='llvmpipe')
    result = subprocess.run([sys.executable, __file__], env=env,
                            capture_output=True, text=True, timeout=30)
    if result.returncode == 77:
        pytest.skip(result.stderr.strip())
    assert result.returncode == 0, result.stderr


def check_framebuffer():
    try:
        from mujoco.egl import GLContext
        from OpenGL import GL
        from OpenGL.error import GLError
    except (ImportError, OSError) as error:
        print(f'EGL unavailable: {error}', file=sys.stderr)
        return 77
    width, height = 240, 90
    try:
        gl = GLContext(width, height)
        gl.make_current()
    except (ImportError, OSError, RuntimeError, GLError) as error:
        print(f'EGL software context unavailable: {error}', file=sys.stderr)
        return 77

    import mujoco
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/go2_mujoco_sim'))
    from go2_mujoco_sim.obstacle_toolbar import _toolbar_pixels, draw_toolbar

    model = mujoco.MjModel.from_xml_string(
        '<mujoco><visual><quality offsamples="0"/></visual><worldbody>'
        '<geom type="plane" size="0 0 0.1"/></worldbody></mujoco>')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation = 3, -90
    scene = mujoco.MjvScene(model, maxgeom=10)
    mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, camera,
                           mujoco.mjtCatBit.mjCAT_ALL, scene)
    context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
    try:
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, context)
        viewport = mujoco.MjrRect(0, 0, width, height)
        area = mujoco.MjrRect(32, height - 12 - 46, 130, 46)
        expected = _toolbar_pixels(area.width, area.height, None, None, False)
        rgb = np.empty_like(expected)
        depth = np.empty((area.height, area.width), dtype=np.float32)
        for depth_test in (True, False):
            mujoco.mjr_render(viewport, scene, context)
            if not depth_test:
                GL.glDisable(GL.GL_DEPTH_TEST)
            mujoco.mjr_readPixels(None, depth, area, context)
            assert np.all((depth > 0) & (depth < 1)), 'plane must cover every toolbar pixel'
            before = depth.copy()
            draw_toolbar(context, (width, height), (width, height), None, None, False)
            mujoco.mjr_readPixels(rgb, depth, area, context)
            np.testing.assert_array_equal(rgb, expected)
            np.testing.assert_array_equal(depth, before)
            assert bool(GL.glIsEnabled(GL.GL_DEPTH_TEST)) == depth_test
    finally:
        context.free()
        gl.free()
    return 0


if __name__ == '__main__':
    sys.exit(check_framebuffer())
