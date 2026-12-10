import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/go2_mujoco_sim'))


def test_toolbar_hits_buttons_and_ignores_the_scene():
    from go2_mujoco_sim.obstacle_toolbar import toolbar_hit

    assert [toolbar_hit(x, 35) for x in (55, 97, 139)] == ['box', 'cylinder', 'delete']
    assert toolbar_hit(75, 35) == 'toolbar'
    assert toolbar_hit(35, 13) == 'toolbar'
    for point in [(20, 20), (55, 10), (97, 60), (163, 35)]:
        assert toolbar_hit(*point) is None


@pytest.fixture
def rasterize(monkeypatch):
    """Collect MuJoCo's RGB uploads in a framebuffer with a top-left origin."""
    from go2_mujoco_sim.obstacle_toolbar import draw_toolbar

    def render(active=None, hovered=None, can_delete=True,
               window=(240, 90), framebuffer=(480, 135)):
        width, height = framebuffer
        pixels = np.zeros((height, width, 3), dtype=np.uint8)

        def draw(rgb, depth, area, context):
            assert rgb.ndim == 1 and rgb.flags.c_contiguous
            top = height - area.bottom - area.height
            assert min(top, area.left) >= 0
            assert area.left + area.width <= width
            assert top + area.height <= height
            rows = rgb.reshape(area.height, area.width, 3)
            pixels[top:top + area.height, area.left:area.left + area.width] = rows[::-1]

        monkeypatch.setattr(mujoco, 'mjr_drawPixels', draw)
        draw_toolbar(None, window, framebuffer, active, hovered, can_delete)
        return pixels

    return render


def test_rendered_buttons_line_up_with_hits_and_indicate_state(rasterize):
    normal = rasterize()
    for name, x in [('box', 55), ('cylinder', 97), ('delete', 139)]:
        left, right = (x - 14) * 2, (x + 14) * 2
        # The space occupied by the icon has multiple colors on its button.
        tile = normal[33:72, left:right]
        assert tile.max() - tile.min() > 100
        states = [{'hovered': name}, {'active': name} if name != 'delete' else {'can_delete': False}]
        for state in states:
            changed = rasterize(**state)
            assert np.any(changed[33:72, left:right] != tile)
            np.testing.assert_array_equal(changed[:, :left - 12], normal[:, :left - 12])
            np.testing.assert_array_equal(changed[:, right + 12:], normal[:, right + 12:])
    disabled = rasterize(can_delete=False)
    np.testing.assert_array_equal(disabled, rasterize(hovered='delete', can_delete=False))
    assert not normal[:18].any()
    assert not normal[:, :64].any()
    assert not normal[87:].any()
    assert not normal[:, 324:].any()


def test_tiny_window_only_draws_visible_part_of_toolbar(rasterize):
    full = rasterize(window=(240, 90), framebuffer=(240, 90))
    clipped = rasterize(window=(52, 42), framebuffer=(52, 42))
    np.testing.assert_array_equal(clipped, full[:42, :52])
    assert not rasterize(window=(0, 90), framebuffer=(52, 42)).any()
