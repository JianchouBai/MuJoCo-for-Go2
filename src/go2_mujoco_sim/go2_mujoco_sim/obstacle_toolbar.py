"""Obstacle tool buttons in GLFW logical coordinates, drawn over the MuJoCo scene."""

from functools import lru_cache

import cv2
import mujoco
import numpy as np
from OpenGL import GL


_LEFT, _TOP = 32, 12
_PADDING, _SIZE, _GAP = 4, 38, 4
_TOOLS = ('box', 'cylinder', 'delete')
_WIDTH = 2 * _PADDING + len(_TOOLS) * _SIZE + (len(_TOOLS) - 1) * _GAP
_HEIGHT = 2 * _PADDING + _SIZE


def _button_left(index):
    return _PADDING + index * (_SIZE + _GAP)


def toolbar_hit(x, y):
    """Return the button, panel, or None for a GLFW cursor position."""
    x, y = x - _LEFT, y - _TOP
    if not (0 <= x < _WIDTH and 0 <= y < _HEIGHT):
        return None
    if _PADDING <= y < _HEIGHT - _PADDING:
        for index, tool in enumerate(_TOOLS):
            if _button_left(index) <= x < _button_left(index) + _SIZE:
                return tool
    return 'toolbar'


def _draw_icon(tile, tool, ink):
    aa = cv2.LINE_AA
    if tool == 'box':
        for face, color in [
            ([(19, 6), (30, 12), (19, 18), (8, 12)], ink),
            ([(8, 14), (18, 20), (18, 31), (8, 25)], (128, 169, 195)),
            ([(20, 20), (30, 14), (30, 25), (20, 31)], (80, 125, 154)),
        ]:
            cv2.fillConvexPoly(tile, np.array(face, np.int32), color, aa)
    elif tool == 'cylinder':
        side = (130, 174, 199)
        cv2.ellipse(tile, (19, 25), (10, 5), 0, 0, 360, side, -1, aa)
        cv2.rectangle(tile, (9, 12), (29, 25), side, -1)
        cv2.ellipse(tile, (19, 12), (10, 5), 0, 0, 360, (63, 95, 117), -1, aa)
        cv2.ellipse(tile, (19, 11), (10, 4), 0, 0, 360, ink, -1, aa)
    else:
        cv2.line(tile, (15, 8), (23, 8), ink, 2, aa)
        cv2.line(tile, (9, 12), (29, 12), ink, 2, aa)
        body = np.array([(12, 15), (13, 29), (25, 29), (26, 15)], np.int32)
        cv2.polylines(tile, [body], False, ink, 2, aa)
        for x in (17, 21):
            cv2.line(tile, (x, 17), (x, 25), ink, 1, aa)


@lru_cache(maxsize=24)
def _toolbar_pixels(width, height, active, hovered, can_delete):
    panel = np.empty((_HEIGHT, _WIDTH, 3), dtype=np.uint8)
    panel[:] = (27, 36, 45)
    cv2.rectangle(panel, (0, 0), (_WIDTH - 1, _HEIGHT - 1), (86, 102, 113), 1)
    for index, tool in enumerate(_TOOLS):
        x = _button_left(index)
        tile = panel[_PADDING:_PADDING + _SIZE, x:x + _SIZE]
        ink = (222, 237, 245)
        if tool == 'delete' and not can_delete:
            tile[:] = (34, 43, 52)
            ink = (99, 112, 121)
        elif tool == active:
            tile[:] = (41, 92, 117)
            tile[-3:] = (95, 208, 241)
        elif tool == hovered:
            tile[:] = (70, 85, 99)
        else:
            tile[:] = (48, 61, 73)
        _draw_icon(tile, tool, ink)
    if (width, height) != (_WIDTH, _HEIGHT):
        panel = cv2.resize(panel, (width, height), interpolation=cv2.INTER_LINEAR)
    # MuJoCo uploads RGB rows from the bottom of its OpenGL viewport.
    return np.ascontiguousarray(panel[::-1])


def draw_toolbar(context, window_size, framebuffer_size, active, hovered, can_delete):
    """Draw after mjr_render using the framebuffer scale on each axis."""
    win_w, win_h = window_size
    fb_w, fb_h = framebuffer_size
    if min(win_w, win_h, fb_w, fb_h) <= 0:
        return
    sx, sy = fb_w / win_w, fb_h / win_h
    left, top = round(_LEFT * sx), round(_TOP * sy)
    width = round((_LEFT + _WIDTH) * sx) - left
    height = round((_TOP + _HEIGHT) * sy) - top
    visible_w, visible_h = min(width, fb_w - left), min(height, fb_h - top)
    if min(visible_w, visible_h) <= 0:
        return
    pixels = _toolbar_pixels(width, height, active, hovered, can_delete)
    visible = pixels[-visible_h:, :visible_w].ravel()
    area = mujoco.MjrRect(left, fb_h - top - visible_h, visible_w, visible_h)
    # mjr_drawPixels inherits the scene's depth test. The toolbar is a 2D overlay.
    depth_test = GL.glIsEnabled(GL.GL_DEPTH_TEST)
    GL.glDisable(GL.GL_DEPTH_TEST)
    try:
        mujoco.mjr_drawPixels(visible, None, area, context)
    finally:
        if depth_test:
            GL.glEnable(GL.GL_DEPTH_TEST)
