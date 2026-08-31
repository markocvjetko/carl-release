"""
Unified visualization palette for the mass, velocity, and maze demos.

A grayscale colormap carries the scalar state field; saturated accents
carry the categorical add/remove polarity.

- State scalar:   gray  (0 = black, 1 = white)
- Q-values:       coolwarm  (signed -> diverging)
- Add  (+):       green
- Remove (-):     red
- No-op:          yellow
- Target / goal:  orange
- Wall / block:   dark red
- Current vector: blue
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import matplotlib as mpl

STATE_CMAP = "gray"
QVALUE_CMAP = "coolwarm"

ADD_COLOR = np.array([0.0, 1.0, 0.0], dtype=np.float32)
REMOVE_COLOR = np.array([1.0, 0.0, 0.0], dtype=np.float32)
NOOP_COLOR = np.array([1.0, 1.0, 0.0], dtype=np.float32)
TARGET_COLOR = np.array([0.2, 0.6, 1.0], dtype=np.float32)
WALL_COLOR = np.array([0.239, 0.204, 0.165], dtype=np.float32)  # warm stone #3d342a
CURRENT_COLOR = np.array([1.0, 0.6, 0.0], dtype=np.float32)

ADD_COLOR_HEX = "#00ff00"
REMOVE_COLOR_HEX = "#ff0000"
NOOP_COLOR_HEX = "#ffff00"
TARGET_COLOR_HEX = "#3399ff"
CURRENT_COLOR_HEX = "#ff9900"


def action_color(action_value: float) -> np.ndarray:
    """Return the accent color for a scalar action value (+/-/0)."""
    if action_value > 1e-6:
        return ADD_COLOR
    if action_value < -1e-6:
        return REMOVE_COLOR
    return NOOP_COLOR


def action_color_hex(action_value: float) -> str:
    if action_value > 1e-6:
        return ADD_COLOR_HEX
    if action_value < -1e-6:
        return REMOVE_COLOR_HEX
    return NOOP_COLOR_HEX


def apply_state_cmap(gray: np.ndarray) -> np.ndarray:
    """Map a (H, W) scalar field in [0, 1] to an (H, W, 3) RGB image via viridis."""
    cmap = mpl.colormaps[STATE_CMAP]
    return cmap(np.clip(gray, 0.0, 1.0))[..., :3].astype(np.float32)


# --- Anti-aliased drawing primitives -----------------------------------------


def _blend(image: np.ndarray, r0: int, r1: int, c0: int, c1: int,
           alpha: np.ndarray, color: np.ndarray) -> None:
    """Alpha-blend `color` into image[r0:r1, c0:c1] using an (h, w) alpha map."""
    sub = image[r0:r1, c0:c1]
    a = alpha[..., None].astype(sub.dtype, copy=False)
    image[r0:r1, c0:c1] = sub * (1.0 - a) + color[None, None, :].astype(sub.dtype) * a


def draw_line_aa(
    image: np.ndarray,
    y0: float, x0: float,
    y1: float, x1: float,
    color: np.ndarray,
    thickness: float = 1.0,
) -> None:
    """Draw an anti-aliased thick line segment in-place via alpha blending.

    `thickness` is the full line width in pixels (values < 1 still render as a
    soft one-pixel-wide stroke).
    """
    H, W = image.shape[:2]
    color = np.asarray(color, dtype=np.float32)
    dy = float(y1 - y0)
    dx = float(x1 - x0)
    length = float(np.hypot(dy, dx))
    if length < 1e-6:
        return
    half = thickness / 2.0
    pad = half + 1.0
    r_min = max(0, int(np.floor(min(y0, y1) - pad)))
    r_max = min(H - 1, int(np.ceil(max(y0, y1) + pad)))
    c_min = max(0, int(np.floor(min(x0, x1) - pad)))
    c_max = min(W - 1, int(np.ceil(max(x0, x1) + pad)))
    if r_min > r_max or c_min > c_max:
        return
    rs = np.arange(r_min, r_max + 1)
    cs = np.arange(c_min, c_max + 1)
    R, C = np.meshgrid(rs, cs, indexing="ij")
    # Perpendicular distance to the infinite line.
    perp = np.abs((R - y0) * (-dx) + (C - x0) * dy) / length
    # Projection along the segment (0 at start, length at end).
    t = ((R - y0) * dy + (C - x0) * dx) / length
    # Endpoint distance for pixels that project outside the segment.
    end_dist = np.minimum(
        np.hypot(R - y0, C - x0),
        np.hypot(R - y1, C - x1),
    )
    dist = np.where((t >= 0) & (t <= length), perp, end_dist)
    alpha = np.clip(half + 0.5 - dist, 0.0, 1.0)
    _blend(image, r_min, r_max + 1, c_min, c_max + 1, alpha, color)


def draw_circle_aa(
    image: np.ndarray,
    row: float, col: float,
    radius: float,
    color: np.ndarray,
    thickness: float = 1.0,
) -> None:
    """Draw an anti-aliased circle outline in-place via alpha blending."""
    H, W = image.shape[:2]
    color = np.asarray(color, dtype=np.float32)
    if radius <= 0:
        return
    half = thickness / 2.0
    pad = half + 1.0
    outer = radius + pad
    r_min = max(0, int(np.floor(row - outer)))
    r_max = min(H - 1, int(np.ceil(row + outer)))
    c_min = max(0, int(np.floor(col - outer)))
    c_max = min(W - 1, int(np.ceil(col + outer)))
    if r_min > r_max or c_min > c_max:
        return
    rs = np.arange(r_min, r_max + 1)
    cs = np.arange(c_min, c_max + 1)
    R, C = np.meshgrid(rs, cs, indexing="ij")
    dist = np.hypot(R - row, C - col)
    ring = np.abs(dist - radius)
    alpha = np.clip(half + 0.5 - ring, 0.0, 1.0)
    _blend(image, r_min, r_max + 1, c_min, c_max + 1, alpha, color)


# --- Public marker helpers ---------------------------------------------------


def marker_style(
    board_size: Sequence[int],
    action_radius: float,
) -> Tuple[float, float, float]:
    """Return (x_half_length, x_thickness, circle_thickness) for a given grid.

    Scales the X so it sits inside the action circle and grows with the action
    radius, while stroke thickness scales gently with the board so the markers
    remain visible on large grids without dominating small ones.
    """
    base = float(min(board_size))
    x_half = max(2.5, action_radius * 0.55)
    x_half = min(x_half, max(3.0, action_radius * 0.75))
    x_thickness = max(1.0, base / 140.0)
    circle_thickness = max(1.0, base / 180.0)
    return x_half, x_thickness, circle_thickness


def draw_x_marker(
    image: np.ndarray,
    row: float,
    col: float,
    color: np.ndarray,
    size: float = 3.0,
    thickness: float | None = None,
) -> None:
    """Draw an anti-aliased X in-place centered at (row, col).

    `size` is the half-length of each diagonal arm; `thickness` is the stroke
    width (auto-scales with `size` when omitted).
    """
    if thickness is None:
        thickness = max(1.0, float(size) / 3.0)
    size = float(size)
    draw_line_aa(image, row - size, col - size, row + size, col + size, color, thickness)
    draw_line_aa(image, row - size, col + size, row + size, col - size, color, thickness)


def draw_action_marker(
    image: np.ndarray,
    row: float,
    col: float,
    color: np.ndarray,
    action_radius: float,
    board_size: Sequence[int] | None = None,
    with_circle: bool = True,
) -> None:
    """Draw a scaled, anti-aliased X plus an enclosing circle at an action site.

    The X arm length scales with `action_radius`; stroke widths scale with the
    board so markers stay legible across grid sizes.
    """
    if board_size is None:
        board_size = image.shape[:2]
    x_half, x_thickness, circle_thickness = marker_style(board_size, action_radius)
    draw_x_marker(image, row, col, color, size=x_half, thickness=x_thickness)
    if with_circle and action_radius > 0:
        draw_circle_aa(image, row, col, float(action_radius), color, circle_thickness)


def draw_arrow_aa(
    image: np.ndarray,
    y0: float,
    x0: float,
    dir_y: float,
    dir_x: float,
    length: float,
    color: np.ndarray,
    thickness: float = 1.0,
    head_frac: float = 0.32,
    head_angle: float = np.pi / 6,
) -> None:
    """Draw an anti-aliased arrow starting at (y0, x0) along (dir_y, dir_x).

    `length` is the total shaft length in pixels; the arrowhead is two AA
    strokes of length ``head_frac * length`` splayed at ±``head_angle`` from
    the shaft.
    """
    norm = float(np.hypot(dir_y, dir_x))
    if norm < 1e-6 or length <= 0:
        return
    uy, ux = dir_y / norm, dir_x / norm
    y1 = y0 + length * uy
    x1 = x0 + length * ux
    draw_line_aa(image, y0, x0, y1, x1, color, thickness)

    head_len = max(2.0, length * head_frac)
    shaft_angle = float(np.arctan2(uy, ux))
    for sign in (+1.0, -1.0):
        a = shaft_angle + np.pi + sign * head_angle
        y2 = y1 + head_len * np.sin(a)
        x2 = x1 + head_len * np.cos(a)
        draw_line_aa(image, y1, x1, y2, x2, color, thickness)


def upscale_nn(image: np.ndarray, scale: int) -> np.ndarray:
    """Nearest-neighbor upscale of an (H, W) or (H, W, C) float image."""
    if scale <= 1:
        return image
    if image.ndim == 2:
        return np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)
    return np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)
