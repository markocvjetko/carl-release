"""GIF and frame utilities for evaluation visualizations."""

import os
import numpy as np
import torch
from PIL import Image

from rlca.utils import viz_style


def frames_to_gif(frames, path, duration=100, colormap: bool = True, render_scale: int = 1):
    """Save a list of (H, W) or (H, W, 3) float32 [0,1] arrays as a GIF.

    Grayscale frames are mapped through the shared viridis state colormap
    so every eval GIF uses the same palette. Pass colormap=False to keep
    the raw grayscale encoding. `render_scale` does a nearest-neighbor
    upscale of each frame before encoding (useful for tiny grids).
    """
    if not frames:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    scale = int(max(1, render_scale))
    pil_frames = []
    for frame in frames:
        if isinstance(frame, torch.Tensor):
            frame = frame.cpu().numpy()
        frame = np.asarray(frame)
        if frame.ndim == 3 and frame.shape[-1] == 1:
            frame = frame[..., 0]

        if frame.ndim == 2:
            if colormap:
                rgb = viz_style.apply_state_cmap(frame)
                if scale > 1:
                    rgb = viz_style.upscale_nn(rgb, scale)
                arr = (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)
                pil_frames.append(Image.fromarray(arr))
            else:
                if scale > 1:
                    frame = viz_style.upscale_nn(frame, scale)
                arr = (np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8)
                pil_frames.append(Image.fromarray(arr, mode='L'))
        else:
            if scale > 1:
                frame = viz_style.upscale_nn(frame, scale)
            arr = (np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8)
            pil_frames.append(Image.fromarray(arr))

    pil_frames[0].save(
        path, save_all=True, append_images=pil_frames[1:], duration=duration, loop=0
    )
    print(f"    Saved {len(pil_frames)}-frame GIF → {path}")


def overlay_action_markers(
    frames,
    actions,
    action_values,
    board_size,
    marker_size: int = 2,
    action_radius: float | None = None,
    with_circle: bool = True,
    render_scale: int = 1,
):
    """Composite a sequence of grayscale frames with action markers.

    Returns a list of (H, W, 3) float32 RGB frames coloured via the shared
    viridis state map, with a green (add) or red (remove) anti-aliased X drawn
    at the location of each step's action. When `action_radius` is provided,
    an enclosing circle is also drawn to indicate the action footprint. The
    leading frame corresponds to the state *before* any action, so
    `actions[i]` is overlaid on `frames[i+1]`.

    Args:
        frames: list of (H, W) float32 grids in [0, 1].
        actions: iterable of integer action indices (length len(frames) - 1)
            encoded as `action_type_idx * H * W + row * W + col`.
        action_values: iterable of per-action-type scalar values.
        board_size: (H, W) tuple.
        marker_size: legacy half-length for the X when `action_radius` is None.
        action_radius: action footprint radius (pixels). When provided, the X
            and enclosing circle scale with it.
        with_circle: whether to draw the enclosing circle alongside the X.
    """
    H, W = board_size
    grid_size = H * W
    action_values = list(action_values)
    scale = int(max(1, render_scale))

    rgb_frames = []
    for i, frame in enumerate(frames):
        if isinstance(frame, torch.Tensor):
            frame = frame.cpu().numpy()
        frame = np.asarray(frame)
        if frame.ndim == 3 and frame.shape[-1] == 1:
            frame = frame[..., 0]
        img = viz_style.apply_state_cmap(frame)
        if scale > 1:
            img = viz_style.upscale_nn(img, scale).copy()
        else:
            img = img.copy()
        if 0 < i <= len(actions):
            a = int(actions[i - 1])
            action_type_idx = a // grid_size
            flat = a % grid_size
            row = (flat // W) * scale + scale // 2
            col = (flat % W) * scale + scale // 2
            val = float(action_values[action_type_idx])
            if abs(val) >= 1e-6:
                color = viz_style.action_color(val)
                if action_radius is not None:
                    viz_style.draw_action_marker(
                        img, row, col, color,
                        action_radius=float(action_radius) * scale,
                        board_size=img.shape[:2],
                        with_circle=with_circle,
                    )
                else:
                    viz_style.draw_x_marker(
                        img, row, col, color,
                        size=max(marker_size, marker_size * scale),
                    )
        rgb_frames.append(img)
    return rgb_frames


def center_on_mass(frame):
    """Roll a 2-D array so that the center of mass sits at the image center.

    Uses circular mean to handle patterns that wrap around the periodic boundary.
    """
    H, W = frame.shape[:2]
    total = frame.sum() if frame.ndim == 2 else frame[:, :, 0].sum()
    if total < 1e-8:
        return frame
    weights = frame if frame.ndim == 2 else frame.mean(axis=2)

    rows = np.arange(H)
    cols = np.arange(W)
    theta_r = 2.0 * np.pi * rows / H
    theta_c = 2.0 * np.pi * cols / W
    w_rows = weights.sum(axis=1)  # (H,)
    w_cols = weights.sum(axis=0)  # (W,)
    cy = int(np.round(np.arctan2(w_rows @ np.sin(theta_r),
                                  w_rows @ np.cos(theta_r)) / (2.0 * np.pi) * H)) % H
    cx = int(np.round(np.arctan2(w_cols @ np.sin(theta_c),
                                  w_cols @ np.cos(theta_c)) / (2.0 * np.pi) * W)) % W

    shift_r = H // 2 - cy
    shift_c = W // 2 - cx
    return np.roll(np.roll(frame, shift_r, axis=0), shift_c, axis=1)
