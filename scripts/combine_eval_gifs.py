import argparse
import math
import os
import re
from typing import List, Optional, Tuple

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter


# Matches "...eval_step_250000_ac_0.0_rt_300.0.gif"
STEP_RE = re.compile(r"eval_step_(\d+)_ac_")
AC_RT_RE = re.compile(r"ac_([0-9.]+)_rt_([0-9.]+)")


def _fmt_num_str(v: str) -> str:
    """Nicely format numeric strings like '0.0' -> '0'."""
    return v[:-2] if v.endswith(".0") else v


def parse_gif_metadata(path: str) -> Optional[Tuple[int, float, float, str, str]]:
    """Return (step, ac, rt, ac_str, rt_str) parsed from filename, or None."""
    name = os.path.basename(path)
    m_step = STEP_RE.search(name)
    m_vals = AC_RT_RE.search(name)
    if not (m_step and m_vals):
        return None
    step = int(m_step.group(1))
    ac_str, rt_str = m_vals.groups()
    try:
        ac = float(ac_str)
        rt = float(rt_str)
    except ValueError:
        return None
    return step, ac, rt, ac_str, rt_str


def load_gif_frames(path: str) -> List[np.ndarray]:
    """Load a GIF into a list of RGB frames."""
    frames = imageio.mimread(path)
    return [np.asarray(f)[..., :3] for f in frames]


def make_grid_video(
    grid_paths: List[List[Optional[str]]],
    grid_titles: List[List[Optional[str]]],
    output_path: str,
    fps: int = 10,
) -> None:
    """Create a grid video from a 2D array of GIF paths."""
    rows = len(grid_paths)
    cols = len(grid_paths[0]) if rows > 0 else 0
    if rows == 0 or cols == 0:
        raise ValueError("Empty grid_paths provided.")

    # Prepare figure and axes
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1 or cols == 1:
        axes = np.atleast_2d(axes)

    images: List[Tuple[any, List[np.ndarray]]] = []
    all_frames: List[List[np.ndarray]] = []

    for r in range(rows):
        for c in range(cols):
            ax = axes[r, c]
            path = grid_paths[r][c]
            title = grid_titles[r][c]

            if path is None:
                ax.set_axis_off()
                continue

            frames = load_gif_frames(path)
            if not frames:
                ax.set_axis_off()
                continue

            all_frames.append(frames)
            ax.set_axis_off()
            if title:
                ax.set_title(title)
            im = ax.imshow(frames[0])
            images.append((im, frames))

    if not all_frames:
        raise ValueError("No valid GIF frames loaded; check input directory/timestep.")

    # Use the maximum frame count so the longest GIF is fully shown;
    # shorter GIFs hold their last frame once they finish.
    n_frames = max(len(frames) for frames in all_frames)

    def update(frame_idx: int):
        for im, frames in images:
            idx = frame_idx if frame_idx < len(frames) else len(frames) - 1
            im.set_data(frames[idx])
        return [im for im, _ in images]

    writer = FFMpegWriter(fps=fps)
    with writer.saving(fig, output_path, dpi=100):
        for i in range(n_frames):
            update(i)
            writer.grab_frame()

    print(f"Video saved to {output_path}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Combine eval GIFs from a folder into a single grid video.\n\n"
            "Rows correspond to sorted action costs (ac), columns to sorted "
            "reward targets (rt). Filenames must contain "
            "eval_step_<step>_ac_<ac>_rt_<rt>.gif."
        )
    )
    parser.add_argument(
        "input_dir",
        type=str,
        help="Directory containing the eval GIFs.",
    )
    parser.add_argument(
        "timestep",
        type=int,
        help="Eval step / timestep to select, e.g. 250000.",
    )
    parser.add_argument(
        "--dest-dir",
        type=str,
        default=None,
        help=(
            "Destination directory for the combined video. "
            "Defaults to the input directory."
        ),
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="Frames per second for the output video (default: 10).",
    )

    args = parser.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    if not os.path.isdir(input_dir):
        raise SystemExit(f"Input directory does not exist: {input_dir}")

    dest_dir = (
        os.path.abspath(args.dest_dir) if args.dest_dir is not None else input_dir
    )
    os.makedirs(dest_dir, exist_ok=True)

    # Collect all GIFs in the folder that match the requested timestep.
    gif_files = [
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if f.lower().endswith(".gif")
    ]

    items = []
    for path in gif_files:
        meta = parse_gif_metadata(path)
        if meta is None:
            continue
        step, ac, rt, ac_str, rt_str = meta
        if step == args.timestep:
            items.append((path, ac, rt, ac_str, rt_str))

    if not items:
        raise SystemExit(
            f"No GIFs in {input_dir} with timestep {args.timestep}. "
            "Expected names like eval_step_<timestep>_ac_..._rt_....gif"
        )

    # Determine unique sorted ac and rt values.
    ac_values = sorted({ac for _, ac, _, _, _ in items})
    rt_values = sorted({rt for _, _, rt, _, _ in items})

    # Map (ac, rt) -> (path, ac_str, rt_str)
    by_key = {}
    for path, ac, rt, ac_str, rt_str in items:
        by_key[(ac, rt)] = (path, ac_str, rt_str)

    rows = len(ac_values)
    cols = len(rt_values)
    grid_paths: List[List[Optional[str]]] = [[None] * cols for _ in range(rows)]
    grid_titles: List[List[Optional[str]]] = [[None] * cols for _ in range(rows)]

    for i, ac in enumerate(ac_values):
        for j, rt in enumerate(rt_values):
            entry = by_key.get((ac, rt))
            if entry is None:
                # No GIF for this (ac, rt) combination; leave cell empty.
                continue
            path, ac_str, rt_str = entry
            grid_paths[i][j] = path
            grid_titles[i][j] = (
                f"action cost {_fmt_num_str(ac_str)}, "
                f"reward-target {_fmt_num_str(rt_str)}"
            )

    out_name = f"combined_eval_step_{args.timestep}_grid.mp4"
    out_path = os.path.join(dest_dir, out_name)

    make_grid_video(
        grid_paths=grid_paths,
        grid_titles=grid_titles,
        output_path=out_path,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
