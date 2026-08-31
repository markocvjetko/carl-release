#!/usr/bin/env python3
"""Render matching 6x6 grid videos for a DQN selforg eval run.

For each of 36 params (chosen at random from those that have both an
``..._episode.gif`` and a ``..._selforg.gif`` in the videos dir under some
shared (ac, rt) combo), pick ONE random (ac, rt) per param. Use that same
(ac, rt) for both vtypes so the two grids correspond cell-for-cell.

Outputs two MP4s: ``<out_prefix>_episode.mp4`` and ``<out_prefix>_selforg.mp4``.
"""
import argparse
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import imageio
import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
NAME_RE = re.compile(r"^(param\d+)_ac([0-9.]+)_rt(\d+)_(episode|selforg|selforg_centered|joint)\.gif$")
VTYPES = ("episode", "selforg")


def discover_combos(videos_dir: Path) -> dict[str, list[tuple[str, str]]]:
    """Return {param_id: [(ac, rt), ...]} where both episode & selforg gifs exist."""
    by_param: dict[str, dict[str, set[tuple[str, str]]]] = defaultdict(lambda: defaultdict(set))
    for f in videos_dir.iterdir():
        m = NAME_RE.match(f.name)
        if not m:
            continue
        pid, ac, rt, vtype = m.groups()
        by_param[pid][vtype].add((ac, rt))
    viable: dict[str, list[tuple[str, str]]] = {}
    for pid, d in by_param.items():
        common = d.get("episode", set()) & d.get("selforg", set())
        if common:
            viable[pid] = sorted(common)
    return viable


def load_gif_frames(path: Path) -> np.ndarray:
    frames = [np.asarray(f) for f in iio.imiter(path)]
    arr = np.stack(frames, axis=0)
    if arr.ndim == 3:
        arr = arr[..., None].repeat(3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return arr


def annotate(img: Image.Image, label: str, font: ImageFont.FreeTypeFont) -> None:
    draw = ImageDraw.Draw(img)
    pad = 4
    bbox = draw.textbbox((0, 0), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rectangle((0, 0, tw + 2 * pad, th + 2 * pad), fill=(0, 0, 0))
    draw.text((pad, pad), label, fill=(255, 255, 255), font=font)


def build_grid_video(video_paths: list[Path], labels: list[str], out_path: Path,
                     cell_size: int, fps: int, gap: int = 2) -> None:
    cols = rows = 6
    assert len(video_paths) == rows * cols, f"need {rows*cols} clips, got {len(video_paths)}"

    print(f"  Loading {len(video_paths)} GIFs ...")
    clips = [load_gif_frames(p) for p in video_paths]
    n_frames = max(c.shape[0] for c in clips)

    looped = []
    for c in clips:
        if c.shape[0] < n_frames:
            rep = math.ceil(n_frames / c.shape[0])
            c = np.tile(c, (rep, 1, 1, 1))[:n_frames]
        looped.append(c)

    cell_h, cell_w = cell_size, cell_size
    grid_w = cols * cell_w + (cols - 1) * gap
    grid_h = rows * cell_h + (rows - 1) * gap
    if grid_w % 2:
        grid_w += 1
    if grid_h % 2:
        grid_h += 1
    print(f"  Composing {rows}x{cols} grid: {grid_w}x{grid_h}, {n_frames} frames @ {fps} fps")

    font = ImageFont.truetype(FONT_PATH, max(12, cell_size // 12))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        out_path, fps=fps, codec="libx264", quality=8,
        macro_block_size=1, ffmpeg_log_level="error",
    )
    try:
        for t in range(n_frames):
            canvas = Image.new("RGB", (grid_w, grid_h), (180, 180, 180))
            for idx in range(rows * cols):
                r, c = divmod(idx, cols)
                frame = looped[idx][t]
                im = Image.fromarray(frame)
                if im.size != (cell_w, cell_h):
                    im = im.resize((cell_w, cell_h), Image.BILINEAR)
                annotate(im, labels[idx], font)
                canvas.paste(im, (c * (cell_w + gap), r * (cell_h + gap)))
            writer.append_data(np.asarray(canvas))
            if (t + 1) % 100 == 0 or t + 1 == n_frames:
                print(f"    frame {t + 1}/{n_frames}")
    finally:
        writer.close()
    print(f"  Saved -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos-dir", required=True, type=Path)
    ap.add_argument("--out-prefix", required=True, type=Path,
                    help="MP4s are written as <prefix>_episode.mp4 and <prefix>_selforg.mp4")
    ap.add_argument("--n", type=int, default=36, help="cells (must be a square; default 36 = 6x6)")
    ap.add_argument("--cell-size", type=int, default=192)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    side = int(round(math.sqrt(args.n)))
    if side * side != args.n:
        raise SystemExit(f"--n must be a perfect square (got {args.n})")

    rng = random.Random(args.seed)

    viable = discover_combos(args.videos_dir)
    if len(viable) < args.n:
        raise SystemExit(f"need >= {args.n} viable params, found {len(viable)} in {args.videos_dir}")

    chosen_params = sorted(rng.sample(sorted(viable.keys()), args.n))
    selection: list[tuple[str, str, str]] = []  # (pid, ac, rt)
    for pid in chosen_params:
        ac, rt = rng.choice(viable[pid])
        selection.append((pid, ac, rt))

    # Persist the selection so the run is reproducible / inspectable.
    sel_path = args.out_prefix.parent / f"{args.out_prefix.name}_selection.txt"
    sel_path.parent.mkdir(parents=True, exist_ok=True)
    sel_path.write_text("\n".join(f"{pid}\tac{ac}\trt{rt}" for pid, ac, rt in selection) + "\n")
    print(f"Wrote selection -> {sel_path}")
    print(f"Selected {len(selection)} params; rt distribution:",
          {rt: sum(1 for _, _, r in selection if r == rt) for rt in sorted({r for _, _, r in selection})})

    labels = [f"{pid.replace('param', 'p')} rt{rt}" for pid, _, rt in selection]

    for vtype in VTYPES:
        paths = [args.videos_dir / f"{pid}_ac{ac}_rt{rt}_{vtype}.gif"
                 for pid, ac, rt in selection]
        for p in paths:
            if not p.exists():
                raise SystemExit(f"missing: {p}")
        out_path = args.out_prefix.parent / f"{args.out_prefix.name}_{vtype}.mp4"
        print(f"\n=== {vtype} ===")
        build_grid_video(paths, labels, out_path, args.cell_size, args.fps)


if __name__ == "__main__":
    main()
