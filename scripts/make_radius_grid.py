#!/usr/bin/env python3
"""Render a grid video from one R_<radius> folder under unseen_radii/videos.

Each cell shows one rule. We pick rules that have BOTH ``..._episode.gif`` and
``..._soliton.gif`` and tile them into a square grid (default 4x4).

Usage:
    python3 make_radius_grid.py \
        --radius-dir .../unseen_radii/videos/R_8 \
        --vtype episode \
        --out viz/unseen_radii_R8_grid_episode_4x4.mp4
"""
import argparse
import math
import re
from pathlib import Path

import imageio
import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
RULE_RE = re.compile(r"^(rule\d+)_")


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


def discover_rules(videos_dir: Path) -> list[str]:
    """Return sorted list of rule stems (without trailing _episode/_soliton.gif)
    that have BOTH variants."""
    by_stem: dict[str, set[str]] = {}
    for f in videos_dir.iterdir():
        if not f.name.endswith(".gif"):
            continue
        for vtype in ("episode", "soliton"):
            tail = f"_{vtype}.gif"
            if f.name.endswith(tail):
                stem = f.name[: -len(tail)]
                by_stem.setdefault(stem, set()).add(vtype)
                break
    return sorted(s for s, vs in by_stem.items() if {"episode", "soliton"} <= vs)


def rule_sort_key(stem: str) -> tuple[int, str]:
    m = RULE_RE.match(stem)
    return (int(m.group(1)[4:]) if m else 10**9, stem)


def short_label(stem: str) -> str:
    m = RULE_RE.match(stem)
    return m.group(1) if m else stem.split("_", 1)[0]


def build_grid(video_paths: list[Path], labels: list[str], out_path: Path,
               side: int, cell_size: int, fps: int, gap: int = 2) -> None:
    assert len(video_paths) == side * side, f"need {side*side} clips"
    print(f"  Loading {len(video_paths)} GIFs ...")
    clips = [load_gif_frames(p) for p in video_paths]
    n_frames = max(c.shape[0] for c in clips)

    looped = []
    for c in clips:
        if c.shape[0] < n_frames:
            rep = math.ceil(n_frames / c.shape[0])
            c = np.tile(c, (rep, 1, 1, 1))[:n_frames]
        looped.append(c)

    cell_h = cell_w = cell_size
    grid_w = side * cell_w + (side - 1) * gap
    grid_h = side * cell_h + (side - 1) * gap
    if grid_w % 2:
        grid_w += 1
    if grid_h % 2:
        grid_h += 1
    print(f"  Composing {side}x{side} grid: {grid_w}x{grid_h}, {n_frames} frames @ {fps} fps")

    font = ImageFont.truetype(FONT_PATH, max(14, cell_size // 12))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        out_path, fps=fps, codec="libx264", quality=8,
        macro_block_size=1, ffmpeg_log_level="error",
    )
    try:
        for t in range(n_frames):
            canvas = Image.new("RGB", (grid_w, grid_h), (180, 180, 180))
            for idx in range(side * side):
                r, c = divmod(idx, side)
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
    ap.add_argument("--radius-dir", required=True, type=Path,
                    help="e.g. .../unseen_radii/videos/R_8")
    ap.add_argument("--vtype", required=True, choices=["episode", "soliton"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--side", type=int, default=4, help="grid side (default 4 -> 4x4)")
    ap.add_argument("--cell-size", type=int, default=192)
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()

    n_cells = args.side * args.side
    stems = discover_rules(args.radius_dir)
    if len(stems) < n_cells:
        raise SystemExit(f"need >= {n_cells} rules with both ep+soliton in {args.radius_dir}, found {len(stems)}")

    chosen = sorted(stems, key=rule_sort_key)[:n_cells]
    paths = [args.radius_dir / f"{s}_{args.vtype}.gif" for s in chosen]
    for p in paths:
        if not p.exists():
            raise SystemExit(f"missing: {p}")
    labels = [short_label(s) for s in chosen]

    sel_path = args.out.parent / f"{args.out.stem}_rules.txt"
    sel_path.parent.mkdir(parents=True, exist_ok=True)
    sel_path.write_text("\n".join(chosen) + "\n")

    build_grid(paths, labels, args.out, args.side, args.cell_size, args.fps)


if __name__ == "__main__":
    main()
