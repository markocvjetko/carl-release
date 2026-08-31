#!/usr/bin/env python3
"""Render a 3x7 video grid sampling one soliton per novel-rule directory.

Rows are R values (10, 14, 18); columns are kernel indices (0, 1, 4, 5, 6, 7, 8).
For each (R, k) cell we randomly pick one ``soliton_mu*_sigma*.gif`` from the
rule's videos tree (across all rt subdirs). Each cell is annotated with the
rule key (R, k, beta sequence) and the mu/sigma of the sampled run.

Usage:
    python3 make_novel_rules_grid.py \
        --root .../all-eval-old/results/fresh_parody \
        --out  viz/novel_rules_solitons_3x7.mp4
"""
import argparse
import math
import random
import re
from pathlib import Path
from typing import NamedTuple

import imageio
import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class Candidate(NamedTuple):
    R: int
    k: int
    beta: str
    mu: float
    sigma: float
    rt: float
    path: Path

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

ROWS_R = [10, 14, 18]
COLS_K = [0, 1, 4, 5, 6, 7, 8]
DIR_RE = re.compile(r"^novel_rules_R(\d+)_k(\d+)_b(.+)$")
GIF_RE = re.compile(r"^soliton_mu([0-9.]+)_sigma([0-9.]+)\.gif$")


def find_rule_dir(root: Path, R: int, k: int) -> Path:
    matches = [p for p in root.iterdir() if p.is_dir()
               and (m := DIR_RE.match(p.name)) and int(m.group(1)) == R and int(m.group(2)) == k]
    if not matches:
        raise SystemExit(f"no rule dir for R={R} k={k} in {root}")
    if len(matches) > 1:
        raise SystemExit(f"ambiguous rule dirs for R={R} k={k}: {[p.name for p in matches]}")
    return matches[0]


def collect_solitons(rule_dir: Path) -> list[Path]:
    return sorted((rule_dir / "videos").glob("rt*_ac*/soliton_mu*_sigma*.gif"))


def load_gif_frames(path: Path) -> np.ndarray:
    frames = [np.asarray(f) for f in iio.imiter(path)]
    arr = np.stack(frames, axis=0)
    if arr.ndim == 3:
        arr = arr[..., None].repeat(3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return arr


def measure_label_height(lines: list[str], font: ImageFont.FreeTypeFont,
                          pad: int = 4, line_gap: int = 2) -> int:
    tmp = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(tmp)
    line_h = 0
    for ln in lines:
        bbox = draw.textbbox((0, 0), ln, font=font)
        line_h = max(line_h, bbox[3] - bbox[1])
    return line_h * len(lines) + 2 * pad + (len(lines) - 1) * line_gap


def render_caption(width: int, height: int, lines: list[str],
                   font: ImageFont.FreeTypeFont, pad: int = 4,
                   line_gap: int = 2) -> Image.Image:
    img = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    line_h = 0
    for ln in lines:
        bbox = draw.textbbox((0, 0), ln, font=font)
        line_h = max(line_h, bbox[3] - bbox[1])
    y = pad
    for ln in lines:
        draw.text((pad, y), ln, fill=(255, 255, 255), font=font)
        y += line_h + line_gap
    return img


def build_grid(video_paths: list[Path], labels: list[list[str]], out_path: Path,
               rows: int, cols: int, cell_size: int, fps: int, gap: int = 2) -> None:
    assert len(video_paths) == rows * cols
    print(f"Loading {len(video_paths)} GIFs ...")
    clips = [load_gif_frames(p) for p in video_paths]
    n_frames = max(c.shape[0] for c in clips)

    looped = []
    for c in clips:
        if c.shape[0] < n_frames:
            rep = math.ceil(n_frames / c.shape[0])
            c = np.tile(c, (rep, 1, 1, 1))[:n_frames]
        looped.append(c)

    cell_h = cell_w = cell_size
    font = ImageFont.truetype(FONT_PATH, max(14, cell_size // 14))
    caption_h = max(measure_label_height(lbls, font) for lbls in labels)
    block_h = cell_h + caption_h  # video + caption banner per cell

    grid_w = cols * cell_w + (cols - 1) * gap
    grid_h = rows * block_h + (rows - 1) * gap
    if grid_w % 2:
        grid_w += 1
    if grid_h % 2:
        grid_h += 1
    print(f"Composing {rows}x{cols} grid: {grid_w}x{grid_h}, {n_frames} frames @ {fps} fps "
          f"(cell {cell_w}x{cell_h}, caption {caption_h}px)")

    # Caption banners are static — render once.
    captions = [render_caption(cell_w, caption_h, lbls, font) for lbls in labels]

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
                x = c * (cell_w + gap)
                y = r * (block_h + gap)
                canvas.paste(im, (x, y))
                canvas.paste(captions[idx], (x, y + cell_h))
            writer.append_data(np.asarray(canvas))
            if (t + 1) % 100 == 0 or t + 1 == n_frames:
                print(f"  frame {t + 1}/{n_frames}")
    finally:
        writer.close()
    print(f"Saved -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path,
                    help="dir containing novel_rules_R*_k*_b* subdirs")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cell-size", type=int, default=224)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows, cols = len(ROWS_R), len(COLS_K)

    # Build candidate pools per (R, k).
    pools: dict[tuple[int, int], list[Candidate]] = {}
    for R in ROWS_R:
        for k in COLS_K:
            rule_dir = find_rule_dir(args.root, R, k)
            beta_str = DIR_RE.match(rule_dir.name).group(3)
            cands: list[Candidate] = []
            for p in collect_solitons(rule_dir):
                mg = GIF_RE.match(p.name)
                if not mg:
                    continue
                rt = float(p.parent.name.split("_")[0].replace("rt", ""))
                cands.append(Candidate(R, k, beta_str, float(mg.group(1)), float(mg.group(2)), rt, p))
            if not cands:
                raise SystemExit(f"no soliton gifs under {rule_dir}/videos")
            pools[(R, k)] = cands

    # Normalisation ranges across the whole pool.
    all_cands = [c for cs in pools.values() for c in cs]
    mus = np.array([c.mu for c in all_cands]); sigmas = np.array([c.sigma for c in all_cands]); rts = np.array([c.rt for c in all_cands])
    def norm(c: Candidate) -> np.ndarray:
        return np.array([
            (c.mu - mus.min()) / max(np.ptp(mus), 1e-9),
            (c.sigma - sigmas.min()) / max(np.ptp(sigmas), 1e-9),
            (c.rt - rts.min()) / max(np.ptp(rts), 1e-9),
        ])

    # Max-min greedy diversity over cell order: pick each cell's candidate so it
    # is farthest (in normalised (mu, sigma, rt)) from already-chosen samples.
    cell_order = [(R, k) for R in ROWS_R for k in COLS_K]
    rng.shuffle(cell_order)
    chosen: dict[tuple[int, int], Candidate] = {}
    chosen_vecs: list[np.ndarray] = []
    for cell in cell_order:
        cands = pools[cell]
        if not chosen_vecs:
            pick = rng.choice(cands)
        else:
            best, best_score = None, -1.0
            for c in cands:
                v = norm(c)
                d = min(float(np.linalg.norm(v - cv)) for cv in chosen_vecs)
                if d > best_score:
                    best, best_score = c, d
            pick = best
        chosen[cell] = pick
        chosen_vecs.append(norm(pick))

    # Emit in canonical row-major order (rows = R, cols = k).
    paths: list[Path] = []
    labels: list[list[str]] = []
    selection_lines: list[str] = []
    for R in ROWS_R:
        for k in COLS_K:
            c = chosen[(R, k)]
            paths.append(c.path)
            labels.append([
                f"R{R} k{k}",
                f"b={c.beta.replace('_', ',')}",
                f"μ={c.mu:.3f} σ={c.sigma:.4f}",
                f"rt{c.rt:g}",
            ])
            selection_lines.append(f"R{R}\tk{k}\tb={c.beta}\t{c.path.relative_to(args.root)}")

    sel_path = args.out.parent / f"{args.out.stem}_selection.txt"
    sel_path.parent.mkdir(parents=True, exist_ok=True)
    sel_path.write_text("\n".join(selection_lines) + "\n")
    print(f"Wrote selection -> {sel_path}")

    build_grid(paths, labels, args.out, rows, cols, args.cell_size, args.fps)


if __name__ == "__main__":
    main()
