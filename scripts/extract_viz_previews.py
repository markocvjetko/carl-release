"""Extract a middle frame preview from each sample mp4 for IDE inspection."""

import os
import imageio.v2 as imageio

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "viz")

for name in ("mass_env_sample", "steering_env_sample", "maze_env_sample"):
    mp4_path = os.path.join(OUT_DIR, f"{name}.mp4")
    reader = imageio.get_reader(mp4_path)
    n_frames = reader.count_frames()
    idx = n_frames // 2
    reader.set_image_index(idx)
    frame = reader.get_next_data()
    png_path = os.path.join(OUT_DIR, f"{name}_preview.png")
    imageio.imwrite(png_path, frame)
    print(f"  wrote {png_path} (frame {idx}/{n_frames})")
