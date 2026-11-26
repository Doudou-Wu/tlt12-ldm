"""Grid GIF of frame-by-frame generations: one labelled row per setting, one column per sequence.

Reads the codes saved by eval_frame_by_frame.py, so nothing is regenerated.

Example:
    python scripts/make_frame_by_frame_grid.py \
        --codes outputs/frame_by_frame/step_060000/step_060000_codes.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from tlt12ldm.latents import decode_codes, denormalize_codes, load_vae
from tlt12ldm.visualize import save_gif


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Labelled grid GIF of frame-by-frame generations.")
    parser.add_argument("--codes", type=Path, required=True)
    parser.add_argument("--stats", type=Path, default=Path("data/codes_rpl/code_stats.pt"))
    parser.add_argument("--sequences", type=int, nargs="*", default=None,
                        help="sequence indices; default: the first of every class")
    parser.add_argument("--per-class", type=int, default=25)
    parser.add_argument("--label-width", type=int, default=110)
    parser.add_argument("--out", type=Path, default=None, help="default: grid.gif next to --codes")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def load_font(size: int) -> ImageFont.ImageFont:
    """Pillow's built-in font at the given size (older Pillow versions only have one size)."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def label_column(labels: list[str], row_height: int, width: int, font_size: int = 16) -> torch.Tensor:
    """White strip with one centred label per row: [3, len(labels) * row_height, width] in [0, 1]."""
    image = Image.new("RGB", (width, row_height * len(labels)), "white")
    draw = ImageDraw.Draw(image)
    font = load_font(font_size)
    for i, text in enumerate(labels):
        centre = (width // 2, i * row_height + row_height // 2)
        draw.multiline_text(centre, text, fill="black", font=font, anchor="mm", align="center")
    return torch.from_numpy(np.asarray(image)).permute(2, 0, 1).float() / 255


@torch.no_grad()
def main() -> None:
    args = parse_args()
    data = torch.load(args.codes)
    settings = [k for k in data if k != "idx"]              # saved order: real, RPL indep, ...
    stats = torch.load(args.stats)
    mean, std = stats["mean"].to(args.device), stats["std"].to(args.device)
    vae = load_vae(args.device)

    num_sequences = len(data["idx"])
    seqs = args.sequences if args.sequences else list(range(0, num_sequences, args.per_class))

    rows = []
    for name in settings:
        videos = [decode_codes(vae, denormalize_codes(data[name][i].float().to(args.device), mean, std))
                  for i in seqs]                             # each [T, 3, H, W]
        rows.append(torch.cat(videos, dim=3))                # side by side: [T, 3, H, cols*W]
    grid = torch.cat(rows, dim=2).clamp(0, 1).cpu()          # stacked: [T, 3, rows*H, cols*W]

    t, _, height, _ = grid.shape
    labels = label_column([name.replace(" ", "\n") for name in settings],
                          height // len(settings), args.label_width)
    grid = torch.cat([labels.expand(t, -1, -1, -1), grid], dim=3)

    out = args.out or args.codes.with_name("grid.gif")
    save_gif(grid, out)
    print(f"wrote {out}: {len(settings)} rows x {len(seqs)} sequences")


if __name__ == "__main__":
    main()