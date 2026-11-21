"""Real vs. generated 32-frame sequences as GIF grids: real on top, generated below.

Modes:
    gt        class + the real sequence's per-frame factors (all 10 given)
    class     class only
    continue  like gt, plus the first --prefix real frames as clean context

Example:
    python scripts/make_comparison_gifs.py --checkpoint outputs/clip/step_160000.pt --mode gt --num-gifs 5
"""

import argparse
from pathlib import Path

import torch

from tlt12ldm.conditioning import NUM_FACTORS
from tlt12ldm.latents import decode_codes, denormalize_codes, load_vae, normalize_codes
from tlt12ldm.sequences import generate_sequences
from tlt12ldm.unet import UNet
from tlt12ldm.visualize import save_gif


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real vs. generated sequences as GIF grids.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=["gt", "class", "continue"], default="gt")
    parser.add_argument("--prefix", type=int, default=8, help="real frames given in 'continue' mode")
    parser.add_argument("--num-gifs", type=int, default=5)
    parser.add_argument("--per-gif", type=int, default=8)
    parser.add_argument("--start", type=int, default=0, help="first val sequence")
    parser.add_argument("--val-codes", type=Path, default=Path("data/codes/val.pt"))
    parser.add_argument("--stats", type=Path, default=Path("data/codes/code_stats.pt"))
    parser.add_argument("--out", type=Path, default=Path("outputs/comparison_gifs"))
    parser.add_argument("--guidance", type=float, default=2.0)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def video_row(images: torch.Tensor) -> torch.Tensor:
    """[N, T, 3, H, W] -> [T, 3, H, N*W]: N videos side by side."""
    n, t, c, h, w = images.shape
    return images.permute(1, 2, 3, 0, 4).reshape(t, c, h, n * w)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = args.device

    model = UNet(temporal=True).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device)["ema"]["model"])
    model.eval()
    stats = torch.load(args.stats)
    mean, std = stats["mean"].to(device), stats["std"].to(device)
    vae = load_vae(device)
    val = torch.load(args.val_codes)
    generator = torch.Generator().manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    for page in range(args.num_gifs):
        idx = torch.arange(args.start + page * args.per_gif, args.start + (page + 1) * args.per_gif)
        n = len(idx)
        class_id = val["class_id"][idx].to(device)
        real = normalize_codes(val["codes"][idx].to(device), mean, std)            # [N, 32, 4, 16, 16]
        num_frames = real.shape[1]

        if args.mode == "class":
            factors = torch.zeros(n, num_frames, NUM_FACTORS, device=device)
            mask = torch.zeros(n, NUM_FACTORS, device=device)
        else:
            factors = val["factors"][idx].to(device)
            mask = torch.ones(n, NUM_FACTORS, device=device)
        prefix = real[:, :args.prefix] if args.mode == "continue" else None

        fake = generate_sequences(model, class_id, factors, mask, guidance=args.guidance,
                                  generator=generator, prefix=prefix)

        def to_images(codes: torch.Tensor) -> torch.Tensor:
            images = decode_codes(vae, denormalize_codes(codes.flatten(0, 1), mean, std))
            return images.view(n, num_frames, *images.shape[1:])

        grid = torch.cat([video_row(to_images(real)), video_row(to_images(fake))], dim=2)   # stack rows
        path = args.out / f"{args.checkpoint.stem}_{args.mode}_val{idx[0].item():05d}.gif"
        save_gif(grid, path, fps=args.fps)
        print(f"saved {path}")


if __name__ == "__main__":
    main()