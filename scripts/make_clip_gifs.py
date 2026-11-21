"""Save real vs. generated 16-frame clips as GIFs (real on the left, generated on the right).

Example:
    python scripts/make_clip_gifs.py --checkpoint outputs/clip/last.pt --num-clips 4
"""

import argparse
from pathlib import Path

import torch

from tlt12ldm.conditioning import build_clip_condition, null_condition
from tlt12ldm.diffusion import ddim_sample
from tlt12ldm.latents import decode_codes, denormalize_codes, load_vae
from tlt12ldm.unet import UNet
from tlt12ldm.visualize import save_gif


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real vs. generated clips as GIFs.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--val-codes", type=Path, default=Path("data/codes/val.pt"))
    parser.add_argument("--stats", type=Path, default=Path("data/codes/code_stats.pt"))
    parser.add_argument("--out", type=Path, default=Path("outputs/gifs"))
    parser.add_argument("--num-clips", type=int, default=4)
    parser.add_argument("--start", type=int, default=0, help="first val sequence to use")
    parser.add_argument("--clip-len", type=int, default=16)
    parser.add_argument("--guidance", type=float, default=2.0)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = args.device

    model = UNet(temporal=True).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device)["ema"]["model"])
    model.eval()
    stats = torch.load(args.stats)
    mean, std = stats["mean"].to(device), stats["std"].to(device)
    val = torch.load(args.val_codes)
    vae = load_vae(device)

    n, length = args.num_clips, args.clip_len
    idx = torch.arange(args.start, args.start + n)
    cond = build_clip_condition(val["class_id"][idx].to(device), val["factors"][idx, :length].to(device), drop=False)
    codes = ddim_sample(
        model, cond, null_condition(n * length, device), shape=(n * length, 4, 16, 16),
        num_steps=50, guidance=args.guidance, generator=torch.Generator().manual_seed(args.seed),
        device=device, num_frames=length,
    )
    fake = decode_codes(vae, denormalize_codes(codes, mean, std)).view(n, length, 3, 128, 128)
    real = decode_codes(vae, val["codes"][idx, :length].flatten(0, 1).float()).view(n, length, 3, 128, 128)

    args.out.mkdir(parents=True, exist_ok=True)
    tag = args.checkpoint.stem
    for i in range(n):
        side_by_side = torch.cat([real[i], fake[i]], dim=-1)          # [T, 3, H, 2W]
        save_gif(side_by_side, args.out / f"{tag}_val{idx[i].item():05d}.gif", fps=args.fps)
    print(f"saved {n} GIFs to {args.out}")


if __name__ == "__main__":
    main()