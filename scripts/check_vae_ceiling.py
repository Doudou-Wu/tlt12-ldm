"""Measure the VAE reconstruction ceiling (PSNR, LPIPS, FID) on TLT12 frames.

Example:
    python scripts/check_vae_ceiling.py --tlt12-root data/TLT12
"""

import argparse
from pathlib import Path

import lpips
import torch
from torchvision.utils import save_image
from tqdm import tqdm

from tlt12ldm.data import SPLITS, make_split_loader
from tlt12ldm.latents import decode_codes, encode_images, load_vae, to_vae_range
from tlt12ldm.metrics import fid_from_features, inception_features, load_inception, psnr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VAE reconstruction ceiling on TLT12.")
    parser.add_argument("--tlt12-root", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--num-frames", type=int, default=10_000, help="one random frame per sequence")
    parser.add_argument("--batch-size", type=int, default=64, help="sequences per batch")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/vae_ceiling"))
    parser.add_argument("--codes", type=Path, default=None,
                        help="also decode stored codes (e.g. data/codes/val.pt) and report their FID")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generator = torch.Generator().manual_seed(args.seed)

    vae = load_vae(args.device)
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(args.device).eval()
    inception = load_inception(args.device)
    loader = make_split_loader(args.tlt12_root, args.split, args.batch_size, args.num_workers)

    psnr_values, lpips_values, real_features, rec_features = [], [], [], []
    num_done = 0
    with tqdm(total=args.num_frames, desc="frames") as bar:
        for batch in loader:
            frames = batch["frames"]                              # [B, T, 3, H, W]
            b, t = frames.shape[:2]
            idx = torch.randint(t, (b,), generator=generator)
            real = frames[torch.arange(b), idx]                   # [B, 3, H, W]
            real = real[: args.num_frames - num_done].to(args.device)

            rec = decode_codes(vae, encode_images(vae, real))     # [B, 3, H, W] in [0, 1]

            psnr_values.append(psnr(rec, real).cpu())
            with torch.no_grad():
                lpips_values.append(lpips_fn(to_vae_range(rec), to_vae_range(real)).flatten().cpu())
            real_features.append(inception_features(inception, real, args.device))
            rec_features.append(inception_features(inception, rec, args.device))

            if num_done == 0:
                args.out.mkdir(parents=True, exist_ok=True)
                save_image(torch.cat([real[:8], rec[:8]]), args.out / "real_vs_rec.png", nrow=8)

            num_done += len(real)
            bar.update(len(real))
            if num_done >= args.num_frames:
                break

    if num_done < args.num_frames:
        print(f"warning: split only had {num_done} sequences, FID is not comparable to 10k")

    fid = fid_from_features(torch.cat(real_features), torch.cat(rec_features))
    print(f"frames: {num_done}")
    print(f"PSNR : {torch.cat(psnr_values).mean():.2f} dB   (guide: 38.5)")
    print(f"LPIPS: {torch.cat(lpips_values).mean():.4f}     (guide: 0.014)")
    print(f"FID  : {fid:.2f}         (guide: 4.26)")

    if args.codes is not None:
        stored = torch.load(args.codes)["codes"]                  # [N, 32, 4, 16, 16] fp16
        n = min(args.num_frames, len(stored))
        idx = torch.randint(stored.shape[1], (n,), generator=generator)
        picked = stored[torch.arange(n), idx]                     # [n, 4, 16, 16]

        stored_features = []
        for i, chunk in enumerate(picked.split(256)):
            images = decode_codes(vae, chunk.float())
            stored_features.append(inception_features(inception, images, args.device))
            if i == 0:
                save_image(images[:16], args.out / "decoded_stored_codes.png", nrow=8)

        fid_stored = fid_from_features(torch.cat(real_features), torch.cat(stored_features))
        print(f"FID of stored codes: {fid_stored:.2f}   (should be close to the FID above)")


if __name__ == "__main__":
    main()