"""Frame-model FID (guide section 8): class-conditional samples vs. real val frames.

10k real frames (one random frame per val sequence); each generated frame uses the
class of the real frame it is compared with, guidance 2, 50 DDIM steps, EMA weights.

Example:
    python scripts/eval_frame_fid.py --tlt12-root data/TLT12 \
        --checkpoints outputs/frame/step_020000.pt outputs/frame/step_080000.pt
"""

import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image
from tqdm import tqdm

from tlt12ldm.conditioning import class_only_condition, null_condition
from tlt12ldm.data import load_class_index, make_split_loader
from tlt12ldm.diffusion import ddim_sample
from tlt12ldm.latents import decode_codes, denormalize_codes, load_vae
from tlt12ldm.metrics import fid_from_features, inception_features, load_inception
from tlt12ldm.unet import UNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FID of frame-model checkpoints.")
    parser.add_argument("--tlt12-root", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--stats", type=Path, default=Path("data/codes/code_stats.pt"))
    parser.add_argument("--ref-cache", type=Path, default=Path("outputs/fid_ref_val.pt"))
    parser.add_argument("--num-frames", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--guidance", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temporal", action="store_true", help="checkpoints come from the clip model")
    return parser.parse_args()


@torch.no_grad()
def reference_set(args: argparse.Namespace, inception) -> dict[str, torch.Tensor]:
    """Inception features and class ids of one random frame per val sequence (cached on disk)."""
    if args.ref_cache.exists():
        print(f"loading reference set from {args.ref_cache}")
        return torch.load(args.ref_cache)

    class_index = load_class_index(args.tlt12_root)
    loader = make_split_loader(args.tlt12_root, "val", 64, args.num_workers)
    generator = torch.Generator().manual_seed(args.seed)
    features, class_ids, done = [], [], 0
    with tqdm(total=args.num_frames, desc="reference") as bar:
        for batch in loader:
            frames = batch["frames"]                                   # [B, T, 3, H, W]
            b, t = frames.shape[:2]
            take = min(b, args.num_frames - done)
            idx = torch.randint(t, (b,), generator=generator)
            real = frames[torch.arange(b), idx][:take]
            features.append(inception_features(inception, real, args.device))
            class_ids.append(torch.tensor([class_index[s] for s in batch["synset_id"][:take]]))
            done += take
            bar.update(take)
            if done >= args.num_frames:
                break

    ref = {"features": torch.cat(features), "class_id": torch.cat(class_ids)}
    args.ref_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ref, args.ref_cache)
    return ref


def load_ema_unet(path: Path, device: str, temporal: bool = False) -> UNet:
    """UNet with the EMA weights of a training checkpoint, in eval mode."""
    state = torch.load(path, map_location=device)
    model = UNet(temporal=temporal).to(device)
    model.load_state_dict(state["ema"]["model"])
    return model.eval()


@torch.no_grad()
def generated_features(model, class_ids, vae, inception, mean, std, args, preview_path: Path) -> torch.Tensor:
    """Sample one frame per class id and return Inception features [N, 2048]."""
    generator = torch.Generator().manual_seed(args.seed)       # same noise for every checkpoint
    features = []
    for i, cls in enumerate(tqdm(class_ids.split(args.batch_size), desc="sampling")):
        cls = cls.to(args.device)
        n = len(cls)
        codes = ddim_sample(
            model, class_only_condition(cls), null_condition(n, args.device),
            shape=(n, 4, 16, 16), num_steps=args.steps, guidance=args.guidance,
            generator=generator, device=args.device,
        )
        images = decode_codes(vae, denormalize_codes(codes, mean, std))
        features.append(inception_features(inception, images, args.device))
        if i == 0:
            save_image(images[:32], preview_path, nrow=8)
    return torch.cat(features)


def main() -> None:
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    inception = load_inception(args.device)
    ref = reference_set(args, inception)
    stats = torch.load(args.stats)
    mean, std = stats["mean"].to(args.device), stats["std"].to(args.device)
    vae = load_vae(args.device)

    for ckpt in args.checkpoints:
        model = load_ema_unet(ckpt, args.device, args.temporal)
        preview = ckpt.with_name(f"{ckpt.stem}_fid_samples.png")
        features = generated_features(model, ref["class_id"], vae, inception, mean, std, args, preview)
        fid = fid_from_features(ref["features"], features)
        print(f"{ckpt.name}: FID {fid:.2f}", flush=True)
        with open(ckpt.parent / "fid.csv", "a") as f:
            f.write(f"{ckpt.name},{args.guidance},{args.steps},{len(features)},{fid:.4f}\n")


if __name__ == "__main__":
    main()