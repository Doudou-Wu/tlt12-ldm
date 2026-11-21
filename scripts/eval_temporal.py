"""Temporal consistency of the clip model.

300 generated 32-frame sequences (25 per class) from a sliding 16-frame window with 8 frames
of overlap, in two settings: class only, and velocity-controlled. The probe reads object,
class and factors from every frame. Real val sequences give the probe's noise floor.

Velocity protocol (not specified in the guide): u0 ~ U[0, 1] for every factor; one random
factor moves with |v| ~ U[0.25, 1] and a random sign; the other nine stay frozen.

Example:
    python scripts/eval_temporal.py --checkpoint outputs/clip/step_160000.pt
"""

import argparse
import json
from pathlib import Path

import torch

from tlt12ldm.conditioning import NUM_CLASSES, NUM_FACTORS
from tlt12ldm.latents import decode_codes, denormalize_codes, load_vae, normalize_codes
from tlt12ldm.probe import Probe, factor_targets
from tlt12ldm.sequences import generate_sequences, trajectory_from_velocity
from tlt12ldm.temporal_metrics import (
    class_accuracy, frozen_drift, jerk, object_consistency, object_switch_rate,
    probe_sequences, trajectory_error,
)
from tlt12ldm.unet import UNet
from tlt12ldm.visualize import save_gif

METRICS = ["class_acc", "consistency", "switches", "jerk", "frozen_drift", "trajectory_error"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Temporal consistency of the clip model.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--probe", type=Path, default=Path("outputs/probe/probe.pt"))
    parser.add_argument("--val-codes", type=Path, default=Path("data/codes/val.pt"))
    parser.add_argument("--stats", type=Path, default=Path("data/codes/code_stats.pt"))
    parser.add_argument("--out", type=Path, default=Path("outputs/temporal_eval"))
    parser.add_argument("--per-class", type=int, default=25)
    parser.add_argument("--batch", type=int, default=50, help="sequences generated at once")
    parser.add_argument("--guidance", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--num-gifs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def random_velocity_requests(num: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """u0 ~ U[0, 1]; one random factor per sequence moves with |v| ~ U[0.25, 1], random sign."""
    u0 = torch.rand(num, NUM_FACTORS, generator=generator)
    moving = torch.randint(NUM_FACTORS, (num,), generator=generator)
    speed = 0.25 + 0.75 * torch.rand(num, generator=generator)
    sign = torch.where(torch.rand(num, generator=generator) < 0.5, -1.0, 1.0)
    velocity = torch.zeros(num, NUM_FACTORS)
    velocity[torch.arange(num), moving] = speed * sign
    return u0, velocity


def generate_in_batches(model, class_id, factors, mask, args, generator) -> torch.Tensor:
    return torch.cat([
        generate_sequences(model, c, f, m, num_steps=args.steps, guidance=args.guidance, generator=generator)
        for c, f, m in zip(class_id.split(args.batch), factors.split(args.batch), mask.split(args.batch))
    ])


def summarize(name, probe, codes, class_id, velocity=None, target=None) -> dict:
    features, class_pred, object_pred = probe_sequences(probe, codes)
    row = {
        "setting": name,
        "class_acc": class_accuracy(class_pred, class_id),
        "consistency": object_consistency(object_pred),
        "switches": object_switch_rate(object_pred),
        "jerk": jerk(features),
    }
    if velocity is not None:
        row["frozen_drift"] = frozen_drift(features, velocity)
        row["trajectory_error"] = trajectory_error(features, factor_targets(target), velocity)
    return row


def save_gifs(vae, codes, mean, std, out_dir: Path, name: str, count: int) -> None:
    for i in range(count):
        images = decode_codes(vae, denormalize_codes(codes[i], mean, std))      # [32, 3, 128, 128]
        save_gif(images, out_dir / f"{name}_{i:02d}.gif")


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = args.device
    args.out.mkdir(parents=True, exist_ok=True)

    model = UNet(temporal=True).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device)["ema"]["model"])
    model.eval()
    probe = Probe().to(device)
    probe.load_state_dict(torch.load(args.probe, map_location=device)["model"])
    probe.eval()
    stats = torch.load(args.stats)
    mean, std = stats["mean"].to(device), stats["std"].to(device)
    vae = load_vae(device)
    val = torch.load(args.val_codes)
    generator = torch.Generator().manual_seed(args.seed)

    class_id = torch.arange(NUM_CLASSES).repeat_interleave(args.per_class).to(device)     # [300]
    n = len(class_id)
    rows = []

    # Noise floor: real val sequences, the first `per_class` of each class.
    idx = torch.cat([(val["class_id"] == c).nonzero().flatten()[:args.per_class] for c in range(NUM_CLASSES)])
    real = normalize_codes(val["codes"][idx].to(device), mean, std)
    rows.append(summarize("real val", probe, real, val["class_id"][idx].to(device)))

    # Class only: no factor information.
    codes = generate_in_batches(model, class_id, torch.zeros(n, 32, NUM_FACTORS, device=device),
                                torch.zeros(n, NUM_FACTORS, device=device), args, generator)
    rows.append(summarize("class only", probe, codes, class_id))
    save_gifs(vae, codes, mean, std, args.out, "class_only", args.num_gifs)

    # Velocity-controlled: full trajectories from velocity requests.
    u0, velocity = random_velocity_requests(n, generator)
    u0, velocity = u0.to(device), velocity.to(device)
    target = trajectory_from_velocity(u0, velocity)
    codes = generate_in_batches(model, class_id, target, torch.ones(n, NUM_FACTORS, device=device),
                                args, generator)
    rows.append(summarize("velocity", probe, codes, class_id, velocity, target))
    save_gifs(vae, codes, mean, std, args.out, "velocity", args.num_gifs)

    print(f"{'setting':<12}" + "".join(f"{k:>18}" for k in METRICS))
    for row in rows:
        print(f"{row['setting']:<12}" + "".join(
            f"{row[k]:>18.4f}" if k in row else f"{'-':>18}" for k in METRICS))
    with open(args.out / f"{args.checkpoint.stem}.json", "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()