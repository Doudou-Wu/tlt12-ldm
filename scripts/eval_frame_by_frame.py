"""Frame-by-frame generation of 32-frame sequences with single-frame models.

Every frame t of a real val sequence is generated on its own from its condition only: the RPL
representation c_t, or the true class and factors. With independent noise, anything stable over
time must come from the conditions; with shared noise per sequence, the noise holds the rest.
Both models get the same noise. The probe reads class, object and factors from every frame.

Example:
    python scripts/eval_frame_by_frame.py --rpl-checkpoint outputs/frame_rpl/step_080000.pt
"""

import argparse
import json
from pathlib import Path

import torch

from tlt12ldm.conditioning import (
    NUM_CLASSES, build_condition, factor_feature_columns, null_condition,
    null_representation_condition, representation_condition, FACTOR_NAMES,
)
from tlt12ldm.latents import decode_codes, denormalize_codes, load_vae, normalize_codes
from tlt12ldm.probe import Probe, factor_targets
from tlt12ldm.sequences import generate_frame_by_frame, sequence_noise
from tlt12ldm.temporal_metrics import (
    class_accuracy, jerk, object_consistency, object_switch_rate, probe_sequences,
)
from tlt12ldm.training import load_ema_frame_model
from tlt12ldm.visualize import save_gif

METRICS = ["class_acc", "object_acc", "consistency", "switches", "jerk", "track_err"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Frame-by-frame generation with frame models.")
    parser.add_argument("--rpl-checkpoint", type=Path, required=True)
    parser.add_argument("--gt-checkpoint", type=Path, default=Path("outputs/frame/step_080000.pt"))
    parser.add_argument("--probe", type=Path, default=Path("outputs/probe/probe.pt"))
    parser.add_argument("--val-codes", type=Path, default=Path("data/codes_rpl/val.pt"))
    parser.add_argument("--val-rpl", type=Path, default=Path("data/codes_rpl/val_rpl.pt"))
    parser.add_argument("--stats", type=Path, default=Path("data/codes_rpl/code_stats.pt"))
    parser.add_argument("--out", type=Path, default=Path("outputs/frame_by_frame"))
    parser.add_argument("--per-class", type=int, default=25)
    parser.add_argument("--chunk-size", type=int, default=512, help="frames sampled at once")
    parser.add_argument("--guidance", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def summarize(name: str, probe, codes, class_id, object_id, factors) -> dict:
    """Probe-based metrics of sequences [B, T, 4, H, W] against the true labels."""
    features, class_pred, object_pred = probe_sequences(probe, codes)
    targets = factor_targets(factors)                                     # [B, T, 14]
    error = (features - targets).abs()
    object_correct = (object_pred == object_id[:, None]).float()          # [B, T]
    row = {
        "setting": name,
        "class_acc": class_accuracy(class_pred, class_id),
        "object_acc": object_correct.mean().item(),
        "consistency": object_consistency(object_pred),
        "switches": object_switch_rate(object_pred),
        "jerk": jerk(features),
        "track_err": error.mean().item(),
        "object_acc_per_t": object_correct.mean(0).tolist(),
    }
    for k, cols in enumerate(factor_feature_columns()):
        row[f"track_err_{FACTOR_NAMES[k]}"] = error[..., cols].mean().item()
    return row


def save_comparison_gifs(vae, rows: dict[str, torch.Tensor], mean, std, seqs, out_dir: Path) -> None:
    """One GIF per sequence index, the settings stacked vertically in the order of `rows`."""
    for i in seqs:
        frames = [decode_codes(vae, denormalize_codes(codes[i], mean, std)) for codes in rows.values()]
        save_gif(torch.cat(frames, dim=2), out_dir / f"seq_{i:03d}.gif")       # [T, 3, rows*H, W]


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = args.device
    args.out.mkdir(parents=True, exist_ok=True)

    rpl_model, _ = load_ema_frame_model(args.rpl_checkpoint, device)
    gt_model, _ = load_ema_frame_model(args.gt_checkpoint, device)
    probe = Probe().to(device)
    probe.load_state_dict(torch.load(args.probe, map_location=device)["model"])
    probe.eval()
    stats = torch.load(args.stats)
    mean, std = stats["mean"].to(device), stats["std"].to(device)
    vae = load_vae(device)

    val = torch.load(args.val_codes, mmap=True)
    rpl = torch.load(args.val_rpl, mmap=True)
    if val["seq_key"] != rpl["seq_key"]:
        raise ValueError(f"{args.val_rpl} is not aligned with {args.val_codes}")
    idx = torch.cat([(val["class_id"] == c).nonzero().flatten()[:args.per_class] for c in range(NUM_CLASSES)])
    class_id = val["class_id"][idx].to(device)                      # [B]
    object_id = val["object_id"][idx].to(device)
    factors = val["factors"][idx].float().to(device)                # [B, T, 10]
    representation = rpl["c"][idx].float().to(device)               # [B, T, 256]
    b, t = factors.shape[:2]

    # Per-frame conditions, frames of a sequence contiguous.
    conditions = {
        "RPL": (representation_condition(representation.flatten(0, 1), drop=False),
                null_representation_condition(b * t, device), rpl_model),
        "GT": (build_condition(class_id.repeat_interleave(t), factors.flatten(0, 1), drop=False),
               null_condition(b * t, device), gt_model),
    }
    generator = torch.Generator().manual_seed(args.seed)
    noises = {"indep": sequence_noise(b, t, shared=False, generator=generator),
              "shared": sequence_noise(b, t, shared=True, generator=generator)}

    real = normalize_codes(val["codes"][idx].to(device), mean, std)
    generated = {"real": real}
    results = [summarize("real", probe, real, class_id, object_id, factors)]
    for cond_name, (cond, null_cond, model) in conditions.items():
        for noise_name, noise in noises.items():
            name = f"{cond_name} {noise_name}"
            print(f"generating {name} ...", flush=True)
            codes = generate_frame_by_frame(model, cond, null_cond, noise, args.steps,
                                            args.guidance, args.chunk_size)
            generated[name] = codes
            results.append(summarize(name, probe, codes, class_id, object_id, factors))

    print(f"\n{'setting':<12}" + "".join(f"{k:>13}" for k in METRICS))
    for row in results:
        print(f"{row['setting']:<12}" + "".join(f"{row[k]:>13.4f}" for k in METRICS))
    with open(args.out / f"{args.rpl_checkpoint.stem}.json", "w") as f:
        json.dump(results, f, indent=2)
    torch.save({k: v.half().cpu() for k, v in generated.items()} | {"idx": idx.cpu()},
               args.out / f"{args.rpl_checkpoint.stem}_codes.pt")

    first_of_each_class = range(0, b, args.per_class)
    save_comparison_gifs(vae, generated, mean, std, first_of_each_class, args.out)


if __name__ == "__main__":
    main()