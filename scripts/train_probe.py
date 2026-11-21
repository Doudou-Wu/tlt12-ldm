"""Train the evaluation probe on real train codes (guide section 8).

Example:
    python scripts/train_probe.py
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from tlt12ldm.data import CodeBank
from tlt12ldm.probe import Probe, factor_targets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the evaluation probe.")
    parser.add_argument("--codes", type=Path, default=Path("data/codes/train.pt"))
    parser.add_argument("--val-codes", type=Path, default=Path("data/codes/val.pt"))
    parser.add_argument("--stats", type=Path, default=Path("data/codes/code_stats.pt"))
    parser.add_argument("--out", type=Path, default=Path("outputs/probe/probe.pt"))
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def probe_loss(probe: Probe, x, class_id, object_id, factors) -> tuple[torch.Tensor, list[float]]:
    """Feature MSE + class cross-entropy + object cross-entropy."""
    pred_features, class_logits, object_logits = probe(x)
    parts = [
        F.mse_loss(pred_features, factor_targets(factors)),
        F.cross_entropy(class_logits, class_id),
        F.cross_entropy(object_logits, object_id),
    ]
    return sum(parts), [p.item() for p in parts]


@torch.no_grad()
def evaluate(probe: Probe, x, class_id, object_id, factors) -> dict[str, float]:
    """Accuracy and feature error on a fixed held-out set."""
    probe.eval()
    outputs = [probe(chunk) for chunk in x.split(1000)]
    probe.train()
    pred_features = torch.cat([o[0] for o in outputs])
    class_pred = torch.cat([o[1] for o in outputs]).argmax(dim=1)
    object_pred = torch.cat([o[2] for o in outputs]).argmax(dim=1)
    return {
        "feature_mae": (pred_features - factor_targets(factors)).abs().mean().item(),
        "class_acc": (class_pred == class_id).float().mean().item(),
        "object_acc": (object_pred == object_id).float().mean().item(),
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    train = CodeBank(args.codes, args.stats, args.device)
    val = CodeBank(args.val_codes, args.stats, args.device)
    val_set = val.sample_labelled_frames(10_000, torch.Generator().manual_seed(123))   # fixed

    probe = Probe().to(args.device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)

    for step in range(args.steps):
        loss, parts = probe_loss(probe, *train.sample_labelled_frames(args.batch_size, generator))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if (step + 1) % args.eval_every == 0:
            metrics = evaluate(probe, *val_set)
            print(f"step {step + 1:>6}  train mse {parts[0]:.4f} ce_class {parts[1]:.4f} "
                  f"ce_object {parts[2]:.4f} | val " + "  ".join(f"{k} {v:.4f}" for k, v in metrics.items()),
                  flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": probe.state_dict(), "val_metrics": metrics}, args.out)
    print(f"saved probe to {args.out}")


if __name__ == "__main__":
    main()