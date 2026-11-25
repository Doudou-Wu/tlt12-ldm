"""Export stored RPL representations in the format of the official TLT12 linear evaluation.

Writes <out>/<method>_<seed>.npz with, for every split, X_<split> [S*T, D], y_<split>_clf [S*T, 1]
and y_<split>_regr [S*T, 10] (raw factors), rows grouped by sequence, exactly as written by
repl/scripts/save_tlt12_repr.py. Like the official script, train uses only as many sequences as
the first 5 train shards hold.

Example:
    python scripts/export_rpl_for_official_eval.py --representation c --method RPLours
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from tlt12ldm.data import SPLITS

OFFICIAL_SPLITS = {"train": "train", "val": "val", "test": "test", "ood-test": "ood_test"}   # ours -> official
OFFICIAL_TRAIN_SHARDS = 5
SEQ_LEN = 32                      # official delta features reshape rows into sequences of 32
HUE_COLUMNS = [3, 6]              # floor_hue, spot_hue: raw values lie in [0, 1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export RPL representations for the official evaluation.")
    parser.add_argument("--codes-dir", type=Path, default=Path("data/codes_rpl"))
    parser.add_argument("--train-shard-dir", type=Path, default=Path("data/TLT12/shards/train"))
    parser.add_argument("--representation", choices=("z", "c", "pred"), default="c")
    parser.add_argument("--method", default="RPLours", help="method name, no underscores")
    parser.add_argument("--seed", type=int, default=1, help="number after the underscore in the file name")
    parser.add_argument("--out", type=Path, default=Path("outputs/official_eval"))
    return parser.parse_args()


def num_train_sequences(codes_dir: Path, shard_dir: Path) -> int:
    """Number of train sequences that the official script's first 5 shards correspond to."""
    n_shards = len(list(shard_dir.glob("shard-*.tar*")))
    if n_shards == 0:
        raise FileNotFoundError(f"no shards in {shard_dir}; pass --train-shard-dir")
    n_total = len(torch.load(codes_dir / "train.pt", mmap=True)["class_id"])
    return n_total * OFFICIAL_TRAIN_SHARDS // n_shards


def export_split(codes_dir: Path, split: str, key: str, representation: str, max_sequences: int | None) -> dict:
    """Arrays of one split (our file name `split`) in the official layout (array names use `key`)."""
    codes = torch.load(codes_dir / f"{split}.pt", mmap=True)
    rpl = torch.load(codes_dir / f"{split}_rpl.pt", mmap=True)
    if codes["seq_key"] != rpl["seq_key"]:
        raise ValueError(f"{split}: codes and RPL representations are not aligned")

    n = len(codes["class_id"]) if max_sequences is None else max_sequences
    x = rpl[representation][:n].float()                       # [S, T, D]
    factors = codes["factors"][:n].float()                    # [S, T, 10]
    if x.shape[1] != SEQ_LEN:
        raise ValueError(f"{split}: expected {SEQ_LEN} frames per sequence, got {x.shape[1]}")
    hue = factors[..., HUE_COLUMNS]
    if hue.min() < 0 or hue.max() > 1:
        raise ValueError(f"{split}: factors are not raw latents (hue outside [0, 1])")

    class_id = codes["class_id"][:n].repeat_interleave(SEQ_LEN)    # one label per frame
    return {
        f"X_{key}": x.flatten(0, 1).numpy(),                       # sequence-major rows
        f"y_{key}_clf": class_id[:, None].numpy(),
        f"y_{key}_regr": factors.flatten(0, 1).numpy(),
    }


def main() -> None:
    args = parse_args()
    if "_" in args.method:
        raise ValueError("the official script splits file names on '_': use a method name without it")
    if set(SPLITS) != set(OFFICIAL_SPLITS):
        raise ValueError(f"split names {SPLITS} differ from the expected {tuple(OFFICIAL_SPLITS)}")

    n_train = num_train_sequences(args.codes_dir, args.train_shard_dir)
    arrays = {}
    for split, key in OFFICIAL_SPLITS.items():
        limit = n_train if split == "train" else None
        arrays.update(export_split(args.codes_dir, split, key, args.representation, limit))
        print(f"{split}: {arrays[f'X_{key}'].shape[0] // SEQ_LEN} sequences", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.method}_{args.seed}.npz"
    np.savez(path, **arrays)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()