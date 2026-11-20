"""
TLT12 shards (JPEG)
   │  TraversalWebDataset + make_loader（官方 loader）
   ▼
frames [B, 32, 3, 128, 128]  ──reshape──▶ [B·32, 3, 128, 128]
   │  encode_images（写好的）
   ▼
codes [B·32, 4, 16, 16] ──reshape──▶ [B, 32, 4, 16, 16] ──▶ fp16, 放到 CPU
   │  循环所有 batch，拼起来
   ▼
train.pt = { codes, factors, class_id, object_id }   +   code_stats.pt（只对 train 算）
"""

"""Encode one TLT12 split into fp16 VAE codes plus per-frame factors and labels.

Example:
    python scripts/encode_dataset.py --tlt12-root data/TLT12 --split val --max-batches 5
"""

import argparse
import time
from pathlib import Path

import torch
from tqdm import tqdm

from tlt12ldm.data import SPLITS, build_object_index, load_class_index, object_key, make_split_loader
from tlt12ldm.latents import compute_channel_stats, encode_images, load_vae


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Encode a TLT12 split with the frozen VAE.")
    parser.add_argument("--tlt12-root", type=Path, required=True, help="folder containing shards/")
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/codes"))
    parser.add_argument("--batch-size", type=int, default=16, help="sequences per batch (x32 frames)")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-batches", type=int, default=None, help="stop early for a test run")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # sys.path.insert(0, str(args.tlt12_root))
    # from wds_dataset import TraversalWebDataset, make_loader

    # class_index = load_class_index(args.tlt12_root)
    # object_index = build_object_index(args.tlt12_root)
    # print(f"{len(class_index)} classes, {len(object_index)} objects")

    # split_dir = args.tlt12_root / "shards" / args.split
    # shard_paths = sorted(split_dir.glob("*.tar.gz"))
    # if not shard_paths:
    #     raise FileNotFoundError(f"no shards found in {split_dir}")
    # num_workers = min(args.num_workers, len(shard_paths))
    # print(f"{len(shard_paths)} shards, using {num_workers} workers")

    # loader = make_loader(
    #     TraversalWebDataset(str(split_dir / "*.tar.gz")),
    #     batch_size=args.batch_size,
    #     num_workers=num_workers,
    # )
    loader = make_split_loader(args.tlt12_root, args.split, args.batch_size, args.num_workers)

    vae = load_vae(args.device)

    codes, factors, class_ids, object_ids = [], [], [], []
    start = time.time()
    for i, batch in enumerate(tqdm(loader, desc=f"encoding {args.split}")):
        if args.max_batches is not None and i >= args.max_batches:
            break

        frames = batch["frames"]                        # [B, T, 3, 128, 128], in [0, 1]
        b, t = frames.shape[:2]
        z = encode_images(vae, frames.flatten(0, 1))    # [B*T, 4, 16, 16]
        codes.append(z.view(b, t, *z.shape[1:]).half().cpu())

        factors.append(batch["latents"].float())        # [B, T, 10]
        class_ids.append(torch.tensor([class_index[s] for s in batch["synset_id"]]))
        object_ids.append(
            torch.tensor(
                [object_index[object_key(s, o)] for s, o in zip(batch["synset_id"], batch["obj_id"])]
            )
        )

    result = {
        "codes": torch.cat(codes),            # [N_seq, 32, 4, 16, 16] fp16
        "factors": torch.cat(factors),        # [N_seq, 32, 10] float32
        "class_id": torch.cat(class_ids),     # [N_seq] int64
        "object_id": torch.cat(object_ids),   # [N_seq] int64
        "object_keys": sorted(object_index, key=object_index.get),  # id -> key
    }
    minutes = (time.time() - start) / 60
    print(f"encoded {len(result['codes'])} sequences in {minutes:.1f} min")
    print({k: tuple(v.shape) for k, v in result.items() if isinstance(v, torch.Tensor)})

    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "_debug" if args.max_batches is not None else ""
    torch.save(result, args.out / f"{args.split}{suffix}.pt")

    if args.split == "train" and args.max_batches is None:
        mean, std = compute_channel_stats(result["codes"])
        torch.save({"mean": mean, "std": std}, args.out / "code_stats.pt")
        print(f"code mean {mean.tolist()}\ncode std  {std.tolist()}")


if __name__ == "__main__":
    main()