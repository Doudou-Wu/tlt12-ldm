"""save_tlt12_repr.py sets `_normalize_latents = False`, but the labels stay normalised.

Example:
    python check_label_normalization.py --dataset_dir data
"""

import argparse

from repl.data.image_dataloader import TLT12DataLoader

parser = argparse.ArgumentParser()
parser.add_argument("--dataset_dir", default="data", help="directory containing TLT12/shards")
args = parser.parse_args()


def print_ranges(name: str, dataloader: TLT12DataLoader) -> None:
    loader, _ = dataloader.get_supervised_validation(batch_size=16)
    _, y = next(iter(loader))
    rot_z, spot_phi = y[3][..., 2], y[3][..., 5]      # columns stored by save_tlt12_repr.py
    print(f"{name:<45} rot_z [{rot_z.min():.2f}, {rot_z.max():.2f}]   "
          f"spot_phi [{spot_phi.min():.2f}, {spot_phi.max():.2f}]")


# As in save_tlt12_repr.py, lines 176-182.
dataloader = TLT12DataLoader(data_dir=args.dataset_dir, num_workers=2)
dataloader.val_traversal_dataset._normalize_latents = False
print_ranges("_normalize_latents = False (as in the script)", dataloader)

dataloader = TLT12DataLoader(data_dir=args.dataset_dir, num_workers=2, normalize_latents=False)
print_ranges("TLT12DataLoader(normalize_latents=False)", dataloader)