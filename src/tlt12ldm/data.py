"""TLT12 metadata helpers (class and object indices)."""

import json
from pathlib import Path
import sys
import torch
from tlt12ldm.latents import normalize_codes
from tlt12ldm.tlt12_wds import TraversalWebDataset, make_loader

SPLITS = ("train", "val", "test", "ood-test")


def make_split_loader(tlt12_root: Path, split: str, batch_size: int, num_workers: int):
    """Official TLT12 WebDataset loader for one split.

    Caps the number of workers at the number of shards, because WebDataset
    assigns whole shards to workers and an idle worker raises an error.

    Returns:
        An iterable of batch dicts with "frames" [B, 32, 3, 128, 128] in [0, 1],
        "latents" [B, 32, 10], "synset_id" and "obj_id" (lists of str).
    """
    # if str(tlt12_root) not in sys.path:
    #     sys.path.insert(0, str(tlt12_root))
    # from wds_dataset import TraversalWebDataset, make_loader

    split_dir = tlt12_root / "shards" / split
    shard_paths = sorted(split_dir.glob("*.tar.gz"))
    if not shard_paths:
        raise FileNotFoundError(f"no shards found in {split_dir}")
    num_workers = min(num_workers, len(shard_paths))
    print(f"{split}: {len(shard_paths)} shards, using {num_workers} workers")

    return make_loader(
        TraversalWebDataset(str(split_dir / "*.tar.gz")),
        batch_size=batch_size,
        num_workers=num_workers,
    )


def load_class_index(tlt12_root: Path) -> dict[str, int]:
    """Map ShapeNet synset id to the dataset's class index in [0, 12)."""
    with open(tlt12_root / "synset_labels.json") as f:
        labels = json.load(f)
    return {synset: info["class_index"] for synset, info in labels["synsets"].items()}

def object_key(synset_id: str, obj_id: str) -> str:
    """Unique string key for one object instance."""
    return f"{synset_id}/{obj_id}"


def build_object_index(tlt12_root: Path) -> dict[str, int]:
    """Map object key to an integer id, identical across all splits.

    Collects every object listed in the dataset_info.json of all four splits
    (120 shared by train/val/test plus 120 in ood-test) and numbers them in
    sorted order, so the mapping is deterministic.
    """
    keys: set[str] = set()
    for split in SPLITS:
        info_path = tlt12_root / "shards" / split / "dataset_info.json"
        if not info_path.exists():
            raise FileNotFoundError(f"missing {info_path}; object ids would be inconsistent")
        with open(info_path) as f:
            info = json.load(f)
        for synset_id, obj_ids in info["objects"].items():
            keys.update(object_key(synset_id, obj_id) for obj_id in obj_ids)
    return {key: i for i, key in enumerate(sorted(keys))}


class CodeBank:
    """Pre-encoded codes and labels of one split, held on a device for random batch sampling.

    No data loader is needed: a batch is a random index into tensors already on the device.
    """

    def __init__(
        self,
        codes_path: Path,
        stats_path: Path,
        device: torch.device | str,
        rpl_path: Path | None = None,
        representation: str = "c",
    ):
        data = torch.load(codes_path)
        stats = torch.load(stats_path)
        self.device = device
        self.codes = data["codes"].to(device)          # [N, T, 4, 16, 16] fp16, raw VAE scale
        self.factors = data["factors"].to(device)      # [N, T, 10]
        self.class_id = data["class_id"].to(device)    # [N]
        self.object_id = data["object_id"].to(device)  # [N]
        self.mean = stats["mean"].to(device)           # [4]
        self.std = stats["std"].to(device)             # [4]
        self.num_sequences, self.seq_len = self.codes.shape[:2]

        # Optional frozen RPL representation of every frame, aligned by sequence key.
        self.representation = None
        if rpl_path is not None:
            rpl = torch.load(rpl_path, mmap=True)      # only the chosen representation is read
            if rpl["seq_key"] != data["seq_key"]:
                raise ValueError(f"{rpl_path} is not aligned with {codes_path}")
            self.representation = rpl[representation].float().to(device)    # [N, T, D]

    def _random_frames(self, batch_size: int, generator: torch.Generator | None):
        n = torch.randint(self.num_sequences, (batch_size,), generator=generator).to(self.device)
        f = torch.randint(self.seq_len, (batch_size,), generator=generator).to(self.device)
        return n, f

    def sample_frames(
        self, batch_size: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Uniformly random (sequence, frame) pairs.

        Returns:
            x: normalised codes [B, 4, 16, 16] float32,
            class_id: [B],
            factors: raw factors [B, 10].
        """
        n, f = self._random_frames(batch_size, generator)
        x = normalize_codes(self.codes[n, f], self.mean, self.std)
        return x, self.class_id[n], self.factors[n, f]

    def sample_labelled_frames(
        self, batch_size: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Like sample_frames, plus object ids: (x, class_id, object_id, factors)."""
        n, f = self._random_frames(batch_size, generator)
        x = normalize_codes(self.codes[n, f], self.mean, self.std)
        return x, self.class_id[n], self.object_id[n], self.factors[n, f]

    def sample_clips(
        self, num_clips: int, clip_len: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Random sequence and random start; clip_len consecutive frames per clip.

        Returns:
            x: normalised codes [B, clip_len, 4, 16, 16] float32,
            class_id: [B],
            factors: raw per-frame factors [B, clip_len, 10].
        """
        n = torch.randint(self.num_sequences, (num_clips,), generator=generator).to(self.device)
        start = torch.randint(self.seq_len - clip_len + 1, (num_clips,), generator=generator).to(self.device)
        frames = start[:, None] + torch.arange(clip_len, device=self.device)[None, :]     # [B, L]
        x = normalize_codes(self.codes[n[:, None], frames], self.mean, self.std)
        return x, self.class_id[n], self.factors[n[:, None], frames]


    def sample_frames_with_representation(
        self, batch_size: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Uniformly random (sequence, frame) pairs with the representation of the same frame.

        Returns:
            x: normalised codes [B, 4, 16, 16] float32,
            representation: [B, D] float32.
        """
        if self.representation is None:
            raise RuntimeError("CodeBank was created without rpl_path")
        n, f = self._random_frames(batch_size, generator)
        x = normalize_codes(self.codes[n, f], self.mean, self.std)
        return x, self.representation[n, f]

    def representation_statistics(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-dimension mean and std of the representation over all frames: ([D], [D])."""
        std, mean = torch.std_mean(self.representation.flatten(0, 1), dim=0)
        return mean, std