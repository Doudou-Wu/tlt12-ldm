"""TLT12 metadata helpers (class and object indices)."""

import json
from pathlib import Path

SPLITS = ("train", "val", "test", "ood-test")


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