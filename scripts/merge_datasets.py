"""
merge_datasets.py
==================
Merge PlantVillage and PlantDoc YOLO-format datasets into one combined dataset
with stratified 80/10/10 train/val/test split.

Output:
  data/yolo_dataset/
    images/{train,val,test}/
    labels/{train,val,test}/
    data.yaml

Usage:
  python scripts/merge_datasets.py \
      --plantdoc_yolo   data/plantdoc_yolo \
      --plantvillage_yolo data/plantvillage_yolo \
      --mapping         data/class_mapping.json \
      --out             data/yolo_dataset

Run AFTER both conversion scripts.
"""

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import yaml
from tqdm import tqdm


RANDOM_SEED    = 42
TRAIN_RATIO    = 0.80
VAL_RATIO      = 0.10
# TEST_RATIO   = 0.10  (implicit)
MIN_WARN_COUNT = 50   # warn if a class has fewer training samples than this


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def collect_samples(yolo_root: Path) -> list[tuple[Path, Path]]:
    """
    Return list of (image_path, label_path) pairs from a YOLO-format directory.
    Images must be in yolo_root/images/ and labels in yolo_root/labels/.
    """
    img_dir = yolo_root / "images"
    lbl_dir = yolo_root / "labels"
    if not img_dir.exists() or not lbl_dir.exists():
        print(f"[WARN] Skipping {yolo_root} — missing images/ or labels/ subfolder")
        return []

    pairs: list[tuple[Path, Path]] = []
    for lbl in sorted(lbl_dir.glob("*.txt")):
        # Find matching image
        img = None
        for ext in (".jpg", ".JPG", ".jpeg", ".png", ".webp"):
            candidate = img_dir / (lbl.stem + ext)
            if candidate.exists():
                img = candidate
                break
        if img is None:
            print(f"[WARN] No image for label {lbl.name}")
            continue
        pairs.append((img, lbl))
    return pairs


def get_class_ids_from_label(lbl_path: Path) -> list[int]:
    """Return list of class IDs present in a YOLO label file."""
    ids: list[int] = []
    try:
        for line in lbl_path.read_text().strip().splitlines():
            parts = line.split()
            if parts:
                ids.append(int(parts[0]))
    except Exception:
        pass
    return ids


def stratified_split(
    samples: list[tuple[Path, Path]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[list, list, list]:
    """
    Stratified split by the *first* class ID in each label file.
    Falls back to random split for tiny classes (< 3 samples).
    """
    rng = random.Random(seed)

    # Group samples by primary class id
    by_class: dict[int, list] = defaultdict(list)
    for pair in samples:
        ids = get_class_ids_from_label(pair[1])
        primary = ids[0] if ids else -1
        by_class[primary].append(pair)

    train, val, test = [], [], []
    for cls_id, cls_samples in by_class.items():
        rng.shuffle(cls_samples)
        n = len(cls_samples)
        n_train = max(1, int(n * train_ratio))
        n_val   = max(0, int(n * val_ratio))
        if n < 3:
            # All go to train
            train.extend(cls_samples)
        else:
            train.extend(cls_samples[:n_train])
            val.extend(cls_samples[n_train:n_train + n_val])
            test.extend(cls_samples[n_train + n_val:])

    return train, val, test


def copy_split(
    split_pairs: list[tuple[Path, Path]],
    split_name: str,
    out_root: Path,
) -> None:
    """Copy image+label pairs into out_root/{images,labels}/{split_name}/."""
    out_img = out_root / "images" / split_name
    out_lbl = out_root / "labels" / split_name
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    # Detect name collisions and prefix with a counter
    seen: dict[str, int] = {}
    for img_path, lbl_path in tqdm(split_pairs, desc=f"  {split_name}", leave=False):
        stem = img_path.stem
        if stem in seen:
            seen[stem] += 1
            new_stem = f"{stem}_{seen[stem]}"
        else:
            seen[stem] = 0
            new_stem = stem

        shutil.copy2(img_path, out_img / (new_stem + img_path.suffix))
        shutil.copy2(lbl_path, out_lbl / (new_stem + ".txt"))


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def merge(
    pd_yolo:  Path,
    pv_yolo:  Path,
    mapping_path: Path,
    out_root: Path,
) -> None:
    with open(mapping_path) as f:
        mapping: dict[str, dict] = json.load(f)

    # Build id→name lookup
    id_to_name: dict[int, str] = {
        v["class_id"]: k for k, v in mapping.items()
    }
    num_classes = len(id_to_name)

    # Collect from both datasets
    print("[INFO] Collecting PlantDoc samples…")
    pd_samples = collect_samples(pd_yolo)
    print(f"       {len(pd_samples)} pairs")

    print("[INFO] Collecting PlantVillage samples…")
    pv_samples = collect_samples(pv_yolo)
    print(f"       {len(pv_samples)} pairs")

    all_samples = pd_samples + pv_samples
    print(f"[INFO] Total samples: {len(all_samples)}")

    # Stratified split
    print("[INFO] Splitting (stratified 80/10/10)…")
    train, val, test = stratified_split(
        all_samples, TRAIN_RATIO, VAL_RATIO, seed=RANDOM_SEED
    )
    print(f"       Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")

    # Copy files
    out_root.mkdir(parents=True, exist_ok=True)
    print("[INFO] Copying files…")
    copy_split(train, "train", out_root)
    copy_split(val,   "val",   out_root)
    copy_split(test,  "test",  out_root)

    # Per-class sample count in training set (warn if < MIN_WARN_COUNT)
    train_class_counts: dict[int, int] = defaultdict(int)
    for _, lbl_path in train:
        for cid in get_class_ids_from_label(lbl_path):
            train_class_counts[cid] += 1

    print("\n" + "-" * 55)
    print(f"  {'Class':<40} {'Train':>6}")
    print("-" * 55)
    for cid in sorted(id_to_name):
        cnt  = train_class_counts.get(cid, 0)
        flag = "  [!] <50" if cnt < MIN_WARN_COUNT else ""
        print(f"  {id_to_name[cid]:<40} {cnt:>6}{flag}")
    print("-" * 55)

    # Write data.yaml — paths are relative to data.yaml location
    names_list = [id_to_name[i] for i in range(num_classes)]
    data_yaml = {
        "path":  str(out_root.resolve()),
        "train": "images/train",
        "val":   "images/val",
        "test":  "images/test",
        "nc":    num_classes,
        "names": names_list,
    }
    yaml_path = out_root / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, allow_unicode=True, sort_keys=False)

    print(f"\n[OK] data.yaml written → {yaml_path}")
    print(f"[OK] Dataset ready     → {out_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge PlantDoc + PlantVillage YOLO datasets")
    parser.add_argument("--plantdoc_yolo",     default="data/plantdoc_yolo")
    parser.add_argument("--plantvillage_yolo", default="data/plantvillage_yolo")
    parser.add_argument("--mapping",           default="data/class_mapping.json")
    parser.add_argument("--out",               default="data/yolo_dataset")
    args = parser.parse_args()

    merge(
        pd_yolo=Path(args.plantdoc_yolo),
        pv_yolo=Path(args.plantvillage_yolo),
        mapping_path=Path(args.mapping),
        out_root=Path(args.out),
    )
