"""
generate_plantvillage_pseudobbox.py
====================================
Generate pseudo-bounding-boxes for PlantVillage images (which have no annotations).

Two modes:
  --mode full     : Single bbox covering 90% of the image (fast, safe default)
  --mode contour  : OpenCV Otsu threshold + largest contour (tighter, slower)

Output layout:
  data/plantvillage_yolo/
    images/   ← copied images
    labels/   ← .txt: class_id cx cy bw bh (normalised)

Usage:
  python scripts/generate_plantvillage_pseudobbox.py \\
      --plantvillage data/raw/PlantVillage \\
      --mapping      data/class_mapping.json \\
      --out          data/plantvillage_yolo \\
      --mode         full

Run AFTER build_class_mapping.py.
"""

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
from build_class_mapping import _canonical


# ─────────────────────────────────────────────────────────────────────────────
# Bbox generators
# ─────────────────────────────────────────────────────────────────────────────

def full_frame_bbox(margin: float = 0.05) -> tuple[float, float, float, float]:
    """
    Return a YOLO bbox (cx, cy, bw, bh) covering the full frame minus `margin`.
    Default margin=0.05 → 90% of image width/height.
    """
    size = 1.0 - 2 * margin
    return 0.5, 0.5, size, size


def contour_bbox(img_path: Path) -> Optional[tuple[float, float, float, float]]:
    """
    Use Otsu threshold on the saturation channel + find largest contour.
    Returns YOLO (cx, cy, bw, bh) normalised, or None on failure.
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    h, w = img.shape[:2]

    # Convert to HSV and use saturation channel (good for leaf segmentation)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1]

    # Otsu threshold
    _, thresh = cv2.threshold(s_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological closing to fill holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Largest contour
    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)

    # Add 5% padding
    pad_x = int(bw * 0.05)
    pad_y = int(bh * 0.05)
    x  = max(0, x - pad_x)
    y  = max(0, y - pad_y)
    bw = min(w - x, bw + 2 * pad_x)
    bh = min(h - y, bh + 2 * pad_y)

    cx   = (x + bw / 2) / w
    cy   = (y + bh / 2) / h
    bw_n = bw / w
    bh_n = bh / h

    # Sanity: if bbox is very small, fall back to full-frame
    if bw_n < 0.1 or bh_n < 0.1:
        return full_frame_bbox()

    return cx, cy, bw_n, bh_n


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def generate(pv_root: Path, mapping_path: Path, out_root: Path, mode: str) -> None:
    with open(mapping_path) as f:
        mapping: dict[str, dict] = json.load(f)

    out_img_dir = out_root / "images"
    out_lbl_dir = out_root / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    # Collect (class_folder, image_path) pairs
    pairs: list[tuple[str, Path]] = []
    for class_dir in sorted(pv_root.iterdir()):
        if not class_dir.is_dir():
            continue
        for img in class_dir.iterdir():
            if img.suffix.lower() in IMAGE_EXTS:
                pairs.append((class_dir.name, img))

    print(f"[INFO] PlantVillage: {len(pairs)} images found, mode='{mode}'")

    skipped   = 0
    processed = 0
    unknown: set[str] = set()

    for folder_name, img_path in tqdm(pairs, desc="PV pseudo-bbox"):
        canonical = _canonical(folder_name)
        if canonical not in mapping:
            unknown.add(canonical)
            skipped += 1
            continue

        class_id = mapping[canonical]["class_id"]

        if mode == "contour":
            bbox = contour_bbox(img_path)
            if bbox is None:
                bbox = full_frame_bbox()
        else:
            bbox = full_frame_bbox()

        cx, cy, bw, bh = bbox

        # Copy image — prefix with canonical class name to avoid filename collisions
        out_name = f"{canonical}__{img_path.name}"
        shutil.copy2(img_path, out_img_dir / out_name)

        # Write label
        lbl_path = out_lbl_dir / (Path(out_name).stem + ".txt")
        lbl_path.write_text(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        processed += 1

    print(f"\n[OK] Processed : {processed}")
    print(f"     Skipped   : {skipped}")
    if unknown:
        print("\n[WARN] Classes not found in mapping (skipped):")
        for c in sorted(unknown):
            print(f"   ✗  {c}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate pseudo-bboxes for PlantVillage images")
    parser.add_argument("--plantvillage", default="data/raw/PlantVillage",
                        help="PlantVillage root (subfolder-per-class)")
    parser.add_argument("--mapping",      default="data/class_mapping.json")
    parser.add_argument("--out",          default="data/plantvillage_yolo")
    parser.add_argument("--mode",         default="full", choices=["full", "contour"],
                        help="'full' = 90%% frame bbox (fast), 'contour' = OpenCV contour (slower)")
    args = parser.parse_args()

    generate(
        pv_root=Path(args.plantvillage),
        mapping_path=Path(args.mapping),
        out_root=Path(args.out),
        mode=args.mode,
    )
