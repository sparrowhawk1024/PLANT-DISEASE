"""
convert_plantdoc_to_yolo.py
============================
Convert PlantDoc Pascal-VOC XML annotations to YOLO format.

Output layout:
  data/plantdoc_yolo/
    images/   ← symlink or copied JPEGs
    labels/   ← .txt files: class_id x_center y_center width height (normalised)

Usage:
  python scripts/convert_plantdoc_to_yolo.py \
      --plantdoc   data/raw/PlantDoc \
      --mapping    data/class_mapping.json \
      --out        data/plantdoc_yolo

Run AFTER build_class_mapping.py.
"""

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

import re

def _norm(name: str) -> str:
    name = name.lower()
    name = re.sub(r'[\s\-]+', '_', name)
    name = re.sub(r'_+', '_', name)
    return name.strip('_')


ALIASES: dict[str, str] = {
    "tomato_leaf_early_blight":              "tomato_early_blight",
    "tomato_leaf_late_blight":               "tomato_late_blight",
    "tomato_leaf_mold":                      "tomato_leaf_mold",
    "tomato_septoria_leaf_spot":             "tomato_septoria_leaf_spot",
    "tomato_leaf_yellow_virus":              "tomato_yellow_leaf_curl_virus",
    "corn_leaf_blight":                      "corn_northern_leaf_blight",
    "corn_leaf_spot":                        "corn_gray_leaf_spot",
    "apple_scab_leaf":                       "apple_scab",
    "apple_blotch_complex":                  "apple_black_rot",
    "squash_powdery_mildew_leaf":            "squash_powdery_mildew",
    "potato_leaf_early_blight":              "potato_early_blight",
    "potato_leaf_late_blight":              "potato_late_blight",
    "grape_leaf_black_rot":                  "grape_black_rot",
    "soyabean_healthy":                      "soybean_healthy",
    "bell_pepper_leaf_spot":                 "pepper_bacterial_spot",
    "bell_pepper_leaf":                      "pepper_healthy",
    "blueberry_healthy_leaf":                "blueberry_healthy",
    "raspberry_healthy_leaf":                "raspberry_healthy",
    "strawberry_leaf_scorch":                "strawberry_leaf_scorch",
    "strawberry_healthy_leaf":               "strawberry_healthy",
    "cherry_including_sour_powdery_mildew":  "cherry_powdery_mildew",
    "cherry_including_sour_healthy":         "cherry_healthy",
}

def _canonical(raw: str) -> str:
    n = _norm(raw)
    for f in ("___", "__"):
        n = n.replace(f, "_")
    return ALIASES.get(n, n)


def parse_xml(xml_path: Path) -> tuple[int, int, list[tuple[str, list[float]]]]:
    """
    Parse a PlantDoc VOC XML file.
    Returns (img_width, img_height, [(raw_class_name, [xmin, ymin, xmax, ymax]), ...])
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)

    boxes: list[tuple[str, list[float]]] = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        bndbox  = obj.find("bndbox")
        if name_el is None or bndbox is None:
            continue
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)
        boxes.append((name_el.text.strip(), [xmin, ymin, xmax, ymax]))

    return w, h, boxes


def voc_to_yolo(xmin, ymin, xmax, ymax, w, h) -> tuple[float, float, float, float]:
    """Convert Pascal VOC absolute coords to YOLO normalised (cx, cy, bw, bh)."""
    cx = ((xmin + xmax) / 2) / w
    cy = ((ymin + ymax) / 2) / h
    bw = (xmax - xmin) / w
    bh = (ymax - ymin) / h
    # Clamp to [0, 1]
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    bw = max(0.0, min(1.0, bw))
    bh = max(0.0, min(1.0, bh))
    return cx, cy, bw, bh


# ─────────────────────────────────────────────────────────────────────────────
# Main conversion
# ─────────────────────────────────────────────────────────────────────────────

def convert(plantdoc_root: Path, mapping_path: Path, out_root: Path) -> None:
    # Load class mapping
    with open(mapping_path) as f:
        mapping: dict[str, dict] = json.load(f)

    img_dir = plantdoc_root / "JPEGImages"
    ann_dir = plantdoc_root / "Annotations"
    if not img_dir.exists():
        raise FileNotFoundError(f"Expected JPEGImages/ at {img_dir}")
    if not ann_dir.exists():
        raise FileNotFoundError(f"Expected Annotations/ at {ann_dir}")

    out_img_dir = out_root / "images"
    out_lbl_dir = out_root / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(ann_dir.glob("*.xml"))
    print(f"[INFO] Converting {len(xml_files)} PlantDoc annotations…")

    skipped_files   = 0
    skipped_boxes   = 0
    unknown_classes: set[str] = set()

    for xml_path in tqdm(xml_files, desc="PlantDoc → YOLO"):
        try:
            img_w, img_h, boxes = parse_xml(xml_path)
        except Exception as e:
            print(f"[WARN] Parse error {xml_path.name}: {e}")
            skipped_files += 1
            continue

        if img_w == 0 or img_h == 0:
            print(f"[WARN] Zero image dimensions in {xml_path.name}, skipping")
            skipped_files += 1
            continue

        # Find corresponding image (try .jpg / .JPG / .jpeg / .png)
        stem = xml_path.stem
        img_path = None
        for ext in (".jpg", ".JPG", ".jpeg", ".png"):
            candidate = img_dir / (stem + ext)
            if candidate.exists():
                img_path = candidate
                break

        if img_path is None:
            print(f"[WARN] No image found for {stem}, skipping")
            skipped_files += 1
            continue

        label_lines: list[str] = []
        for raw_name, (xmin, ymin, xmax, ymax) in boxes:
            canonical = _canonical(raw_name)
            if canonical not in mapping:
                unknown_classes.add(canonical)
                skipped_boxes += 1
                continue
            class_id = mapping[canonical]["class_id"]
            cx, cy, bw, bh = voc_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h)
            label_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        if not label_lines:
            skipped_files += 1
            continue

        # Copy image
        shutil.copy2(img_path, out_img_dir / img_path.name)
        # Write label
        lbl_path = out_lbl_dir / (stem + ".txt")
        lbl_path.write_text("\n".join(label_lines) + "\n")

    print(f"\n[OK] Done. Images → {out_img_dir}")
    print(f"     Skipped files  : {skipped_files}")
    print(f"     Skipped boxes  : {skipped_boxes}")
    if unknown_classes:
        print("\n[WARN] Unknown class names (not in class_mapping.json):")
        for c in sorted(unknown_classes):
            print(f"   ✗  {c}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert PlantDoc VOC annotations to YOLO format")
    parser.add_argument("--plantdoc", default="data/raw/PlantDoc",
                        help="PlantDoc root (must contain JPEGImages/ and Annotations/)")
    parser.add_argument("--mapping",  default="data/class_mapping.json")
    parser.add_argument("--out",      default="data/plantdoc_yolo")
    args = parser.parse_args()

    convert(
        plantdoc_root=Path(args.plantdoc),
        mapping_path=Path(args.mapping),
        out_root=Path(args.out),
    )
