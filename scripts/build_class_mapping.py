"""
build_class_mapping.py
======================
Unify class names from PlantVillage (folder names) and PlantDoc (XML annotation names)
into a single canonical taxonomy. Outputs:
  data/class_mapping.json   — full mapping with aliases
  data/classes.txt          — one canonical name per line (used in data.yaml)

Usage:
  python scripts/build_class_mapping.py \
      --plantvillage data/raw/PlantVillage \
      --plantdoc     data/raw/PlantDoc

Run this FIRST before any other script.
"""

import argparse
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Normalisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _norm(name: str) -> str:
    """Lower-case, strip parenthetical content, collapse whitespace/underscores/hyphens."""
    name = name.lower()
    name = re.sub(r'\([^)]*\)', '', name)   # strip (...) groups e.g. (including_sour), (maize)
    name = re.sub(r'[,;]+', '', name)        # remove commas/semicolons
    name = re.sub(r'[\s\-]+', '_', name)    # spaces/hyphens -> underscore
    name = re.sub(r'_+', '_', name)          # collapse multiple underscores
    name = name.strip('_')
    return name


# Known equivalence overrides: map raw normalised alias -> canonical name.
# PlantVillage uses Plant___Disease folder names. After _norm() strips
# parentheses and collapses underscores, we get e.g. apple_apple_scab.
ALIASES: dict[str, str] = {
    # ── PlantVillage: Plant___Disease double-prefix patterns ──────────────
    "apple_apple_scab":                      "apple_scab",
    "apple_black_rot":                       "apple_black_rot",
    "apple_cedar_apple_rust":                "apple_cedar_rust",
    "apple_healthy":                         "apple_healthy",
    "blueberry_healthy":                     "blueberry_healthy",
    # Cherry (including sour) -- parens stripped by _norm()
    "cherry_powdery_mildew":                 "cherry_powdery_mildew",
    "cherry_healthy":                        "cherry_healthy",
    # Corn (maize) -- parens stripped by _norm()
    "corn_cercospora_leaf_spot_gray_leaf_spot": "corn_gray_leaf_spot",
    "corn_common_rust":                      "corn_common_rust",
    "corn_northern_leaf_blight":             "corn_northern_leaf_blight",
    "corn_healthy":                          "corn_healthy",
    # Grape
    "grape_esca":                            "grape_black_measles",
    "grape_esca_black_measles":              "grape_black_measles",
    "grape_leaf_blight":                     "grape_leaf_blight",
    "grape_leaf_blight_isariopsis_leaf_spot":"grape_leaf_blight",
    "grape_black_rot":                       "grape_black_rot",
    "grape_healthy":                         "grape_healthy",
    # Orange / citrus
    "orange_haunglongbing":                  "citrus_greening",
    "orange_haunglongbing_citrus_greening":  "citrus_greening",
    # Peach
    "peach_bacterial_spot":                  "peach_bacterial_spot",
    "peach_healthy":                         "peach_healthy",
    # Pepper
    "pepper_bell_bacterial_spot":            "pepper_bacterial_spot",
    "pepper_bell_healthy":                   "pepper_healthy",
    # Potato
    "potato_early_blight":                   "potato_early_blight",
    "potato_late_blight":                    "potato_late_blight",
    "potato_healthy":                        "potato_healthy",
    # Raspberry / Soybean / Squash / Strawberry
    "raspberry_healthy":                     "raspberry_healthy",
    "soybean_healthy":                       "soybean_healthy",
    "squash_powdery_mildew":                 "squash_powdery_mildew",
    "strawberry_leaf_scorch":                "strawberry_leaf_scorch",
    "strawberry_healthy":                    "strawberry_healthy",
    # Tomato
    "tomato_spider_mites_two_spotted_spider_mite": "tomato_spider_mites",
    "tomato_tomato_mosaic_virus":            "tomato_mosaic_virus",
    "tomato_tomato_yellow_leaf_curl_virus":  "tomato_yellow_leaf_curl_virus",
    "tomato_bacterial_spot":                 "tomato_bacterial_spot",
    "tomato_early_blight":                   "tomato_early_blight",
    "tomato_healthy":                        "tomato_healthy",
    "tomato_late_blight":                    "tomato_late_blight",
    "tomato_leaf_mold":                      "tomato_leaf_mold",
    "tomato_septoria_leaf_spot":             "tomato_septoria_leaf_spot",
    "tomato_target_spot":                    "tomato_target_spot",
    # ── PlantDoc folder-per-class aliases ─────────────────────────────────
    "tomato_leaf_early_blight":              "tomato_early_blight",
    "tomato_early_blight_leaf":              "tomato_early_blight",
    "tomato_leaf_late_blight":               "tomato_late_blight",
    "tomato_leaf_yellow_virus":              "tomato_yellow_leaf_curl_virus",
    "tomato_leaf_yellow_curl_virus":         "tomato_yellow_leaf_curl_virus",
    "tomato_yellow_leaf_curl_virus":         "tomato_yellow_leaf_curl_virus",
    "tomato_leaf_mosaic_virus":              "tomato_mosaic_virus",
    "tomato_mold_leaf":                      "tomato_leaf_mold",
    "tomato_leaf_bacterial_spot":            "tomato_bacterial_spot",
    "tomato_leaf":                           "tomato_healthy",
    "tomato_two_spotted_spider_mites_leaf":  "tomato_spider_mites",
    "corn_leaf_blight":                      "corn_northern_leaf_blight",
    "corn_rust_leaf":                        "corn_common_rust",
    "corn_leaf_spot":                        "corn_gray_leaf_spot",
    "corn_gray_leaf_spot":                   "corn_gray_leaf_spot",
    "apple_scab_leaf":                       "apple_scab",
    "apple_scab":                            "apple_scab",
    "apple_rust_leaf":                       "apple_cedar_rust",
    "apple_leaf":                            "apple_healthy",
    "apple_blotch_complex":                  "apple_black_rot",
    "squash_powdery_mildew_leaf":            "squash_powdery_mildew",
    "potato_leaf_early_blight":              "potato_early_blight",
    "potato_leaf_late_blight":               "potato_late_blight",
    "grape_leaf_black_rot":                  "grape_black_rot",
    "grape_leaf":                            "grape_healthy",
    "soyabean_healthy":                      "soybean_healthy",
    "soyabean_leaf":                         "soybean_healthy",
    "bell_pepper_leaf_spot":                 "pepper_bacterial_spot",
    "bell_pepper_leaf":                      "pepper_healthy",
    "blueberry_healthy_leaf":                "blueberry_healthy",
    "blueberry_leaf":                        "blueberry_healthy",
    "cherry_leaf":                           "cherry_healthy",
    "peach_leaf":                            "peach_healthy",
    "raspberry_healthy_leaf":                "raspberry_healthy",
    "raspberry_leaf":                        "raspberry_healthy",
    "strawberry_leaf":                       "strawberry_healthy",
    "strawberry_healthy_leaf":               "strawberry_healthy",
}


def _canonical(raw: str) -> str:
    """Return canonical class name for a raw string."""
    n = _norm(raw)
    # Strip common filler tokens
    for filler in ("___", "__"):
        n = n.replace(filler, "_")
    return ALIASES.get(n, n)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset scanners
# ─────────────────────────────────────────────────────────────────────────────

def scan_plantvillage(root: Path) -> set[str]:
    """Return set of canonical names derived from PlantVillage folder names."""
    classes: set[str] = set()
    if not root.exists():
        print(f"[WARN] PlantVillage root not found: {root}")
        return classes
    for child in sorted(root.iterdir()):
        if child.is_dir():
            classes.add(_canonical(child.name))
    print(f"[INFO] PlantVillage: found {len(classes)} classes in {root}")
    return classes


def scan_plantdoc(root: Path) -> set[str]:
    """Return set of canonical names by scanning PlantDoc.
    Supports two layouts:
      - VOC layout: Annotations/*.xml  (original PlantDoc)
      - Folder-per-class: train/<ClassName>/ or test/<ClassName>/  (downloaded zip)
    """
    classes: set[str] = set()
    if not root.exists():
        print(f"[WARN] PlantDoc root not found: {root}")
        return classes

    ann_dir = root / "Annotations"
    if ann_dir.exists():
        # VOC layout
        xml_files = list(ann_dir.glob("*.xml"))
        print(f"[INFO] PlantDoc (VOC): scanning {len(xml_files)} annotation XML files...")
        for xml_file in xml_files:
            try:
                tree = ET.parse(xml_file)
                for obj in tree.findall(".//object"):
                    name_el = obj.find("name")
                    if name_el is not None and name_el.text:
                        classes.add(_canonical(name_el.text.strip()))
            except ET.ParseError as e:
                print(f"[WARN] Could not parse {xml_file.name}: {e}")
        print(f"[INFO] PlantDoc (VOC): found {len(classes)} unique classes")
    else:
        # Folder-per-class layout (train/ and/or test/ subfolders)
        for split in ("train", "test"):
            split_dir = root / split
            if split_dir.exists():
                for child in split_dir.iterdir():
                    if child.is_dir():
                        classes.add(_canonical(child.name))
        print(f"[INFO] PlantDoc (folder-per-class): found {len(classes)} classes")
    return classes


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def build_mapping(pv_root: Path, pd_root: Path, out_dir: Path) -> dict:
    pv_classes = scan_plantvillage(pv_root)
    pd_classes = scan_plantdoc(pd_root)

    all_classes = sorted(pv_classes | pd_classes)
    pv_only     = sorted(pv_classes - pd_classes)
    pd_only     = sorted(pd_classes - pv_classes)
    shared      = sorted(pv_classes & pd_classes)

    print("\n" + "=" * 60)
    print(f"  Total canonical classes : {len(all_classes)}")
    print(f"  Shared (both datasets)  : {len(shared)}")
    print(f"  PlantVillage only       : {len(pv_only)}")
    print(f"  PlantDoc only           : {len(pd_only)}")
    print("=" * 60)

    if pv_only:
        print("\n[FLAG] Classes in PlantVillage ONLY (will train on PV images only):")
        for c in pv_only:
            print(f"   [!] {c}")

    if pd_only:
        print("\n[FLAG] Classes in PlantDoc ONLY (no PV images for these):")
        for c in pd_only:
            print(f"   [!] {c}")

    # Build final mapping: class_id → info dict
    mapping: dict[str, dict] = {}
    for idx, name in enumerate(all_classes):
        mapping[name] = {
            "class_id":      idx,
            "canonical_name": name,
            "in_plantvillage": name in pv_classes,
            "in_plantdoc":     name in pd_classes,
        }

    # Persist outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping_path = out_dir / "class_mapping.json"
    classes_path = out_dir / "classes.txt"

    with open(mapping_path, "w") as f:
        json.dump(mapping, f, indent=2)
    with open(classes_path, "w") as f:
        f.write("\n".join(all_classes) + "\n")

    print(f"\n[OK] Saved class_mapping.json  → {mapping_path}")
    print(f"[OK] Saved classes.txt          → {classes_path}")
    return mapping


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build unified class mapping")
    parser.add_argument("--plantvillage", default="data/raw/PlantVillage",
                        help="Path to PlantVillage root (subfolder-per-class)")
    parser.add_argument("--plantdoc",     default="data/raw/PlantDoc",
                        help="Path to PlantDoc root (with Annotations/ subfolder)")
    parser.add_argument("--out",          default="data",
                        help="Output directory for class_mapping.json and classes.txt")
    args = parser.parse_args()

    build_mapping(
        pv_root=Path(args.plantvillage),
        pd_root=Path(args.plantdoc),
        out_dir=Path(args.out),
    )
