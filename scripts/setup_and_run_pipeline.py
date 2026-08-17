"""
setup_and_run_pipeline.py
=========================
Helper script that:
1. Extracts PlantDoc from zip (skipping Windows-invalid filenames)
2. Restructures PlantVillage from PlantVillage_raw/raw/color/ -> data/raw/PlantVillage/
3. Generates pseudo-bboxes for PlantDoc (folder-per-class layout, no XML annotations)
4. Runs all pipeline scripts in sequence

Usage:
    python scripts/setup_and_run_pipeline.py
"""

import os
import sys
import shutil
import subprocess
import zipfile
from pathlib import Path

# Force UTF-8 output so Unicode chars in subprocesses don't crash
os.environ["PYTHONUTF8"] = "1"

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
RAW  = DATA / "raw"

def step(msg):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print('='*60, flush=True)

def run(cmd, **kwargs):
    env = {**os.environ, "PYTHONUTF8": "1"}
    print(f"[RUN] {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd, cwd=str(ROOT), env=env, **kwargs)
    if result.returncode != 0:
        print(f"[ERROR] Command failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    return result


# ---------------------------------------------------------------------------
# Step 1: Extract PlantDoc zip
# ---------------------------------------------------------------------------
step("1/6 -- Setting up PlantDoc")
plantdoc_zip  = RAW / "PlantDoc_temp.zip"
plantdoc_dest = RAW / "PlantDoc"

if plantdoc_zip.exists():
    print(f"[INFO] Extracting {plantdoc_zip} ...")
    extract_tmp = RAW / "PlantDoc_extracted"
    if extract_tmp.exists():
        shutil.rmtree(extract_tmp)

    INVALID = set('?*:"<>|')
    with zipfile.ZipFile(plantdoc_zip, 'r') as z:
        good, skipped = [], 0
        for m in z.infolist():
            if any(c in m.filename for c in INVALID):
                skipped += 1
            else:
                good.append(m)
        print(f"[INFO] Extracting {len(good)} files (skipped {skipped} invalid names)")
        z.extractall(extract_tmp, members=good)

    extracted_root = extract_tmp / "PlantDoc-Dataset-master"
    if not extracted_root.exists():
        # Try finding any single top-level folder
        tops = [d for d in extract_tmp.iterdir() if d.is_dir()]
        extracted_root = tops[0] if tops else None

    if extracted_root and extracted_root.exists():
        if plantdoc_dest.exists():
            shutil.rmtree(plantdoc_dest)
        shutil.move(str(extracted_root), str(plantdoc_dest))
        shutil.rmtree(extract_tmp, ignore_errors=True)
        plantdoc_zip.unlink(missing_ok=True)
        print(f"[OK] PlantDoc ready at {plantdoc_dest}")
    else:
        print("[ERROR] Could not locate extracted PlantDoc root")
        sys.exit(1)
else:
    # Check if already extracted
    train_dir = plantdoc_dest / "train"
    if train_dir.exists():
        classes = sum(1 for d in train_dir.iterdir() if d.is_dir())
        print(f"[OK] PlantDoc already extracted ({classes} class folders in train/)")
    else:
        print(f"[ERROR] PlantDoc zip not found at {plantdoc_zip}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Step 2: Restructure PlantVillage
# ---------------------------------------------------------------------------
step("2/6 -- Restructuring PlantVillage")
pv_src  = RAW / "PlantVillage_raw" / "raw" / "color"
pv_dest = RAW / "PlantVillage"

if pv_src.exists():
    class_dirs = [d for d in pv_src.iterdir() if d.is_dir()]
    print(f"[INFO] Found {len(class_dirs)} class folders in PlantVillage color set")
    existing = [d for d in pv_dest.iterdir() if d.is_dir()] if pv_dest.exists() else []
    if existing:
        print(f"[OK] PlantVillage already restructured ({len(existing)} classes), skipping copy")
    else:
        pv_dest.mkdir(parents=True, exist_ok=True)
        for cls_dir in class_dirs:
            dst = pv_dest / cls_dir.name
            if not dst.exists():
                shutil.copytree(str(cls_dir), str(dst))
        print(f"[OK] Copied {len(class_dirs)} class folders to {pv_dest}")
else:
    existing = [d for d in pv_dest.iterdir() if d.is_dir()] if pv_dest.exists() else []
    if existing:
        print(f"[OK] PlantVillage already at {pv_dest} ({len(existing)} classes)")
    else:
        print(f"[WARN] PlantVillage raw source not found at {pv_src} -- will run without it")


# ---------------------------------------------------------------------------
# Step 3: Build class mapping
# ---------------------------------------------------------------------------
step("3/6 -- Building class mapping")
run([sys.executable, "scripts/build_class_mapping.py",
     "--plantvillage", str(pv_dest),
     "--plantdoc",     str(plantdoc_dest)])
step("4a/6 -- Generating PlantVillage pseudo-bboxes")
run([sys.executable, "scripts/generate_plantvillage_pseudobbox.py",
     "--plantvillage", str(pv_dest),
     "--mapping",      str(DATA / "class_mapping.json"),
     "--out",          str(DATA / "plantvillage_yolo"),
     "--mode",         "full"])


# ---------------------------------------------------------------------------
# Step 4b: Generate pseudo-bboxes for PlantDoc (folder-per-class layout)
# ---------------------------------------------------------------------------
step("4b/6 -- Generating PlantDoc pseudo-bboxes (folder-per-class)")

import json, re
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

ALIASES_PD: dict[str, str] = {
    "tomato_early_blight_leaf":              "tomato_early_blight",
    "tomato_leaf_early_blight":              "tomato_early_blight",
    "tomato_leaf_late_blight":               "tomato_late_blight",
    "tomato_leaf_late_blight":               "tomato_late_blight",
    "tomato_leaf_yellow_virus":              "tomato_yellow_leaf_curl_virus",
    "tomato_leaf_mosaic_virus":              "tomato_mosaic_virus",
    "tomato_mold_leaf":                      "tomato_leaf_mold",
    "tomato_septoria_leaf_spot":             "tomato_septoria_leaf_spot",
    "tomato_leaf_bacterial_spot":            "tomato_bacterial_spot",
    "tomato_leaf":                           "tomato_healthy",
    "tomato_two_spotted_spider_mites_leaf":  "tomato_spider_mites",
    "corn_gray_leaf_spot":                   "corn_gray_leaf_spot",
    "corn_leaf_blight":                      "corn_northern_leaf_blight",
    "corn_rust_leaf":                        "corn_common_rust",
    "apple_scab_leaf":                       "apple_scab",
    "apple_rust_leaf":                       "apple_cedar_rust",
    "apple_leaf":                            "apple_healthy",
    "grape_leaf":                            "grape_healthy",
    "grape_leaf_black_rot":                  "grape_black_rot",
    "potato_leaf_early_blight":              "potato_early_blight",
    "potato_leaf_late_blight":              "potato_late_blight",
    "squash_powdery_mildew_leaf":            "squash_powdery_mildew",
    "bell_pepper_leaf_spot":                 "pepper_bacterial_spot",
    "bell_pepper_leaf":                      "pepper_healthy",
    "blueberry_leaf":                        "blueberry_healthy",
    "cherry_leaf":                           "cherry_healthy",
    "peach_leaf":                            "peach_healthy",
    "raspberry_leaf":                        "raspberry_healthy",
    "soyabean_leaf":                         "soybean_healthy",
    "strawberry_leaf":                       "strawberry_healthy",
}

def _norm_pd(name: str) -> str:
    n = name.lower()
    n = re.sub(r'[\s\-_]+', '_', n)
    n = re.sub(r'_+', '_', n).strip('_')
    return n

def _canonical_pd(folder_name: str) -> str:
    n = _norm_pd(folder_name)
    return ALIASES_PD.get(n, n)

with open(DATA / "class_mapping.json") as f:
    mapping = json.load(f)

pd_img_out = DATA / "plantdoc_yolo" / "images"
pd_lbl_out = DATA / "plantdoc_yolo" / "labels"
pd_img_out.mkdir(parents=True, exist_ok=True)
pd_lbl_out.mkdir(parents=True, exist_ok=True)

processed = skipped_pd = 0
unknown_pd: set[str] = set()

for split in ("train", "test"):
    split_dir = plantdoc_dest / split
    if not split_dir.exists():
        continue
    for cls_dir in sorted(split_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        canonical = _canonical_pd(cls_dir.name)
        if canonical not in mapping:
            unknown_pd.add(f"{cls_dir.name} -> {canonical}")
            for img in cls_dir.iterdir():
                if img.suffix.lower() in IMAGE_EXTS:
                    skipped_pd += 1
            continue
        class_id = mapping[canonical]["class_id"]
        for img in sorted(cls_dir.iterdir()):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            out_name = f"pd_{split}_{canonical}__{img.name}"
            shutil.copy2(img, pd_img_out / out_name)
            lbl = pd_lbl_out / (Path(out_name).stem + ".txt")
            lbl.write_text(f"{class_id} 0.500000 0.500000 0.900000 0.900000\n")
            processed += 1

print(f"[OK] PlantDoc pseudo-bbox: {processed} images processed, {skipped_pd} skipped")
if unknown_pd:
    print("[WARN] Unknown PlantDoc classes (not in mapping):")
    for c in sorted(unknown_pd):
        print(f"   [?] {c}")


# ---------------------------------------------------------------------------
# Step 5: Merge + stratified 80/10/10 split
# ---------------------------------------------------------------------------
step("5/6 -- Merging datasets + 80/10/10 split")
run([sys.executable, "scripts/merge_datasets.py",
     "--plantdoc_yolo",     str(DATA / "plantdoc_yolo"),
     "--plantvillage_yolo", str(DATA / "plantvillage_yolo"),
     "--mapping",           str(DATA / "class_mapping.json"),
     "--out",               str(DATA / "yolo_dataset")])


step("PIPELINE COMPLETE!")
print(f"\nDataset ready at: {DATA / 'yolo_dataset'}")
print("\nNext step -- train the model:")
print("  python training/train_yolo.py --epochs 100 --batch 16 --device 0")
