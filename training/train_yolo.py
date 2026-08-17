"""
train_yolo.py
==============
Fine-tune YOLOv8 on the merged plant disease dataset.

GPU target: RTX 3050 6GB — trains with half precision (fp16) by default.

Usage (host):
  python training/train_yolo.py --epochs 100 --batch 16 --imgsz 640

Usage (Docker):
  docker compose run trainer --epochs 100 --batch 16

After training, best weights are copied to models/best.pt.
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

DATA_YAML      = "data/yolo_dataset/data.yaml"
PRETRAINED     = "yolov8n.pt"          # nano for fast iteration; swap to yolov8s.pt for better acc
MODELS_DIR     = Path("models")
MIN_WARN_SAMPLES = 50


# ─────────────────────────────────────────────────────────────────────────────
# Post-training analysis helpers
# ─────────────────────────────────────────────────────────────────────────────

def print_per_class_metrics(results) -> None:
    """Print per-class P/R/mAP@0.5 from the last validation epoch."""
    try:
        # results.names: dict {id: name}
        # results.box.ap_class_index, results.box.p, results.box.r, results.box.ap50
        box = results.box
        class_idx = box.ap_class_index
        names     = results.names

        print("\n" + "═" * 65)
        print(f"  {'Class':<38} {'P':>6} {'R':>6} {'mAP@.5':>8}")
        print("─" * 65)
        for i, cid in enumerate(class_idx):
            name = names.get(int(cid), str(cid))
            p    = float(box.p[i])
            r    = float(box.r[i])
            ap50 = float(box.ap50[i])
            flag = "  ⚠" if ap50 < 0.30 else ""
            print(f"  {name:<38} {p:>6.3f} {r:>6.3f} {ap50:>8.3f}{flag}")
        print("─" * 65)
        print(f"  {'mAP@0.5 (all)':<38} {float(box.map50):>8.3f}")
        print("═" * 65 + "\n")
    except Exception as e:
        print(f"[WARN] Could not print per-class metrics: {e}")


def warn_low_sample_classes(data_yaml_path: str) -> None:
    """Read data.yaml and warn about classes with few training images."""
    import yaml
    from collections import Counter
    from pathlib import Path as P

    try:
        with open(data_yaml_path) as f:
            cfg = yaml.safe_load(f)

        data_root = P(cfg.get("path", "."))
        train_lbl = data_root / "labels" / "train"
        if not train_lbl.exists():
            return

        class_counts: Counter = Counter()
        for lbl in train_lbl.glob("*.txt"):
            for line in lbl.read_text().strip().splitlines():
                parts = line.split()
                if parts:
                    class_counts[int(parts[0])] += 1

        names = cfg.get("names", [])
        low = [(names[cid], cnt) for cid, cnt in class_counts.items()
               if cnt < MIN_WARN_SAMPLES and cid < len(names)]
        if low:
            print("\n[WARN] Classes with < 50 training samples (expect lower accuracy):")
            for name, cnt in sorted(low, key=lambda x: x[1]):
                print(f"   ⚠  {name:<40} {cnt:>4} samples")
            print()
    except Exception as e:
        print(f"[WARN] Could not check sample counts: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune YOLOv8 on plant disease dataset")

    # Core training params
    p.add_argument("--data",    default=DATA_YAML,   help="Path to data.yaml")
    p.add_argument("--model",   default=PRETRAINED,  help="Base model (yolov8n/s/m/l/x.pt)")
    p.add_argument("--epochs",  type=int, default=100)
    p.add_argument("--batch",   type=int, default=16,
                   help="Batch size. For RTX 3050 6GB, 16 works with fp16.")
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--device",  default="0",
                   help="CUDA device index or 'cpu'. '0' = first GPU (RTX 3050).")

    # Augmentation (exposed YOLO defaults)
    p.add_argument("--mosaic",  type=float, default=1.0, help="Mosaic augmentation prob")
    p.add_argument("--flipud",  type=float, default=0.0)
    p.add_argument("--fliplr",  type=float, default=0.5)
    p.add_argument("--hsv_h",   type=float, default=0.015)
    p.add_argument("--hsv_s",   type=float, default=0.7)
    p.add_argument("--hsv_v",   type=float, default=0.4)

    # Output
    # Add workers and resume arguments
    p.add_argument("--workers", type=int, default=4, help="DataLoader workers (4 recommended for Windows RAM stability)")
    p.add_argument("--resume",  action="store_true", help="Resume training from last.pt checkpoint")
    p.add_argument("--name",    default="plant_disease_v1",
                   help="Run name (saved under runs/detect/)")
    p.add_argument("--out",     default="models", help="Directory to copy best.pt into")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    MODELS_DIR.mkdir(exist_ok=True)

    # Set cuDNN stability options to prevent CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED
    import torch
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False

    # Warn about low-sample classes before training starts
    warn_low_sample_classes(args.data)

    print(f"[INFO] Loading base model : {args.model}")
    print(f"[INFO] Training data      : {args.data}")
    print(f"[INFO] Epochs / Batch     : {args.epochs} / {args.batch}")
    print(f"[INFO] Image size         : {args.imgsz}")
    print(f"[INFO] Device             : {args.device}")
    print(f"[INFO] Workers            : {args.workers}")
    print(f"[INFO] Resume             : {args.resume}")
    print(f"[INFO] fp16 (half)        : True (saves VRAM on RTX 3050)\n")

    chkpt = Path(f"runs/detect/{args.name}/weights/last.pt")
    if args.resume and chkpt.exists():
        print(f"[INFO] Resuming training from checkpoint: {chkpt} (FP32 Stable Precision)")
        model = YOLO(str(chkpt))
        results = model.train(resume=True, amp=False, workers=args.workers)
    else:
        model = YOLO(args.model)
        results = model.train(
            data    = args.data,
            epochs  = args.epochs,
            batch   = args.batch,
            imgsz   = args.imgsz,
            device  = args.device,
            workers = args.workers,
            amp     = False,         # FP32 stable precision for Windows cuDNN stability
            name    = args.name,
            # Augmentation
            mosaic  = args.mosaic,
            flipud  = args.flipud,
            fliplr  = args.fliplr,
            hsv_h   = args.hsv_h,
            hsv_s   = args.hsv_s,
            hsv_v   = args.hsv_v,
            # Misc
            patience    = 20,        # early stopping if no improvement for 20 epochs
            save_period = 10,        # checkpoint every 10 epochs
            exist_ok    = True,
            verbose     = True,
        )

    # Print per-class metrics
    val_results = model.val(data=args.data, device=args.device, half=True)
    print_per_class_metrics(val_results)

    # Copy best weights
    best_src = Path(f"runs/detect/{args.name}/weights/best.pt")
    if not best_src.exists():
        # Fallback: search in runs/
        candidates = sorted(Path("runs").glob("**/best.pt"))
        if candidates:
            best_src = candidates[-1]

    if best_src.exists():
        dest = Path(args.out) / "best.pt"
        shutil.copy2(best_src, dest)
        print(f"\n[OK] Best weights saved → {dest}")
    else:
        print("[WARN] Could not find best.pt — check runs/ directory")


if __name__ == "__main__":
    main()
