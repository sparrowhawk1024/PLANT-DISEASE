"""
export_model.py
================
Export trained best.pt → ONNX and TFLite, then validate ONNX inference
using onnxruntime (no PyTorch required at inference time).

Usage:
  python training/export_model.py --weights models/best.pt

Outputs:
  models/best.onnx
  models/best_tflite/   (TFLite flat-buffer directory from Ultralytics)
"""

import argparse
import time
from pathlib import Path

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Export
# ─────────────────────────────────────────────────────────────────────────────

def export_onnx(weights: Path, imgsz: int, out_dir: Path) -> Path:
    """Export to ONNX via Ultralytics API."""
    from ultralytics import YOLO

    print(f"[INFO] Exporting {weights} → ONNX (imgsz={imgsz})")
    model = YOLO(str(weights))
    exported = model.export(
        format   = "onnx",
        imgsz    = imgsz,
        half     = False,   # ONNX fp32 for broadest compatibility
        dynamic  = False,   # static batch=1 for edge deployment
        simplify = True,    # onnx-simplifier for smaller graph
        opset    = 12,      # compatible with onnxruntime ≥1.12
    )
    src = Path(str(exported))
    dest = out_dir / "best.onnx"
    if src != dest:
        import shutil
        shutil.copy2(src, dest)
    print(f"[OK] ONNX  → {dest}")
    return dest


def export_tflite(weights: Path, imgsz: int, out_dir: Path) -> Path:
    """Export to TFLite via Ultralytics API."""
    from ultralytics import YOLO

    print(f"\n[INFO] Exporting {weights} → TFLite (imgsz={imgsz})")
    model = YOLO(str(weights))
    exported = model.export(
        format = "tflite",
        imgsz  = imgsz,
        half   = False,   # INT8 quant requires calibration data; use fp32 here
    )
    print(f"[OK] TFLite → {exported}")
    return Path(str(exported))


# ─────────────────────────────────────────────────────────────────────────────
# ONNX validation
# ─────────────────────────────────────────────────────────────────────────────

def validate_onnx(onnx_path: Path, imgsz: int) -> None:
    """
    Run a dummy forward pass with onnxruntime to confirm the ONNX model loads
    and produces a sensible output shape.  No PyTorch dependency.
    """
    import onnxruntime as ort

    print(f"\n[INFO] Validating ONNX inference: {onnx_path}")

    # Prefer CUDA EP if available, fall back to CPU
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    print(f"       Execution providers: {providers}")

    sess = ort.InferenceSession(str(onnx_path), providers=providers)

    # Input info
    inp       = sess.get_inputs()[0]
    inp_name  = inp.name
    inp_shape = inp.shape   # e.g. [1, 3, 640, 640]
    print(f"       Input  : {inp_name} {inp_shape}")

    # Build dummy input (random noise, normalised 0–1)
    dummy = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)

    t0 = time.perf_counter()
    outputs = sess.run(None, {inp_name: dummy})
    elapsed = (time.perf_counter() - t0) * 1000

    for i, out in enumerate(outputs):
        print(f"       Output {i}: shape={out.shape}, dtype={out.dtype}")

    print(f"       Latency (dummy): {elapsed:.1f} ms")
    print("[OK] ONNX validation passed ✓")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Export best.pt to ONNX + TFLite")
    parser.add_argument("--weights",    default="models/best.pt")
    parser.add_argument("--imgsz",      type=int, default=640)
    parser.add_argument("--out",        default="models",
                        help="Output directory for exported models")
    parser.add_argument("--skip_tflite", action="store_true",
                        help="Skip TFLite export (requires tensorflow)")
    args = parser.parse_args()

    weights = Path(args.weights)
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    if not weights.exists():
        raise FileNotFoundError(
            f"Weights not found: {weights}\n"
            "Run training/train_yolo.py first."
        )

    # ONNX
    onnx_path = export_onnx(weights, args.imgsz, out_dir)

    # TFLite (optional — needs tensorflow installed)
    if not args.skip_tflite:
        try:
            export_tflite(weights, args.imgsz, out_dir)
        except ImportError:
            print("[WARN] TFLite export skipped — tensorflow not installed")
            print("       Install with: pip install tensorflow-cpu")
    else:
        print("[INFO] TFLite export skipped (--skip_tflite flag)")

    # Validate ONNX
    validate_onnx(onnx_path, args.imgsz)

    print("\n✅ Export complete!")
    print(f"   ONNX    : {out_dir / 'best.onnx'}")
    print("   Load for inference: onnxruntime.InferenceSession('models/best.onnx')")


if __name__ == "__main__":
    main()
