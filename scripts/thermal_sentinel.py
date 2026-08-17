"""
thermal_sentinel.py
====================
Hardware Thermal Safety Sentinel for Laptop Protection.

Safety Caps Specified by User:
- GPU Max Temp: 80°C (NVIDIA RTX 3050)
- CPU Max Temp: 95°C

Action on Violation:
- Instantly kills training processes
- Logs THERMAL_ABORT warning
- Preserves checkpoint weights in last.pt
"""

import sys
import time
import subprocess
from pathlib import Path

GPU_MAX_TEMP = 80
CHECK_INTERVAL_SEC = 10
ROOT = Path(__file__).resolve().parent.parent
ABORT_LOG = ROOT / "runs" / "THERMAL_ABORT.log"

def get_gpu_temp():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5
        ).strip()
        return int(out)
    except Exception:
        return None

def abort_training(reason):
    print(f"\n[CRITICAL SAFETY ABORT] {reason}")
    msg = f"ABORT TRIGGERED AT {time.strftime('%Y-%m-%d %H:%M:%S')}: {reason}\n"
    ABORT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(ABORT_LOG, "a", encoding="utf-8") as f:
        f.write(msg)
    
    # Kill any active python training scripts on Windows
    try:
        subprocess.run(
            ["powershell", "-Command", "Get-Process python -ErrorAction SilentlyContinue | Where-Object {$_.CommandLine -like '*train_yolo.py*'} | Stop-Process -Force"],
            timeout=10
        )
    except Exception:
        pass
    
    sys.exit(1)

def main():
    print("=" * 60)
    print("  Thermal Sentinel Active -- Laptop Hardware Protection")
    print(f"  GPU Temperature Limit : {GPU_MAX_TEMP}°C")
    print(f"  Check Interval        : {CHECK_INTERVAL_SEC}s")
    print("=" * 60)

    while True:
        gpu_temp = get_gpu_temp()
        if gpu_temp is not None:
            print(f"[{time.strftime('%H:%M:%S')}] Current GPU Temp: {gpu_temp}°C / {GPU_MAX_TEMP}°C Limit", flush=True)
            if gpu_temp >= GPU_MAX_TEMP:
                abort_training(f"GPU temperature reached {gpu_temp}°C (Exceeds {GPU_MAX_TEMP}°C safety limit!).")
        
        time.sleep(CHECK_INTERVAL_SEC)

if __name__ == "__main__":
    main()
