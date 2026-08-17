"""
plot_live_training.py
======================
Parses active training log / results.csv and generates a Matplotlib visualization
of live training metrics (Box Loss, Class Loss, DFL Loss, Total Loss, mAP).

Output:
  runs/training_live_plot.png
"""

import os
import re
import glob
import shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs" / "detect" / "plant_disease_v1"
RESULTS_CSV = RUNS_DIR / "results.csv"
OUT_PLOT = ROOT / "runs" / "training_live_plot.png"
ARTIFACT_DIR = Path(r"C:\Users\premc\.gemini\antigravity-ide\brain\842c41a5-c68a-4c7b-98a7-a82ded6fe601")

# Setup dark aesthetic theme
plt.style.use('dark_background')
plt.rcParams['font.family'] = 'sans-serif'

def find_latest_task_log():
    """Find the log file for the active training task."""
    task_logs_dir = Path(os.path.expanduser("~")) / ".gemini" / "antigravity-ide" / "brain"
    log_files = glob.glob(str(task_logs_dir / "**" / "tasks" / "*.log"), recursive=True)
    
    train_logs = []
    for f in log_files:
        try:
            with open(f, 'r', encoding='utf-8', errors='ignore') as fp:
                content = fp.read(4096)
                if 'train_yolo.py' in content or 'ultralytics' in content or '1/100' in content:
                    train_logs.append((f, os.path.getmtime(f)))
        except Exception:
            pass
    if train_logs:
        train_logs.sort(key=lambda x: x[1], reverse=True)
        return train_logs[0][0]
    return None

def parse_log_batches(log_path):
    """Parse batch-by-batch loss values from training log."""
    batches = []
    box_losses = []
    cls_losses = []
    dfl_losses = []
    
    # Matching pattern e.g. "1/100 2.12G 0.4443 3.058 1.142 48 640: 31% ... 887/2839"
    pattern = re.compile(r'(\d+)/100\s+[\d\.]+G\s+([\d\.]+)\s+([\d\.]+)\s+([\d\.]+)\s+\d+\s+640:\s*\d+%.*?\s+(\d+)/2839')
    
    if not log_path or not os.path.exists(log_path):
        return None
        
    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            m = pattern.search(line)
            if m:
                epoch, box, cls_l, dfl, batch_idx = m.groups()
                batches.append(int(batch_idx))
                box_losses.append(float(box))
                cls_losses.append(float(cls_l))
                dfl_losses.append(float(dfl))
                
    if not box_losses:
        return None
        
    df = pd.DataFrame({
        'batch': range(1, len(box_losses) + 1),
        'batch_num': batches,
        'box_loss': box_losses,
        'cls_loss': cls_losses,
        'dfl_loss': dfl_losses,
        'total_loss': np.array(box_losses) + np.array(cls_losses) + np.array(dfl_losses)
    })
    return df

def generate_plot():
    df_csv = None
    if RESULTS_CSV.exists():
        try:
            df_csv = pd.read_csv(RESULTS_CSV)
            df_csv.columns = [c.strip() for c in df_csv.columns]
        except Exception as e:
            print(f"[WARN] Failed to parse results.csv: {e}")

    log_path = find_latest_task_log()
    df_log = parse_log_batches(log_path)

    fig, axs = plt.subplots(2, 2, figsize=(14, 9), facecolor='#0d1117')
    fig.suptitle('Live YOLOv8 Training Progress -- Plant Disease Detector', 
                 fontsize=16, fontweight='bold', color='#4CAF50', y=0.96)

    card_bg = '#161b22'
    grid_color = '#30363d'
    
    for ax in axs.flat:
        ax.set_facecolor(card_bg)
        ax.grid(True, linestyle='--', alpha=0.3, color=grid_color)
        ax.tick_params(colors='#8b949e', labelsize=10)
        for spine in ax.spines.values():
            spine.set_color(grid_color)

    # 1. Box Loss Plot
    ax1 = axs[0, 0]
    ax1.set_title('Bounding Box Loss (box_loss)', fontsize=12, fontweight='bold', color='#58a6ff')
    if df_log is not None and not df_log.empty:
        smooth_box = df_log['box_loss'].rolling(window=15, min_periods=1).mean()
        ax1.plot(df_log['batch'], df_log['box_loss'], alpha=0.25, color='#58a6ff', linewidth=1, label='Raw Batch Box Loss')
        ax1.plot(df_log['batch'], smooth_box, color='#58a6ff', linewidth=2.5, label='Smoothed Box Loss')
        ax1.set_xlabel('Batch Step', color='#8b949e')
        ax1.legend(loc='upper right', facecolor='#21262d', edgecolor=grid_color)
    elif df_csv is not None and 'train/box_loss' in df_csv.columns:
        ax1.plot(df_csv['epoch'], df_csv['train/box_loss'], marker='o', color='#58a6ff', linewidth=2, label='Train Box Loss')
        ax1.set_xlabel('Epoch', color='#8b949e')
        ax1.legend(loc='upper right', facecolor='#21262d', edgecolor=grid_color)
    ax1.set_ylabel('Loss Value', color='#8b949e')

    # 2. Classification Loss Plot
    ax2 = axs[0, 1]
    ax2.set_title('Class Disease Loss (cls_loss)', fontsize=12, fontweight='bold', color='#ff7b72')
    if df_log is not None and not df_log.empty:
        smooth_cls = df_log['cls_loss'].rolling(window=15, min_periods=1).mean()
        ax2.plot(df_log['batch'], df_log['cls_loss'], alpha=0.25, color='#ff7b72', linewidth=1, label='Raw Batch Class Loss')
        ax2.plot(df_log['batch'], smooth_cls, color='#ff7b72', linewidth=2.5, label='Smoothed Class Loss')
        ax2.set_xlabel('Batch Step', color='#8b949e')
        ax2.legend(loc='upper right', facecolor='#21262d', edgecolor=grid_color)
    elif df_csv is not None and 'train/cls_loss' in df_csv.columns:
        ax2.plot(df_csv['epoch'], df_csv['train/cls_loss'], marker='o', color='#ff7b72', linewidth=2, label='Train Class Loss')
        ax2.set_xlabel('Epoch', color='#8b949e')
        ax2.legend(loc='upper right', facecolor='#21262d', edgecolor=grid_color)
    ax2.set_ylabel('Loss Value', color='#8b949e')

    # 3. Total Loss Plot
    ax3 = axs[1, 0]
    ax3.set_title('Total Combined Loss (Box + Cls + DFL)', fontsize=12, fontweight='bold', color='#d2a8ff')
    if df_log is not None and not df_log.empty:
        smooth_tot = df_log['total_loss'].rolling(window=15, min_periods=1).mean()
        ax3.plot(df_log['batch'], df_log['total_loss'], alpha=0.25, color='#d2a8ff', linewidth=1, label='Raw Total Loss')
        ax3.plot(df_log['batch'], smooth_tot, color='#d2a8ff', linewidth=2.5, label='Smoothed Total Loss')
        ax3.set_xlabel('Batch Step', color='#8b949e')
        current_loss = df_log['total_loss'].iloc[-1]
        ax3.annotate(f'Current: {current_loss:.3f}', 
                     xy=(df_log['batch'].iloc[-1], current_loss),
                     xytext=(df_log['batch'].iloc[-1]*0.65, current_loss*1.15),
                     arrowprops=dict(facecolor='#d2a8ff', shrink=0.05, width=1, headwidth=5),
                     color='#d2a8ff', fontweight='bold')
        ax3.legend(loc='upper right', facecolor='#21262d', edgecolor=grid_color)
    elif df_csv is not None and 'train/dfl_loss' in df_csv.columns:
        ax3.plot(df_csv['epoch'], df_csv['train/dfl_loss'], marker='o', color='#d2a8ff', linewidth=2, label='Train DFL Loss')
        ax3.set_xlabel('Epoch', color='#8b949e')
        ax3.legend(loc='upper right', facecolor='#21262d', edgecolor=grid_color)
    ax3.set_ylabel('Loss Value', color='#8b949e')

    # 4. Metrics / Hardware Status
    ax4 = axs[1, 1]
    ax4.set_title('Training Status & Hardware Metrics', fontsize=12, fontweight='bold', color='#79c0ff')
    
    if df_csv is not None and 'metrics/mAP50(B)' in df_csv.columns and not df_csv.empty:
        ax4.plot(df_csv['epoch'], df_csv['metrics/mAP50(B)'], marker='o', color='#79c0ff', linewidth=2.5, label='mAP@50')
        if 'metrics/mAP50-95(B)' in df_csv.columns:
            ax4.plot(df_csv['epoch'], df_csv['metrics/mAP50-95(B)'], marker='s', color='#ffa657', linewidth=2, label='mAP@50-95')
        ax4.set_xlabel('Epoch', color='#8b949e')
        ax4.set_ylabel('mAP Score', color='#8b949e')
        ax4.set_ylim(0, 1.0)
        ax4.legend(loc='lower right', facecolor='#21262d', edgecolor=grid_color)
    else:
        ax4.axis('off')
        batches_done = len(df_log) if df_log is not None else 0
        latest_batch_num = df_log['batch_num'].iloc[-1] if df_log is not None and not df_log.empty else 0
        latest_box = f"{df_log['box_loss'].iloc[-1]:.4f}" if df_log is not None and not df_log.empty else "N/A"
        latest_cls = f"{df_log['cls_loss'].iloc[-1]:.4f}" if df_log is not None and not df_log.empty else "N/A"
        latest_dfl = f"{df_log['dfl_loss'].iloc[-1]:.4f}" if df_log is not None and not df_log.empty else "N/A"
        latest_tot = f"{df_log['total_loss'].iloc[-1]:.4f}" if df_log is not None and not df_log.empty else "N/A"
        pct_epoch1 = f"{latest_batch_num / 2839 * 100:.1f}%" if latest_batch_num else "0%"
        
        info_text = (
            "TRAINING IN PROGRESS\n"
            "-----------------------------------\n"
            f" Target GPU:      NVIDIA RTX 3050 (6 GB)\n"
            f" Precision:       AMP (fp16 mixed precision)\n"
            f" Batch Size:      16 (2,839 batches/epoch)\n"
            f" Batches Logged:  {batches_done} steps ({pct_epoch1} of Epoch 1)\n"
            f" Current Epoch:   1 / 100\n"
            "-----------------------------------\n"
            "LATEST LIVE METRICS:\n"
            f"  - Box Loss:     {latest_box}\n"
            f"  - Class Loss:   {latest_cls}\n"
            f"  - DFL Loss:     {latest_dfl}\n"
            f"  - Total Loss:   {latest_tot}\n"
            "-----------------------------------\n"
            " Validation mAP curves will plot here\n"
            " automatically after Epoch 1 finishes."
        )
        ax4.text(0.05, 0.5, info_text, color='#e6edf3', fontsize=10.5,
                 family='monospace', verticalalignment='center',
                 bbox=dict(boxstyle='round,pad=1.2', facecolor='#21262d', edgecolor='#4CAF50', alpha=0.9))

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PLOT, dpi=130, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    
    # Copy to artifact folder for markdown embedding
    if ARTIFACT_DIR.exists():
        shutil.copy2(OUT_PLOT, ARTIFACT_DIR / "training_live_plot.png")
    
    print(f"[OK] Saved live training plot -> {OUT_PLOT}")

if __name__ == "__main__":
    generate_plot()
