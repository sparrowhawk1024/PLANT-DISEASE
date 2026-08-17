# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — Plant Disease Detector
# Base: official Ultralytics image with CUDA 11.8 + cuDNN 8
# Includes both training and inference (Streamlit) targets
#
# Build training image:
#   docker build --target trainer -t plant-disease-trainer .
#
# Build inference/demo image:
#   docker build --target demo -t plant-disease-demo .
#
# Run demo (with GPU):
#   docker run --gpus all -p 8501:8501 -v $(pwd)/models:/app/models plant-disease-demo
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 0: shared base ──────────────────────────────────────────────────────
FROM ultralytics/ultralytics:latest AS base

WORKDIR /app

# System deps (libgl for OpenCV)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install extra Python deps not in the base image
COPY requirements.txt .
RUN pip install --no-cache-dir \
    streamlit>=1.35.0 \
    scipy>=1.13.0 \
    onnxruntime-gpu>=1.18.0

# Copy project files
COPY . .

# Create directory layout expected by scripts
RUN mkdir -p data/raw data/yolo_dataset models

# ── Stage 1: trainer ─────────────────────────────────────────────────────────
FROM base AS trainer

# Entry point: python training/train_yolo.py <args>
ENTRYPOINT ["python", "training/train_yolo.py"]
CMD ["--epochs", "100", "--batch", "16", "--imgsz", "640", "--device", "0"]

# ── Stage 2: demo (Streamlit) ─────────────────────────────────────────────────
FROM base AS demo

EXPOSE 8501

# Streamlit config: disable telemetry, browser auto-open
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
ENV STREAMLIT_SERVER_HEADLESS=true

ENTRYPOINT ["streamlit", "run", "app/streamlit_app.py", \
            "--server.port=8501", "--server.address=0.0.0.0"]
