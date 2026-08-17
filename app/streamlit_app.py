"""
streamlit_app.py
=================
Plant Disease Detector — Offline Streamlit Demo

Runs fully offline once models/best.pt and kb/disease_treatment_kb.json are present.
ZERO network calls anywhere in this file.

Usage:
  streamlit run app/streamlit_app.py

  # Or via Docker:
  docker compose up demo
"""

import sys
import time
from pathlib import Path

import streamlit as st
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ─────────────────────────────────────────────────────────────────────────────
# Path setup — make kb/ importable regardless of working directory
# ─────────────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kb.kb_lookup import get_treatment, list_classes, kb_size  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# Page config (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌿 Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS — premium dark theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Global ── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
  }

  /* Dark gradient background */
  .stApp {
    background: linear-gradient(135deg, #0d1117 0%, #0f2027 50%, #0d1117 100%);
    color: #e6edf3;
  }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
    border-right: 1px solid #30363d;
  }

  /* Main header */
  .main-header {
    background: linear-gradient(135deg, #1a7f37 0%, #0ea5e9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.8rem;
    font-weight: 700;
    line-height: 1.2;
    margin-bottom: 0.2rem;
  }

  .sub-header {
    color: #8b949e;
    font-size: 1rem;
    margin-bottom: 2rem;
    font-weight: 400;
  }

  /* Upload zone */
  [data-testid="stFileUploader"] {
    border: 2px dashed #30363d !important;
    border-radius: 12px !important;
    background: #161b22 !important;
    padding: 2rem !important;
    transition: border-color 0.3s ease;
  }
  [data-testid="stFileUploader"]:hover {
    border-color: #1a7f37 !important;
  }

  /* Detection card */
  .detection-card {
    background: linear-gradient(135deg, #161b22 0%, #1c2128 100%);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 0.8rem;
    transition: border-color 0.2s;
  }
  .detection-card:hover { border-color: #388bfd; }

  .detection-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }
  .badge-disease  { background: #3d1a1a; color: #f85149; border: 1px solid #6e2828; }
  .badge-healthy  { background: #1a3d2d; color: #3fb950; border: 1px solid #196c2e; }
  .badge-unknown  { background: #2d2a1a; color: #e3b341; border: 1px solid #6e5b1a; }

  .conf-bar-bg {
    background: #21262d;
    border-radius: 100px;
    height: 6px;
    margin-top: 6px;
    overflow: hidden;
  }
  .conf-bar-fill {
    height: 100%;
    border-radius: 100px;
    background: linear-gradient(90deg, #1a7f37, #56d364);
    transition: width 0.5s ease;
  }

  /* Treatment section */
  .treat-section {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-top: 0.5rem;
  }
  .treat-title {
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #8b949e;
    margin-bottom: 0.5rem;
  }
  .treat-item {
    color: #c9d1d9;
    font-size: 0.88rem;
    line-height: 1.6;
    margin-bottom: 4px;
  }
  .treat-item::before { content: "→ "; color: #388bfd; font-weight: 600; }

  /* Healthy banner */
  .healthy-banner {
    background: linear-gradient(135deg, #1a3d2d 0%, #196c2e 100%);
    border: 1px solid #2ea043;
    border-radius: 12px;
    padding: 2rem;
    text-align: center;
    font-size: 1.3rem;
    font-weight: 600;
    color: #56d364;
    margin-top: 1rem;
  }

  /* Metric boxes */
  .metric-box {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
  }
  .metric-value { font-size: 1.8rem; font-weight: 700; color: #e6edf3; }
  .metric-label { font-size: 0.78rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.06em; }

  /* Expander */
  details > summary {
    font-weight: 500;
    color: #58a6ff !important;
    cursor: pointer;
    list-style: none;
  }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: #0d1117; }
  ::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Colour palette for bounding boxes (one per class_id mod 20)
# ─────────────────────────────────────────────────────────────────────────────
BOX_COLOURS = [
    "#FF4444", "#FF8C00", "#FFD700", "#00C853", "#00B8D4",
    "#2979FF", "#AA00FF", "#FF6D00", "#76FF03", "#00E676",
    "#40C4FF", "#E040FB", "#FF4081", "#64FFDA", "#FFAB40",
    "#B2FF59", "#18FFFF", "#FF6E40", "#EA80FC", "#F4FF81",
]

def class_colour(class_id: int) -> str:
    return BOX_COLOURS[class_id % len(BOX_COLOURS)]


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


# ─────────────────────────────────────────────────────────────────────────────
# Model loading (cached — loaded once per session)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model…")
def load_model(model_path: str):
    """Load YOLO model. Cached so it's not reloaded on every rerun."""
    from ultralytics import YOLO
    return YOLO(model_path)


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(model, pil_image: Image.Image, conf_threshold: float, imgsz: int):
    """
    Run YOLO inference on a PIL image.
    Returns: list of dicts with keys: class_id, class_name, confidence, box (xyxy)
    """
    img_array = np.array(pil_image.convert("RGB"))
    results = model(img_array, conf=conf_threshold, imgsz=imgsz, verbose=False)
    detections = []
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            class_id   = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
            xyxy       = box.xyxy[0].tolist()   # [x1, y1, x2, y2]
            detections.append({
                "class_id":   class_id,
                "class_name": class_name,
                "confidence": confidence,
                "box":        xyxy,
            })
    return detections


# ─────────────────────────────────────────────────────────────────────────────
# Annotated image rendering
# ─────────────────────────────────────────────────────────────────────────────

def draw_detections(pil_image: Image.Image, detections: list[dict]) -> Image.Image:
    """Draw bounding boxes and labels onto a copy of the PIL image."""
    img = pil_image.copy().convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        cid    = det["class_id"]
        label  = f"{det['class_name']}  {det['confidence']:.0%}"
        colour = hex_to_rgb(class_colour(cid))

        # Semi-transparent fill
        draw.rectangle([x1, y1, x2, y2],
                        fill=(*colour, 35),
                        outline=(*colour, 255),
                        width=3)

        # Label background
        try:
            font = ImageFont.truetype("arial.ttf", 15)
        except Exception:
            font = ImageFont.load_default()

        bbox = draw.textbbox((x1, y1 - 22), label, font=font)
        draw.rectangle([bbox[0]-4, bbox[1]-2, bbox[2]+4, bbox[3]+2],
                        fill=(*colour, 200))
        draw.text((x1, y1 - 22), label, fill=(255, 255, 255, 255), font=font)

    composed = Image.alpha_composite(img, overlay).convert("RGB")
    return composed


# ─────────────────────────────────────────────────────────────────────────────
# Treatment card renderer
# ─────────────────────────────────────────────────────────────────────────────

def render_treatment_card(det: dict) -> None:
    """Render a styled treatment card for one detection."""
    info       = get_treatment(det["class_name"])
    name       = info["common_name"]
    is_healthy = "healthy" in det["class_name"].lower()
    is_unknown = info["class_name"] == "__unknown__"

    if is_healthy:
        badge_cls = "badge-healthy"
    elif is_unknown:
        badge_cls = "badge-unknown"
    else:
        badge_cls = "badge-disease"

    colour  = class_colour(det["class_id"])
    conf_pct = int(det["confidence"] * 100)

    html_card = f"""
    <div class="detection-card" style="border-left: 4px solid {colour};">
      <div style="display:flex; align-items:center; gap:10px; margin-bottom:8px;">
        <span class="detection-badge {badge_cls}">
          {'✅ Healthy' if is_healthy else '⚠ Disease' if not is_unknown else '❓ Unknown'}
        </span>
        <span style="font-size:1.1rem; font-weight:600; color:#e6edf3;">{name}</span>
        <span style="margin-left:auto; font-size:0.85rem; color:#8b949e;">
          Confidence: <strong style="color:{colour};">{conf_pct}%</strong>
        </span>
      </div>
      <div class="conf-bar-bg">
        <div class="conf-bar-fill" style="width:{conf_pct}%;
             background:linear-gradient(90deg, {colour}88, {colour});"></div>
      </div>
    </div>
    """
    st.markdown(html_card, unsafe_allow_html=True)

    if not is_healthy:
        with st.expander("📋 Full Treatment Details", expanded=(not is_healthy)):
            col1, col2 = st.columns(2)

            with col1:
                # Cause & Symptoms
                if info["cause"] and info["cause"] != "N/A":
                    st.markdown("**🦠 Cause**")
                    st.info(info["cause"])
                if info["symptoms"]:
                    st.markdown("**🔍 Symptoms**")
                    st.warning(info["symptoms"])

                # Organic Treatment
                if info["organic_treatment"]:
                    st.markdown("**🌿 Organic / Biological Treatment**")
                    items = "".join(f'<div class="treat-item">{t}</div>'
                                    for t in info["organic_treatment"])
                    st.markdown(f'<div class="treat-section">{items}</div>',
                                unsafe_allow_html=True)

            with col2:
                # Chemical Treatment
                if info["chemical_treatment"]:
                    st.markdown("**⚗️ Chemical Treatment**")
                    items = "".join(f'<div class="treat-item">{t}</div>'
                                    for t in info["chemical_treatment"])
                    st.markdown(f'<div class="treat-section">{items}</div>',
                                unsafe_allow_html=True)

                # Prevention
                if info["prevention"]:
                    st.markdown("**🛡️ Prevention**")
                    items = "".join(f'<div class="treat-item">{t}</div>'
                                    for t in info["prevention"])
                    st.markdown(f'<div class="treat-section">{items}</div>',
                                unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Settings")

    # Model path selector
    default_model = str(ROOT / "models" / "best.pt")
    model_path = st.text_input(
        "Model path",
        value=default_model,
        help="Path to best.pt (PyTorch) or best.onnx (ONNX, no GPU needed)",
    )

    conf_threshold = st.slider(
        "Confidence threshold", 0.10, 0.95, 0.35, 0.05,
        help="Detections below this threshold are discarded",
    )

    imgsz = st.select_slider(
        "Inference image size",
        options=[320, 416, 512, 640, 768, 1024],
        value=640,
        help="Larger = more accurate but slower",
    )

    st.divider()

    st.markdown("### 📊 KB Stats")
    st.metric("Diseases in KB", kb_size())
    st.markdown(
        f"<small style='color:#8b949e;'>Classes: {', '.join(list_classes()[:5])}…</small>",
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown(
        "<small style='color:#8b949e;'>🔒 Fully offline — no API calls.<br>"
        "Model: YOLOv8 fine-tuned on PlantVillage + PlantDoc</small>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main layout
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<h1 class="main-header">🌿 Plant Disease Detector</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Upload a leaf image to detect diseases and get '
    'treatment recommendations — fully offline, no internet required.</p>',
    unsafe_allow_html=True,
)

# Check model exists
model_file = Path(model_path)
if not model_file.exists():
    st.error(
        f"⚠️ Model not found at `{model_path}`\n\n"
        "**Train the model first:**\n"
        "```bash\n"
        "python training/train_yolo.py --epochs 100 --batch 16\n"
        "```\n"
        "Or adjust the model path in the sidebar.",
        icon="🚫",
    )
    st.stop()

# Load model
model = load_model(model_path)

# Upload
uploaded = st.file_uploader(
    "Drop a leaf image here",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    label_visibility="collapsed",
)

if uploaded is None:
    # Show example placeholder
    col_a, col_b, col_c = st.columns([1, 2, 1])
    with col_b:
        st.markdown("""
        <div style="text-align:center; padding:3rem; color:#8b949e;">
          <div style="font-size:4rem;">🍃</div>
          <div style="font-size:1.1rem; margin-top:1rem;">Upload a leaf photo above to begin</div>
          <div style="font-size:0.85rem; margin-top:0.5rem;">Supports JPG, PNG, WebP</div>
        </div>
        """, unsafe_allow_html=True)
    st.stop()

# Process uploaded image
pil_image = Image.open(uploaded).convert("RGB")

# Layout: image left, results right
col_img, col_results = st.columns([1, 1], gap="large")

with col_img:
    st.markdown("#### 📷 Input Image")
    st.image(pil_image, use_container_width=True)

with col_results:
    st.markdown("#### 🔬 Detection Results")

    with st.spinner("Running inference…"):
        t_start     = time.perf_counter()
        detections  = run_inference(model, pil_image, conf_threshold, imgsz)
        latency_ms  = (time.perf_counter() - t_start) * 1000

    # Metric row
    m1, m2, m3 = st.columns(3)
    m1.markdown(
        f'<div class="metric-box"><div class="metric-value">{len(detections)}</div>'
        f'<div class="metric-label">Detections</div></div>',
        unsafe_allow_html=True,
    )
    disease_count = sum(1 for d in detections if "healthy" not in d["class_name"].lower())
    m2.markdown(
        f'<div class="metric-box"><div class="metric-value" style="color:#f85149;">{disease_count}</div>'
        f'<div class="metric-label">Diseases</div></div>',
        unsafe_allow_html=True,
    )
    m3.markdown(
        f'<div class="metric-box"><div class="metric-value">{latency_ms:.0f}ms</div>'
        f'<div class="metric-label">Latency</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("")

    if not detections:
        st.markdown(
            '<div class="healthy-banner">'
            '✅ No disease detected — Leaf appears healthy!'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        # Deduplicate for treatment cards (show each class once)
        seen_classes: set[str] = set()
        for det in sorted(detections, key=lambda d: d["confidence"], reverse=True):
            render_treatment_card(det)
            seen_classes.add(det["class_name"])

# Annotated image (full width below)
if detections:
    st.divider()
    st.markdown("#### 🖼️ Annotated Image")
    annotated = draw_detections(pil_image, detections)
    st.image(annotated, use_container_width=True)
