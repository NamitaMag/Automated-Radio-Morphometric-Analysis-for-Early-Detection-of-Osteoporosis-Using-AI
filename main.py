import json
import time
from pathlib import Path

import streamlit as st
from PIL import Image
import requests


ANNOTATION_PATH = "/Users/vrashankshetty/Documents/Capstone/demo/annotation.json"
PREDICT_URL = "http://0.0.0.0:8000/predict"
# ----------------------------
# Page config
# ----------------------------
st.set_page_config(
    page_title="Osteoporosis Screening • Hybrid Ensemble Demo",
    page_icon="🦴",
    layout="wide",
)

# ----------------------------
# Styling
# ----------------------------
st.markdown(
    """
    <style>
            .block-container { padding-top: 2.25rem; padding-bottom: 2rem; }
            .title {
                font-size: 1.8rem;
                font-weight: 800;
                margin-bottom: 0.25rem;
                line-height: 1.25;
                word-break: break-word;
            }
      .subtitle { color: rgba(255,255,255,0.7); margin-bottom: 1.25rem; }
      .card {
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 16px;
        padding: 16px 16px;
        background: rgba(255,255,255,0.03);
      }
      .pill {
        display: inline-block;
        padding: 6px 10px;
        border-radius: 999px;
        border: 1px solid rgba(255,255,255,0.14);
        background: rgba(255,255,255,0.06);
        font-size: 0.85rem;
        margin-right: 8px;
      }
      .good { border-color: rgba(52,211,153,0.35); background: rgba(52,211,153,0.08); }
      .warn { border-color: rgba(251,191,36,0.35); background: rgba(251,191,36,0.08); }
      .bad  { border-color: rgba(248,113,113,0.35); background: rgba(248,113,113,0.08); }
      .step-title { font-size: 1.05rem; font-weight: 700; margin-bottom: 0.25rem; }
      .muted { color: rgba(255,255,255,0.7); }
      .big-result {
        font-size: 1.4rem;
        font-weight: 900;
        padding: 14px 16px;
        border-radius: 14px;
        border: 1px solid rgba(248,113,113,0.40);
        background: rgba(248,113,113,0.12);
      }
            div[data-testid="column"]:nth-of-type(2) {
                padding-left: 1rem;
            }
    </style>
    """,
    unsafe_allow_html=True
)

# ----------------------------
# Helpers
# ----------------------------
def normalize_filename(name: str) -> str:
    return Path(name).name

def load_annotations(json_bytes: bytes) -> dict:
    return json.loads(json_bytes.decode("utf-8"))

def roi_xywh_to_xyxy(roi: dict):
    """
    roi: {"x": int, "y": int, "width": int, "height": int}
    returns [x1, y1, x2, y2]
    """
    if not isinstance(roi, dict):
        return None
    for k in ("x", "y", "width", "height"):
        if k not in roi:
            return None
    x1 = int(roi["x"])
    y1 = int(roi["y"])
    x2 = x1 + int(roi["width"])
    y2 = y1 + int(roi["height"])
    return [x1, y1, x2, y2]

def safe_crop(img: Image.Image, xyxy):
    if xyxy is None:
        return None
    w, h = img.size
    x1, y1, x2, y2 = xyxy
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(1, min(w, x2))
    y2 = max(1, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return img.crop((x1, y1, x2, y2))

def format_prob(value) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "N/A"

def call_prediction_api(image_file, left_roi: dict, right_roi: dict, threshold: float = 0.5) -> dict:
    files = {
        "image": (
            image_file.name,
            image_file.getvalue(),
            image_file.type or "application/octet-stream",
        )
    }
    data = {
        "left_x": int(left_roi.get("x", 0)),
        "left_y": int(left_roi.get("y", 0)),
        "left_w": int(left_roi.get("width", 0)),
        "left_h": int(left_roi.get("height", 0)),
        "right_x": int(right_roi.get("x", 0)),
        "right_y": int(right_roi.get("y", 0)),
        "right_w": int(right_roi.get("width", 0)),
        "right_h": int(right_roi.get("height", 0)),
        "threshold": threshold,
    }
    response = requests.post(PREDICT_URL, files=files, data=data, timeout=60)
    response.raise_for_status()
    return response.json()

# ----------------------------
# Header
# ----------------------------
st.markdown('<div class="title">🦴 Osteoporosis Screening • Hybrid Ensemble Demo UI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Prototype step-by-step pipeline: ROI detection → Hybrid Ensemble inference → Diagnosis</div>',
    unsafe_allow_html=True
)

simulate_delay = True
delay_seconds = 3

# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    st.markdown("### Inputs")
    img_file = st.file_uploader("Upload panoramic X-ray image", type=["png", "jpg", "jpeg"])

# ----------------------------
# Layout
# ----------------------------
colA, colB = st.columns([1.1, 0.9], gap="large")

with colA:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### 1) Input Preview")
    if img_file is None:
        st.info("Upload an image to start.")
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        image = Image.open(img_file).convert("RGB")
        st.image(image, caption=f"Uploaded image: {normalize_filename(img_file.name)}", width=700)
        st.markdown(
            f"""
            <div style="margin-top: 10px;">
              <span class="pill good">Input ready</span>
              <span class="pill">{image.size[0]}×{image.size[1]}</span>
              <span class="pill">Panoramic X-ray</span>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown("</div>", unsafe_allow_html=True)

with colB:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### 2) Pipeline Status")
    st.write("Click run to see each stage.")
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("")
run = st.button("▶ Run Step-by-Step Inference", type="primary")

status_placeholder = colB.empty()
roi_placeholder = st.empty()

if run:
    if not ANNOTATION_PATH:
        st.error("Annotation path is empty. Please set ANNOTATION_PATH inside code.")
        st.stop()

    with open(ANNOTATION_PATH, "r") as f:
        ann = json.load(f)
    fname = normalize_filename(img_file.name)

    # Step 1: Match
    with status_placeholder.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="step-title">Step 1 — Match image with annotations</div>', unsafe_allow_html=True)

        if simulate_delay:
            with st.spinner("Searching annotation.json..."):
                time.sleep(delay_seconds * 0.35)

        if fname not in ann:
            st.markdown('<span class="pill bad">Not found</span>', unsafe_allow_html=True)
            st.error(f"Could not find **{fname}** as a key in annotation.json.")
            st.markdown("</div>", unsafe_allow_html=True)
            st.stop()

        st.markdown('<span class="pill good">Matched</span>', unsafe_allow_html=True)
        st.caption(f"Found ROIs for: {fname}")
        st.markdown("</div>", unsafe_allow_html=True)

    # Extract ROIs (your exact schema)
    entry = ann[fname]
    left_xyxy = roi_xywh_to_xyxy(entry.get("Left"))
    right_xyxy = roi_xywh_to_xyxy(entry.get("Right"))

    # Step 2: YOLO detection stage
    with status_placeholder.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="step-title">Step 2 — Detecting mandibular regions</div>', unsafe_allow_html=True)

        prog = st.progress(0, text="Initializing region detector...")
        if simulate_delay: time.sleep(delay_seconds * 0.20)
        prog.progress(35, text="Detecting left ROI...")
        if simulate_delay: time.sleep(delay_seconds * 0.25)
        prog.progress(70, text="Detecting right ROI...")
        if simulate_delay: time.sleep(delay_seconds * 0.25)
        prog.progress(100, text="ROI detection complete ✅")

        if left_xyxy is None or right_xyxy is None:
            st.markdown('<span class="pill warn">ROI missing</span>', unsafe_allow_html=True)
            st.warning("Left/Right ROI not found or malformed. Expected x,y,width,height.")
        else:
            st.markdown('<span class="pill good">Regions detected</span>', unsafe_allow_html=True)
            st.caption("Prototype: displaying ROIs from your Left/Right annotations to simulate detected regions.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Show ROI crops
    image = Image.open(img_file).convert("RGB")
    left_crop = safe_crop(image, left_xyxy)
    right_crop = safe_crop(image, right_xyxy)

    with roi_placeholder.container():
        st.markdown("### 3) Extracted Regions (Left / Right)")
        c1, c2 = st.columns(2, gap="large")

        with c1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**Left ROI**")
            if left_crop is None:
                st.info("Left ROI not available.")
            else:
                st.image(left_crop, width=320)
                st.caption(f"bbox (x1,y1,x2,y2): {left_xyxy}")
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**Right ROI**")
            if right_crop is None:
                st.info("Right ROI not available.")
            else:
                st.image(right_crop, width=320)
                st.caption(f"bbox (x1,y1,x2,y2): {right_xyxy}")
            st.markdown("</div>", unsafe_allow_html=True)

    prediction_response = None

    # Step 3: Hybrid Ensemble inference stage
    with status_placeholder.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="step-title">Step 3 — Hybrid Ensemble inference</div>', unsafe_allow_html=True)
        st.markdown(
            '<span class="pill">ResNet-50 (CNN)</span>'
            '<span class="pill">DeiT (ViT)</span>'
            '<span class="pill">Soft-voting</span>',
            unsafe_allow_html=True
        )

        if simulate_delay:
            with st.spinner("Hybrid ensemble model is extracting features and predicting..."):
                time.sleep(delay_seconds * 0.9)

        if left_xyxy is None or right_xyxy is None:
            st.warning("Skipping API call because ROI data is missing.")
        else:
            try:
                prediction_response = call_prediction_api(
                    img_file,
                    entry.get("Left", {}),
                    entry.get("Right", {}),
                    threshold=0.5,
                )
            except requests.RequestException as exc:
                st.error(f"API request failed: {exc}")
                st.markdown("</div>", unsafe_allow_html=True)
                st.stop()

        st.success("Inference complete ✅")
        st.markdown("</div>", unsafe_allow_html=True)

    # Step 4: Diagnosis
    with status_placeholder.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="step-title">Step 4 — Diagnosis</div>', unsafe_allow_html=True)
        if prediction_response:
            label = prediction_response.get("prediction_label", "Unknown")
            ensemble = prediction_response.get("probabilities", {}).get("ensemble", {})
            absent = format_prob(ensemble.get("absent"))
            present = format_prob(ensemble.get("present"))
            st.markdown(f'<div class="big-result">{label}</div>', unsafe_allow_html=True)
            st.markdown(
                f"<span class='pill'>Ensemble absent: {absent}</span>"
                f"<span class='pill'>Ensemble present: {present}</span>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="big-result">Prediction unavailable</div>', unsafe_allow_html=True)
            st.caption("No prediction response returned from the API.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Step 5: Grad-CAM Visualization
    if prediction_response and prediction_response.get("cams"):
        cams = prediction_response["cams"]
        
        if "error" in cams:
            st.warning(f"Grad-CAM visualization unavailable: {cams['error']}")
        else:
            st.markdown("### 5) Model Attention (Grad-CAM)")
            st.caption("Heatmaps showing which regions the ResNet model focused on for its prediction.")
            
            if simulate_delay:
                with st.spinner("Generating Grad-CAM visualizations..."):
                    time.sleep(delay_seconds * 0.4)
            
            cam_col1, cam_col2 = st.columns(2, gap="large")
            
            with cam_col1:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown("**Left ROI Attention**")
                left_cam_url = cams.get("left_cam_url")
                if left_cam_url:
                    cam_full_url = f"http://localhost:8000{left_cam_url}"
                    st.image(cam_full_url, width=320)
                else:
                    st.info("Left CAM not available")
                st.markdown("</div>", unsafe_allow_html=True)
            
            with cam_col2:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown("**Right ROI Attention**")
                right_cam_url = cams.get("right_cam_url")
                if right_cam_url:
                    cam_full_url = f"http://localhost:8000{right_cam_url}"
                    st.image(cam_full_url, width=320)
                else:
                    st.info("Right CAM not available")
                st.markdown("</div>", unsafe_allow_html=True)

    st.success("Done! Step-by-step inference complete. ✅")

else:
    with status_placeholder.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="step-title">Waiting</div>', unsafe_allow_html=True)
        st.markdown('<span class="pill">Upload files</span><span class="pill">Click Run</span>', unsafe_allow_html=True)
        st.markdown('<div class="muted">The demo will show ROI detection → Hybrid Ensemble inference → diagnosis.</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
