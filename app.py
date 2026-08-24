import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time
from pathlib import Path
from PIL import Image
from collections import Counter
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

# ─────────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HaulVision — AI Truck Detection",
    page_icon="🚛",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────
HF_REPO_ID = "hamidraiz786/HaulVision"
MODEL_FILENAME = "kvision5.pt"
SUPPORTED_IMAGES = ["jpg", "jpeg", "png", "bmp", "webp"]
SUPPORTED_VIDEOS = ["mp4", "avi", "mov", "mkv", "wmv"]

# Color palette for bounding boxes (BGR for OpenCV)
COLORS = [
    (0, 212, 255),    # Cyan
    (255, 107, 53),   # Orange
    (0, 255, 136),    # Green
    (255, 85, 255),   # Pink
    (255, 215, 0),    # Gold
    (100, 149, 237),  # Cornflower
    (255, 99, 71),    # Tomato
    (50, 205, 50),    # Lime
    (238, 130, 238),  # Violet
    (30, 144, 255),   # Dodger Blue
]

# ─────────────────────────────────────────────────────────────
# Custom CSS — Premium Dark Theme
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Import Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    * { font-family: 'Inter', sans-serif; }

    /* ── Main background ── */
    .stApp {
        background: linear-gradient(135deg, #0a0e17 0%, #0E1117 40%, #131922 100%);
    }

    /* ── Hero Header ── */
    .hero-header {
        text-align: center;
        padding: 2rem 1rem 1.5rem 1rem;
        margin-bottom: 1rem;
    }
    .hero-header h1 {
        font-size: 3rem;
        font-weight: 900;
        background: linear-gradient(135deg, #00D4FF 0%, #7B61FF 50%, #FF6B35 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.3rem;
        letter-spacing: -1px;
    }
    .hero-header p {
        color: #8B949E;
        font-size: 1.05rem;
        font-weight: 400;
        max-width: 600px;
        margin: 0 auto;
        line-height: 1.6;
    }
    .hero-badge {
        display: inline-block;
        background: linear-gradient(135deg, rgba(0,212,255,0.15), rgba(123,97,255,0.15));
        border: 1px solid rgba(0,212,255,0.3);
        color: #00D4FF;
        padding: 0.3rem 0.9rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 1rem;
        text-transform: uppercase;
    }

    /* ── Sidebar Styling ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1117 0%, #161B22 100%) !important;
        border-right: 1px solid rgba(0,212,255,0.1);
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #00D4FF;
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
        padding-bottom: 0.4rem;
        border-bottom: 1px solid rgba(0,212,255,0.15);
    }

    /* ── Metric Cards ── */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(22,27,34,0.9), rgba(13,17,23,0.9));
        border: 1px solid rgba(0,212,255,0.15);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        transition: all 0.3s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: rgba(0,212,255,0.4);
        box-shadow: 0 4px 25px rgba(0,212,255,0.1);
        transform: translateY(-2px);
    }
    div[data-testid="stMetric"] label {
        color: #8B949E !important;
        font-weight: 600;
        text-transform: uppercase;
        font-size: 0.7rem;
        letter-spacing: 1px;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #00D4FF !important;
        font-weight: 800;
    }

    /* ── File Uploader ── */
    section[data-testid="stFileUploader"] {
        border: 2px dashed rgba(0,212,255,0.25);
        border-radius: 16px;
        padding: 1rem;
        background: rgba(22,27,34,0.5);
        transition: all 0.3s ease;
    }
    section[data-testid="stFileUploader"]:hover {
        border-color: rgba(0,212,255,0.5);
        background: rgba(22,27,34,0.7);
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #00D4FF 0%, #7B61FF 100%);
        color: #0E1117;
        font-weight: 700;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-size: 0.9rem;
        letter-spacing: 0.5px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0,212,255,0.25);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(0,212,255,0.4);
    }

    /* ── Expander ── */
    .streamlit-expanderHeader {
        background: rgba(22,27,34,0.6);
        border-radius: 10px;
        font-weight: 600;
    }

    /* ── Detection Results Table ── */
    .detection-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        border-radius: 12px;
        overflow: hidden;
        margin-top: 0.5rem;
    }
    .detection-table th {
        background: rgba(0,212,255,0.1);
        color: #00D4FF;
        padding: 0.7rem 1rem;
        text-align: left;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
        border-bottom: 1px solid rgba(0,212,255,0.2);
    }
    .detection-table td {
        padding: 0.6rem 1rem;
        color: #E6EDF3;
        font-size: 0.85rem;
        border-bottom: 1px solid rgba(48,54,61,0.5);
        background: rgba(13,17,23,0.5);
    }
    .detection-table tr:last-child td { border-bottom: none; }
    .detection-table tr:hover td {
        background: rgba(0,212,255,0.05);
    }

    /* ── Status / Info boxes ── */
    .status-box {
        background: linear-gradient(135deg, rgba(0,212,255,0.08), rgba(123,97,255,0.08));
        border: 1px solid rgba(0,212,255,0.2);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin: 1rem 0;
        color: #E6EDF3;
    }
    .status-box.success {
        background: linear-gradient(135deg, rgba(0,255,136,0.08), rgba(0,212,255,0.08));
        border-color: rgba(0,255,136,0.3);
    }
    .status-box.warning {
        background: linear-gradient(135deg, rgba(255,107,53,0.08), rgba(255,215,0,0.08));
        border-color: rgba(255,107,53,0.3);
    }

    /* ── Divider ── */
    .styled-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(0,212,255,0.3), transparent);
        border: none;
        margin: 1.5rem 0;
    }

    /* ── Progress Bar ── */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #00D4FF, #7B61FF);
    }

    /* ── Tab Styling ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(22,27,34,0.5);
        border-radius: 12px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #8B949E;
        font-weight: 600;
        padding: 8px 20px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(0,212,255,0.15), rgba(123,97,255,0.15));
        color: #00D4FF !important;
    }

    /* ── Hide default Streamlit branding ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Model Loading (Cached)
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    """Download model from Hugging Face and load via Ultralytics."""
    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=MODEL_FILENAME,
    )
    model = YOLO(model_path)
    return model


# ─────────────────────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────────────────────
def get_color(class_id: int) -> tuple:
    """Get a consistent color for a given class ID."""
    return COLORS[class_id % len(COLORS)]


def draw_detections(image: np.ndarray, results) -> tuple:
    """
    Draw bounding boxes on the image and return annotated image + detection data.
    Returns: (annotated_image, detections_list)
    """
    annotated = image.copy()
    detections = []

    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue

        for box in boxes:
            # Extract box data
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = result.names[class_id]

            color = get_color(class_id)
            color_bgr = (color[2], color[1], color[0])  # RGB to BGR for OpenCV

            # Draw filled rectangle (semi-transparent overlay)
            overlay = annotated.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color_bgr, -1)
            cv2.addWeighted(overlay, 0.12, annotated, 0.88, 0, annotated)

            # Draw border
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color_bgr, 2)

            # Draw corner accents
            corner_len = min(20, (x2 - x1) // 4, (y2 - y1) // 4)
            thickness = 3
            # Top-left
            cv2.line(annotated, (x1, y1), (x1 + corner_len, y1), color_bgr, thickness)
            cv2.line(annotated, (x1, y1), (x1, y1 + corner_len), color_bgr, thickness)
            # Top-right
            cv2.line(annotated, (x2, y1), (x2 - corner_len, y1), color_bgr, thickness)
            cv2.line(annotated, (x2, y1), (x2, y1 + corner_len), color_bgr, thickness)
            # Bottom-left
            cv2.line(annotated, (x1, y2), (x1 + corner_len, y2), color_bgr, thickness)
            cv2.line(annotated, (x1, y2), (x1, y2 - corner_len), color_bgr, thickness)
            # Bottom-right
            cv2.line(annotated, (x2, y2), (x2 - corner_len, y2), color_bgr, thickness)
            cv2.line(annotated, (x2, y2), (x2, y2 - corner_len), color_bgr, thickness)

            # Label background
            label = f"{class_name} {confidence:.0%}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            font_thickness = 1
            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)

            label_y1 = max(y1 - text_h - 12, 0)
            label_y2 = y1
            cv2.rectangle(annotated, (x1, label_y1), (x1 + text_w + 10, label_y2), color_bgr, -1)
            cv2.putText(
                annotated, label, (x1 + 5, label_y2 - 4),
                font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA
            )

            detections.append({
                "class": class_name,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
            })

    return annotated, detections


def build_detection_table(detections: list) -> str:
    """Build an HTML table from detection results."""
    if not detections:
        return '<div class="status-box warning">⚠️ No objects detected. Try adjusting the confidence threshold.</div>'

    rows = ""
    for i, d in enumerate(detections, 1):
        conf_pct = f"{d['confidence']:.1%}"
        conf_color = "#00FF88" if d["confidence"] >= 0.7 else "#FFD700" if d["confidence"] >= 0.4 else "#FF6B35"
        rows += f"""
        <tr>
            <td>{i}</td>
            <td><strong>{d['class']}</strong></td>
            <td><span style="color:{conf_color}; font-weight:700;">{conf_pct}</span></td>
            <td style="font-family:monospace; font-size:0.75rem; color:#8B949E;">
                [{d['bbox'][0]}, {d['bbox'][1]}, {d['bbox'][2]}, {d['bbox'][3]}]
            </td>
        </tr>"""

    return f"""
    <table class="detection-table">
        <thead><tr>
            <th>#</th><th>Class</th><th>Confidence</th><th>Bounding Box</th>
        </tr></thead>
        <tbody>{rows}</tbody>
    </table>"""


# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0;">
        <div style="font-size: 2.5rem;">🚛</div>
        <div style="font-size: 1.3rem; font-weight: 800;
            background: linear-gradient(135deg, #00D4FF, #7B61FF);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            background-clip: text;">HaulVision</div>
        <div style="color:#8B949E; font-size:0.75rem; margin-top:2px;">v1.0 • AI Truck Detection</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🎯 Detection Mode")
    mode = st.radio(
        "Select input type",
        ["📷 Image", "🎬 Video"],
        label_visibility="collapsed",
        horizontal=True,
    )

    st.markdown("### ⚙️ Model Settings")
    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=1.0,
        value=0.25,
        step=0.05,
        help="Minimum confidence score for detections. Lower = more detections, higher = more precise.",
    )
    iou_threshold = st.slider(
        "NMS IoU Threshold",
        min_value=0.05,
        max_value=1.0,
        value=0.45,
        step=0.05,
        help="Non-Maximum Suppression IoU threshold. Lower = fewer overlapping boxes.",
    )

    if mode == "🎬 Video":
        st.markdown("### 🎞️ Video Settings")
        frame_skip = st.slider(
            "Process Every N Frames",
            min_value=1,
            max_value=10,
            value=2,
            help="Skip frames to speed up processing. 1 = process every frame.",
        )
    else:
        frame_skip = 1

    st.markdown("### ℹ️ About")
    with st.expander("Model Information", expanded=False):
        st.markdown("""
        **Model:** Fine-tuned YOLO  
        **Task:** Object Detection  
        **Optimized for:** Truck identification in highway & logistics environments  
        **Source:** [HuggingFace Hub](https://huggingface.co/hamidraiz786/HaulVision)

        ---

        **Features:**
        - ✅ Real-time inference
        - ✅ High precision in dense traffic
        - ✅ Image & video support
        - ✅ Adjustable confidence & NMS
        """)


# ─────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <div class="hero-badge">⚡ Powered by YOLO</div>
    <h1>HaulVision</h1>
    <p>Fine-tuned AI model for real-time truck identification — optimized for dense highway and logistics environments.</p>
</div>
<div class="styled-divider"></div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Load Model
# ─────────────────────────────────────────────────────────────
with st.spinner("🔄 Loading HaulVision model from Hugging Face..."):
    model = load_model()


# ─────────────────────────────────────────────────────────────
# IMAGE MODE
# ─────────────────────────────────────────────────────────────
if mode == "📷 Image":
    uploaded_file = st.file_uploader(
        "Upload an image for truck detection",
        type=SUPPORTED_IMAGES,
        help="Supported formats: JPG, JPEG, PNG, BMP, WEBP",
    )

    if uploaded_file is not None:
        # Read the image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Run inference
        with st.spinner("🔍 Detecting trucks..."):
            start_time = time.time()
            results = model.predict(
                source=image_rgb,
                conf=confidence,
                iou=iou_threshold,
                verbose=False,
            )
            inference_time = time.time() - start_time

        # Draw detections
        annotated_rgb, detections = draw_detections(image_rgb, results)

        # Metrics Row
        st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("🎯 Detections", len(detections))
        with col2:
            avg_conf = np.mean([d["confidence"] for d in detections]) if detections else 0
            st.metric("📊 Avg Confidence", f"{avg_conf:.1%}")
        with col3:
            unique_classes = len(set(d["class"] for d in detections))
            st.metric("🏷️ Unique Classes", unique_classes)
        with col4:
            st.metric("⚡ Inference Time", f"{inference_time:.2f}s")

        st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)

        # Image comparison
        tab1, tab2, tab3 = st.tabs(["🔍 Detection Result", "📷 Original Image", "📋 Details"])

        with tab1:
            st.image(annotated_rgb, caption="Detected Objects", use_container_width=True)

        with tab2:
            st.image(image_rgb, caption="Original Upload", use_container_width=True)

        with tab3:
            # Class distribution
            if detections:
                st.markdown("#### 📊 Class Distribution")
                class_counts = Counter(d["class"] for d in detections)
                chart_cols = st.columns(min(len(class_counts), 4))
                for i, (cls_name, count) in enumerate(class_counts.most_common()):
                    with chart_cols[i % len(chart_cols)]:
                        st.metric(f"🏷️ {cls_name}", count)

            st.markdown("#### 📋 Detection Table")
            st.markdown(build_detection_table(detections), unsafe_allow_html=True)

        # Download annotated image
        st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)
        annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
        _, img_encoded = cv2.imencode(".png", annotated_bgr)
        st.download_button(
            label="⬇️ Download Annotated Image",
            data=img_encoded.tobytes(),
            file_name=f"haulvision_detected_{uploaded_file.name}",
            mime="image/png",
        )

    else:
        # Empty state
        st.markdown("""
        <div class="status-box" style="text-align:center; padding: 3rem 1.5rem;">
            <div style="font-size: 3.5rem; margin-bottom: 0.8rem;">📷</div>
            <div style="font-size: 1.15rem; font-weight: 600; color: #E6EDF3; margin-bottom: 0.4rem;">
                Upload an image to get started
            </div>
            <div style="color: #8B949E; font-size: 0.9rem;">
                Supports JPG, JPEG, PNG, BMP, WEBP • Max 200MB
            </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# VIDEO MODE
# ─────────────────────────────────────────────────────────────
elif mode == "🎬 Video":
    uploaded_video = st.file_uploader(
        "Upload a video for truck detection",
        type=SUPPORTED_VIDEOS,
        help="Supported formats: MP4, AVI, MOV, MKV, WMV",
    )

    if uploaded_video is not None:
        # Save uploaded video to temp file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())
        tfile.flush()
        input_path = tfile.name

        st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)

        # Preview original
        with st.expander("📹 Preview Original Video", expanded=False):
            st.video(uploaded_video)

        st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)

        # Process video
        if st.button("🚀 Run Detection", use_container_width=True):
            cap = cv2.VideoCapture(input_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # Output file
            output_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps / frame_skip, (width, height))

            # Processing UI
            st.markdown(f"""
            <div class="status-box">
                📊 <strong>Video Info:</strong> {total_frames} frames • {fps:.0f} FPS • {width}×{height}px
                • Processing every {frame_skip} frame(s) → ~{total_frames // frame_skip} frames to analyze
            </div>
            """, unsafe_allow_html=True)

            progress_bar = st.progress(0, text="Processing video...")
            frame_display = st.empty()
            metrics_placeholder = st.empty()

            all_detections = []
            frame_count = 0
            processed_count = 0
            start_time = time.time()

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                if frame_count % frame_skip != 0:
                    continue

                processed_count += 1
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Run inference
                results = model.predict(
                    source=frame_rgb,
                    conf=confidence,
                    iou=iou_threshold,
                    verbose=False,
                )

                annotated_rgb, detections = draw_detections(frame_rgb, results)
                all_detections.extend(detections)

                # Write to output video
                annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
                writer.write(annotated_bgr)

                # Update progress
                progress = frame_count / total_frames
                progress_bar.progress(
                    min(progress, 1.0),
                    text=f"Processing frame {frame_count}/{total_frames} • {len(detections)} detections in current frame",
                )

                # Show preview every 10 processed frames
                if processed_count % 10 == 0:
                    frame_display.image(annotated_rgb, caption=f"Frame {frame_count}", use_container_width=True)

            cap.release()
            writer.release()

            elapsed = time.time() - start_time
            progress_bar.progress(1.0, text="✅ Processing complete!")

            # Final metrics
            st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("🎯 Total Detections", len(all_detections))
            with m2:
                avg_conf = np.mean([d["confidence"] for d in all_detections]) if all_detections else 0
                st.metric("📊 Avg Confidence", f"{avg_conf:.1%}")
            with m3:
                st.metric("🎞️ Frames Processed", processed_count)
            with m4:
                st.metric("⏱️ Total Time", f"{elapsed:.1f}s")

            # Class distribution
            if all_detections:
                st.markdown("#### 📊 Detection Summary Across Video")
                class_counts = Counter(d["class"] for d in all_detections)
                summary_cols = st.columns(min(len(class_counts), 6))
                for i, (cls_name, count) in enumerate(class_counts.most_common()):
                    with summary_cols[i % len(summary_cols)]:
                        st.metric(f"🏷️ {cls_name}", count)

            st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)

            # Convert to H264 for browser playback using ffmpeg if available
            output_h264 = output_path.replace(".mp4", "_h264.mp4")
            try:
                import subprocess
                subprocess.run(
                    ["ffmpeg", "-y", "-i", output_path, "-vcodec", "libx264",
                     "-acodec", "aac", "-movflags", "+faststart", output_h264],
                    capture_output=True, timeout=300,
                )
                if os.path.exists(output_h264) and os.path.getsize(output_h264) > 0:
                    final_output = output_h264
                else:
                    final_output = output_path
            except Exception:
                final_output = output_path

            # Play & download result
            st.markdown("#### 🎬 Detection Result Video")
            st.video(final_output)

            with open(final_output, "rb") as f:
                st.download_button(
                    label="⬇️ Download Annotated Video",
                    data=f.read(),
                    file_name=f"haulvision_detected_{uploaded_video.name}",
                    mime="video/mp4",
                )

            # Cleanup temp files
            try:
                os.unlink(input_path)
                os.unlink(output_path)
                if output_h264 != output_path and os.path.exists(output_h264):
                    os.unlink(output_h264)
            except Exception:
                pass

    else:
        # Empty state
        st.markdown("""
        <div class="status-box" style="text-align:center; padding: 3rem 1.5rem;">
            <div style="font-size: 3.5rem; margin-bottom: 0.8rem;">🎬</div>
            <div style="font-size: 1.15rem; font-weight: 600; color: #E6EDF3; margin-bottom: 0.4rem;">
                Upload a video to get started
            </div>
            <div style="color: #8B949E; font-size: 0.9rem;">
                Supports MP4, AVI, MOV, MKV, WMV • Max 200MB
            </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="styled-divider"></div>
<div style="text-align: center; padding: 1.5rem 0; color: #484F58; font-size: 0.8rem;">
    <strong style="color:#8B949E;">HaulVision</strong> • Built with Streamlit & Ultralytics YOLO
    • Model hosted on <a href="https://huggingface.co/hamidraiz786/HaulVision" target="_blank"
    style="color:#00D4FF; text-decoration:none;">🤗 Hugging Face</a>
</div>
""", unsafe_allow_html=True)
