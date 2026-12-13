
from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from html import escape

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf
from PIL import Image, ImageOps


# -----------------------------------------------------------------------------
# PAGE SETTINGS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Image Recognition System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR
MODEL_PATH = BASE_DIR / "best_cnn_model.keras"

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
    "Human",
    "Food",
    "Electronic Devices",
    "Tree",
    "Building",
]


# -----------------------------------------------------------------------------
# THEME / STYLING
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --gold: #e9b94f;
        --gold-light: #ffdf86;
        --gold-dark: #91641e;
        --panel: #101012;
        --panel-2: #171719;
        --muted: #aaa7a0;
    }

    html, body, [data-testid="stAppViewContainer"], .stApp {
        background: #070708 !important;
        color: #f5f1e8 !important;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    .block-container {
        max-width: 1450px !important;
        padding-top: 1.1rem !important;
        padding-bottom: 1.6rem !important;
    }

    section[data-testid="stSidebar"] {
        min-width: 272px !important;
        max-width: 272px !important;
        background:
            radial-gradient(circle at 50% 10%, rgba(28, 75, 103, .18), transparent 30%),
            linear-gradient(180deg, #090a0d 0%, #08090b 65%, #090909 100%) !important;
        border-right: 1px solid rgba(205, 151, 47, .68);
    }

    section[data-testid="stSidebar"] > div {
        padding: .55rem .85rem 1rem .85rem !important;
    }

    section[data-testid="stSidebar"] [data-testid="stImage"] {
        display: flex;
        justify-content: center;
    }

    section[data-testid="stSidebar"] [data-testid="stImage"] img {
        object-fit: contain;
    }

    .sidebar-divider {
        height: 1px;
        margin: 17px 0 17px 0;
        background: linear-gradient(90deg, transparent, #b88732, #ffe18c, #b88732, transparent);
        box-shadow: 0 0 8px rgba(239, 183, 70, .55);
    }

    .sidebar-model-title {
        color: #e9b94f;
        font-size: 18px;
        font-weight: 750;
        margin: 2px 0 12px 0;
        white-space: nowrap;
    }

    .model-table {
        display: grid;
        grid-template-columns: 78px 12px 1fr;
        row-gap: 7px;
        color: #e9e7e2;
        font-size: 14px;
        line-height: 1.35;
    }

    .model-label { color: #d7d3cb; }
    .model-value { color: #f4f1e9; }

    section[data-testid="stSidebar"] .stButton button {
        min-height: 54px;
        border-radius: 13px;
        font-size: 17px;
        font-weight: 750;
        letter-spacing: .2px;
        transition: all .15s ease-in-out;
    }

    .st-key-nav_predict button {
        background: linear-gradient(105deg, #f5c34f, #ffe18b) !important;
        color: #171109 !important;
        border: 1px solid #ffe08b !important;
        box-shadow: 0 0 13px rgba(236, 178, 57, .38) !important;
    }

    .st-key-nav_discover button {
        background: rgba(11, 11, 12, .88) !important;
        color: #edbd51 !important;
        border: 1px solid #b98524 !important;
    }

    .st-key-nav_predict button:hover,
    .st-key-nav_discover button:hover {
        border-color: #ffe18c !important;
        box-shadow: 0 0 16px rgba(236, 178, 57, .4) !important;
    }

    .sidebar-footer {
        color: #f3bd3e;
        font-size: 17px;
        font-style: italic;
        line-height: 1.35;
        text-align: center;
        margin-top: -3px;
        padding-bottom: 4px;
    }

    .hero {
        position: relative;
        text-align: center;
        padding: 4px 8px 17px 8px;
        margin: 0 0 18px 0;
        border-bottom: 1px solid rgba(195, 145, 47, .58);
        background:
            radial-gradient(circle at 8% 55%, rgba(255, 206, 91, .8) 0 2px, transparent 4px),
            radial-gradient(circle at 91% 34%, rgba(255, 206, 91, .8) 0 2px, transparent 4px),
            radial-gradient(ellipse at 50% 0%, rgba(177, 124, 31, .14), transparent 62%);
    }

    .hero::before {
        content: "";
        position: absolute;
        left: -18px;
        right: -18px;
        top: 57%;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(201,151,55,.42) 8%, transparent 24%, transparent 76%, rgba(201,151,55,.42) 92%, transparent);
        pointer-events: none;
    }

    .hero-title {
        color: #f6ce6d;
        font-size: clamp(27px, 3.2vw, 47px);
        line-height: 1.12;
        font-weight: 900;
        letter-spacing: 1.3px;
        text-shadow: 0 0 18px rgba(238, 178, 56, .35);
        margin: 0;
    }

    .hero-subtitle {
        color: #e4e0da;
        font-size: clamp(14px, 1.5vw, 21px);
        font-style: italic;
        margin-top: 7px;
    }

    .section-heading {
        color: #f3c64f;
        font-size: 20px;
        font-weight: 800;
        margin: 0 0 13px 0;
        line-height: 1.25;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(145deg, rgba(23, 23, 24, .98), rgba(10, 10, 11, .98)) !important;
        border: 1px solid rgba(188, 139, 47, .78) !important;
        border-radius: 20px !important;
        box-shadow: inset 0 1px 0 rgba(255, 219, 126, .05), 0 0 18px rgba(0, 0, 0, .24);
    }

    div[data-testid="stVerticalBlockBorderWrapper"]:has(.upload-panel-title),
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.detected-panel-title) {
        min-height: 405px;
    }

    div[data-testid="stVerticalBlockBorderWrapper"]:has(.probabilities-title) {
        padding-top: 5px;
        padding-bottom: 5px;
    }

    .upload-panel-title, .detected-panel-title {
        color: #f4c64f;
        font-size: 21px;
        font-weight: 800;
        margin: 0 0 13px 0;
    }

    .upload-placeholder {
        min-height: 230px;
        border: 1px solid rgba(151, 151, 151, .25);
        background: linear-gradient(145deg, #1a1a1c, #111113);
        border-radius: 12px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        color: #a9a6a0;
        text-align: center;
        gap: 8px;
        margin: 8px 0 13px 0;
    }

    .upload-placeholder .upload-symbol {
        color: #e9b94f;
        font-size: 42px;
        line-height: 1;
    }

    [data-testid="stFileUploader"] {
        margin-bottom: 7px;
    }

    [data-testid="stFileUploaderDropzone"] {
        min-height: 58px !important;
        padding: 7px 11px !important;
        border: 1px solid rgba(207, 164, 78, .75) !important;
        border-radius: 11px !important;
        background: #121214 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: space-between !important;
    }

    [data-testid="stFileUploaderDropzone"]::before {
        content: "Choose an image...";
        color: #d0ccc5;
        font-size: 14px;
        margin-left: 7px;
        margin-right: auto;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] {
        display: none !important;
    }

    [data-testid="stFileUploaderDropzone"] button {
        background: #171719 !important;
        color: #f4cb61 !important;
        border: 1px solid #c99a3b !important;
        border-radius: 8px !important;
    }

    [data-testid="stImage"] img {
        border-radius: 10px;
        object-fit: contain;
    }

    div[data-testid="stVerticalBlockBorderWrapper"]:has(.upload-panel-title) [data-testid="stImage"],
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.detected-panel-title) [data-testid="stImage"] {
        display: flex;
        justify-content: center;
    }

    .recognition-pill {
        display: inline-block;
        color: #ffe18a;
        border: 1px solid #d8a83f;
        border-radius: 9px;
        padding: 7px 12px;
        font-size: 13px;
        font-weight: 800;
        letter-spacing: .35px;
        box-shadow: 0 0 10px rgba(235, 177, 55, .16);
        margin: 7px 0 8px 0;
    }

    .recognized-name {
        color: #f4cf72;
        font-size: clamp(32px, 3.5vw, 52px);
        font-weight: 900;
        line-height: 1.08;
        margin: 3px 0 13px 0;
        text-shadow: 0 0 13px rgba(231, 181, 76, .22);
    }

    .confidence-label {
        color: #d5d2ce;
        font-weight: 700;
        font-size: 14px;
        letter-spacing: .3px;
        margin-top: 7px;
    }

    .confidence-value {
        color: #ffffff;
        font-size: clamp(28px, 3vw, 43px);
        font-weight: 850;
        line-height: 1.2;
        margin-top: 5px;
    }

    .result-divider {
        height: 1px;
        margin: 14px 0 11px 0;
        background: linear-gradient(90deg, transparent, #b88732, #ffdb75, #b88732, transparent);
    }

    .success-line {
        color: #eec14e;
        font-weight: 750;
        text-align: center;
        font-size: 14px;
        padding: 2px 0 0 0;
    }

    .probabilities-title {
        color: #f3c64f;
        font-size: 21px;
        font-weight: 850;
        margin: 0 0 15px 0;
    }

    .prob-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        column-gap: 22px;
    }

    .prob-column:first-child {
        padding-right: 18px;
        border-right: 1px solid rgba(195, 145, 47, .25);
    }

    .prob-row {
        display: grid;
        grid-template-columns: 125px minmax(80px, 1fr) 64px;
        align-items: center;
        gap: 10px;
        min-height: 39px;
        margin: 2px 0;
        color: #f0eee8;
        font-size: 14px;
    }

    .prob-name { font-weight: 650; }
    .prob-value { color: #f6f3ec; text-align: right; font-variant-numeric: tabular-nums; }

    .prob-track {
        height: 14px;
        width: 100%;
        background: linear-gradient(90deg, #303033, #3b3b3d);
        border-radius: 20px;
        overflow: hidden;
        box-shadow: inset 0 1px 3px rgba(0,0,0,.55);
    }

    .prob-fill {
        height: 100%;
        min-width: 2px;
        background: linear-gradient(90deg, #e7b33f, #ffdc72);
        border-radius: 20px;
        box-shadow: 0 0 7px rgba(245, 192, 74, .45);
    }

    .empty-probability {
        color: #aaa7a0;
        background: rgba(255,255,255,.025);
        border: 1px dashed rgba(195,145,47,.35);
        border-radius: 11px;
        padding: 17px;
        font-size: 14px;
    }

    .st-key-recognize_image button {
        background: linear-gradient(105deg, #e8b43d, #ffe18b) !important;
        color: #171109 !important;
        border: 1px solid #ffe18b !important;
        border-radius: 12px !important;
        min-height: 50px;
        font-size: 16px;
        font-weight: 900;
        box-shadow: 0 0 13px rgba(236, 178, 57, .28);
    }

    .st-key-recognize_image button:hover {
        filter: brightness(1.08);
        border-color: #fff0b8 !important;
    }

    .footer-note {
        color: #77736b;
        font-size: 11px;
        text-align: center;
        letter-spacing: .7px;
        margin-top: 12px;
    }

    .discover-card-title {
        color: #f2c65a;
        font-size: 21px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .discover-card-text {
        color: #d0ccc4;
        font-size: 15px;
        line-height: 1.65;
    }

    @media (max-width: 900px) {
        section[data-testid="stSidebar"] {
            min-width: 250px !important;
            max-width: 250px !important;
        }
        .prob-row {
            grid-template-columns: 90px minmax(55px, 1fr) 55px;
            gap: 7px;
            font-size: 12px;
        }
        .prob-grid { column-gap: 12px; }
        .prob-column:first-child { padding-right: 10px; }
    }

    @media (max-width: 650px) {
        .hero-title { font-size: 25px; }
        .prob-grid { grid-template-columns: 1fr; }
        .prob-column:first-child {
            border-right: 0;
            padding-right: 0;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# MODEL / IMAGE HELPERS
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the trained CNN model...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "best_cnn_model.keras was not found beside app.py. "
            "Upload the trained model file to the GitHub repository root."
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    if model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError(
            f"Model has {model.output_shape[-1]} output classes, "
            f"but app.py has {len(CLASS_NAMES)} class names. "
            "Please upload the correct 15-class model."
        )

    return model


def make_preview(image: Image.Image, max_width: int, max_height: int) -> Image.Image:
    """Resize without cropping or adding blank padding; preserve aspect ratio."""
    preview = ImageOps.exif_transpose(image).convert("RGB").copy()
    preview.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
    return preview


def render_probability_html(probabilities: np.ndarray) -> str:
    """Display all 15 class probabilities in two columns."""

    if len(probabilities) != len(CLASS_NAMES):
        raise ValueError(
            f"Expected {len(CLASS_NAMES)} probabilities, "
            f"but received {len(probabilities)}."
        )

    left_items = []
    right_items = []

    for index, (class_name, probability) in enumerate(
        zip(CLASS_NAMES, probabilities)
    ):
        percentage = float(probability) * 100.0
        safe_name = escape(class_name.title())
        bar_width = max(0.6, min(100.0, percentage))

        row = f"""
        <div class="prob-row">
            <span class="prob-name">{safe_name}</span>
            <div class="prob-track">
                <div class="prob-fill" style="width:{bar_width:.4f}%;"></div>
            </div>
            <span class="prob-value">{percentage:.2f}%</span>
        </div>
        """

        if index < 8:
            left_items.append(row)
        else:
            right_items.append(row)

    return f"""<!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8">
      <style>
        * {{ box-sizing: border-box; }}
        html, body {{
            margin: 0;
            padding: 0;
            background: transparent;
            color: #f0eee8;
            font-family: Arial, sans-serif;
            overflow: hidden;
        }}
        .prob-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            column-gap: 22px;
            width: 100%;
        }}
        .prob-column:first-child {{
            padding-right: 18px;
            border-right: 1px solid rgba(195,145,47,.25);
        }}
        .prob-row {{
            display: grid;
            grid-template-columns: 125px minmax(65px,1fr) 64px;
            align-items: center;
            gap: 10px;
            min-height: 39px;
            margin: 2px 0;
            font-size: 14px;
        }}
        .prob-name {{
            font-weight: 650;
            white-space: nowrap;
        }}
        .prob-value {{
            color: #f6f3ec;
            text-align: right;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }}
        .prob-track {{
            height: 14px;
            width: 100%;
            background: linear-gradient(90deg,#303033,#3b3b3d);
            border-radius: 20px;
            overflow: hidden;
            box-shadow: inset 0 1px 3px rgba(0,0,0,.55);
        }}
        .prob-fill {{
            height: 100%;
            background: linear-gradient(90deg,#e7b33f,#ffdc72);
            border-radius: 20px;
            box-shadow: 0 0 7px rgba(245,192,74,.45);
        }}
        @media (max-width: 700px) {{
          .prob-grid {{ grid-template-columns: 1fr; }}
          .prob-column:first-child {{
              padding-right: 0;
              border-right: 0;
          }}
          .prob-row {{
              grid-template-columns: 90px minmax(45px,1fr) 55px;
              gap: 7px;
              font-size: 12px;
          }}
        }}
      </style>
    </head>
    <body>
      <div class="prob-grid">
        <div class="prob-column">{''.join(left_items)}</div>
        <div class="prob-column">{''.join(right_items)}</div>
      </div>
    </body>
    </html>"""


# -----------------------------------------------------------------------------
# SIDEBAR: DECORATIVE ART, NAVIGATION, MODEL DETAILS
# -----------------------------------------------------------------------------
if "active_page" not in st.session_state:
    st.session_state.active_page = "Predict"

if st.session_state.active_page == "Predict":
    st.markdown("""
    <style>
    .st-key-nav_predict button {
        background: linear-gradient(105deg, #f5c34f, #ffe18b) !important;
        color: #171109 !important;
        border: 1px solid #ffe08b !important;
        box-shadow: 0 0 13px rgba(236, 178, 57, .38) !important;
    }
    .st-key-nav_discover button {
        background: rgba(11, 11, 12, .88) !important;
        color: #edbd51 !important;
        border: 1px solid #b98524 !important;
        box-shadow: none !important;
    }
    </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <style>
    .st-key-nav_discover button {
        background: linear-gradient(105deg, #f5c34f, #ffe18b) !important;
        color: #171109 !important;
        border: 1px solid #ffe08b !important;
        box-shadow: 0 0 13px rgba(236, 178, 57, .38) !important;
    }
    .st-key-nav_predict button {
        background: rgba(11, 11, 12, .88) !important;
        color: #edbd51 !important;
        border: 1px solid #b98524 !important;
        box-shadow: none !important;
    }
    </style>
    """, unsafe_allow_html=True)

with st.sidebar:
    head_path = ASSET_DIR / "ai_head.png"
    globe_path = ASSET_DIR / "gold_globe.png"

    if head_path.exists():
        st.image(str(head_path), width=235)
    else:
        st.markdown("<div style='height:90px'></div>", unsafe_allow_html=True)

    if st.button("✦　Predict", key="nav_predict", use_container_width=True):
        st.session_state.active_page = "Predict"

    if st.button("▥　Discover", key="nav_discover", use_container_width=True):
        st.session_state.active_page = "Discover"

    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-model-title">⚙️ Model Information</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="model-table">
            <span class="model-label">Model</span><span>:</span><span class="model-value">CNN</span>
            <span class="model-label">Dataset</span><span>:</span><span class="model-value">CIFAR-10 + CIFAR-100</span>
            <span class="model-label">Classes</span><span>:</span><span class="model-value">15</span>
            <span class="model-label">Input</span><span>:</span><span class="model-value">32 × 32</span>
            <span class="model-label">Accuracy</span><span>:</span><span class="model-value">71.4%</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

    if globe_path.exists():
        st.image(str(globe_path), width=235)

    st.markdown(
        '<div class="sidebar-footer">AI-Powered<br>Image Recognition</div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# PREDICT PAGE
# -----------------------------------------------------------------------------
if st.session_state.active_page == "Predict":
    st.markdown(
        """
        <div class="hero">
            <div class="hero-title">COLOR IMAGE CLASSIFICATION</div>
            <div class="hero-subtitle">Upload a colour image and discover what it is!</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_panel, right_panel = st.columns([0.9, 1.1], gap="small")

    uploaded_file = None
    uploaded_image = None
    image_id = None
    image_bytes = None

    with left_panel:
        with st.container(border=True):
            st.markdown(
                '<div class="upload-panel-title">☁️　Upload an Image</div>',
                unsafe_allow_html=True,
            )

            uploaded_file = st.file_uploader(
                "Choose an image...",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
                key="image_uploader",
            )

            if uploaded_file is not None:
                image_bytes = uploaded_file.getvalue()
                image_id = hashlib.sha256(image_bytes).hexdigest()

                try:
                    uploaded_image = Image.open(BytesIO(image_bytes))
                    uploaded_image = ImageOps.exif_transpose(uploaded_image).convert("RGB")
                    left_preview = make_preview(uploaded_image, 420, 245)
                    st.image(left_preview, width=left_preview.width)

                except Exception as image_error:
                    st.error(f"The selected image could not be opened: {image_error}")
                    uploaded_image = None

            else:
                st.markdown(
                    """
                    <div class="upload-placeholder">
                        <div class="upload-symbol">⇧</div>
                        <div style="font-size:16px;color:#e2c16e;font-weight:700;">Ready for Recognition</div>
                        <div style="font-size:13px;">Choose an image to begin</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            recognize_clicked = st.button(
                "⌕　RECOGNIZE IMAGE",
                use_container_width=True,
                disabled=uploaded_image is None,
                key="recognize_image",
            )

            if recognize_clicked and uploaded_image is not None and image_id is not None:
                try:
                    model = load_model()

                    with st.spinner("Analyzing image..."):
                        model_image = uploaded_image.resize(
                            (32, 32),
                            Image.Resampling.LANCZOS,
                        )

                        image_array = np.asarray(
                            model_image,
                            dtype=np.float32,
                        ) / 255.0

                        image_array = np.expand_dims(image_array, axis=0)

                        raw_predictions = model.predict(
                            image_array,
                            verbose=0,
                        )[0]

                        if len(raw_predictions) != len(CLASS_NAMES):
                            raise ValueError(
                                f"The model returned {len(raw_predictions)} "
                                f"probabilities instead of {len(CLASS_NAMES)}."
                            )

                        best_index = int(np.argmax(raw_predictions))

                        st.session_state.prediction_result = {
                            "image_id": image_id,
                            "predicted_class": CLASS_NAMES[best_index],
                            "confidence": float(raw_predictions[best_index]) * 100.0,
                            "probabilities": raw_predictions.astype(float).tolist(),
                        }

                    st.rerun()

                except Exception as prediction_error:
                    st.error(f"Prediction failed: {prediction_error}")

    with right_panel:
        with st.container(border=True):
            st.markdown(
                '<div class="detected-panel-title"><span>⊙　Detected Object</span><span class="verified-seal">✓</span></div>',
                unsafe_allow_html=True,
            )

            result = st.session_state.get("prediction_result")

            result_is_current = (
                result is not None
                and image_id is not None
                and result.get("image_id") == image_id
                and uploaded_image is not None
                and len(result.get("probabilities", [])) == len(CLASS_NAMES)
            )

            if result_is_current:
                image_col, details_col = st.columns([0.46, 0.54], gap="small")

                with image_col:
                    right_preview = make_preview(uploaded_image, 225, 245)
                    st.image(right_preview, width=right_preview.width)

                with details_col:
                    st.markdown(
                        '<div class="recognition-pill">RECOGNITION RESULT</div>',
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        f'<div class="recognized-name">{escape(result["predicted_class"].title())}</div>',
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        '<div class="confidence-label">PREDICTION CONFIDENCE</div>',
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        f'<div class="confidence-value">{result["confidence"]:.2f}%</div>',
                        unsafe_allow_html=True,
                    )

                st.markdown('<div class="result-divider"></div>', unsafe_allow_html=True)

                st.markdown(
                    '<div class="success-line">✦　Image successfully analyzed!</div>',
                    unsafe_allow_html=True,
                )

            else:
                st.markdown(
                    """
                    <div class="upload-placeholder" style="min-height:285px;">
                        <div class="upload-symbol">◎</div>
                        <div style="font-size:17px;color:#e2c16e;font-weight:750;">Waiting for Image</div>
                        <div style="font-size:13px;max-width:260px;">Your detected object and prediction confidence will appear here.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # -------------------------------------------------------------------------
    # CLASS PROBABILITIES
    # -------------------------------------------------------------------------
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(
            '<div class="probabilities-title">▥　CLASS PROBABILITIES</div>',
            unsafe_allow_html=True,
        )

        current_result = st.session_state.get("prediction_result")

        current_result_is_valid = (
            current_result is not None
            and image_id is not None
            and current_result.get("image_id") == image_id
            and len(current_result.get("probabilities", [])) == len(CLASS_NAMES)
        )

        if current_result_is_valid:
            probability_array = np.asarray(
                current_result["probabilities"],
                dtype=float,
            )

            components.html(
                render_probability_html(probability_array),
                height=370,
                scrolling=False,
            )

        else:
            st.markdown(
                '<div class="empty-probability">Recognize an image to view the probability of all 15 classes.</div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="footer-note">COLOUR IMAGE CLASSIFICATION　|　CNN DEEP LEARNING PROJECT</div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# DISCOVER PAGE
# -----------------------------------------------------------------------------
else:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-title">DISCOVER THE MODEL</div>
            <div class="hero-subtitle">Explore how the colour image classifier works.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    info_left, info_right = st.columns(2, gap="large")

    with info_left:
        with st.container(border=True):
            st.markdown(
                '<div class="discover-card-title">01　Image Input</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="discover-card-text">The uploaded colour image is converted to RGB, resized to 32 × 32 pixels, and normalized so its pixel values are between 0 and 1.</div>',
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown(
                '<div class="discover-card-title">02　CNN Feature Extraction</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="discover-card-text">Convolution and pooling layers learn visual patterns such as edges, textures, shapes, and increasingly useful image features.</div>',
                unsafe_allow_html=True,
            )

    with info_right:
        with st.container(border=True):
            st.markdown(
                '<div class="discover-card-title">03　Classification</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="discover-card-text">The final softmax layer produces a probability score for each of the model’s 15 trained classes. The highest score is shown as the predicted class.</div>',
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown(
                '<div class="discover-card-title">04　Model Evaluation</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="discover-card-text">The saved CNN model achieved 71.4% accuracy on the combined 15-class test set. Performance can vary on photographs that differ from the training dataset.</div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="footer-note">COLOUR IMAGE CLASSIFICATION　|　CNN DEEP LEARNING PROJECT</div>',
        unsafe_allow_html=True,
    )
