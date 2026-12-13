
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

st.set_page_config(
    page_title="AI Image Recognition System",
    page_icon="🎯",
    layout="wide"
)

# CLASS NAMES
class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# CUSTOM DESIGN
st.markdown("""
<style>
.stApp {
    background: #090909;
    color: #ffffff;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

section[data-testid="stSidebar"] {
    background: #111111;
    border-right: 1px solid #40331e;
}

.main-title {
    color: #e7c477;
    font-size: 34px;
    font-weight: 800;
    letter-spacing: 1px;
}

.subtitle {
    color: #999999;
    font-size: 14px;
    margin-bottom: 25px;
}

.section-title {
    color: #e5c27c;
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 14px;
}

.panel {
    background: linear-gradient(145deg, #191919, #101010);
    border: 1px solid #49391f;
    border-radius: 14px;
    padding: 20px;
    min-height: 310px;
}

.result-label {
    color: #aaaaaa;
    font-size: 13px;
    letter-spacing: 1px;
}

.result-name {
    color: #e7c477;
    font-size: 36px;
    font-weight: 800;
    margin: 18px 0;
}

.confidence {
    color: #ffffff;
    font-size: 30px;
    font-weight: 700;
}

.probability-heading {
    color: #e5c27c;
    font-size: 20px;
    font-weight: 700;
    margin: 12px 0 20px 0;
}

.probability-label {
    color: #eeeeee;
    font-size: 14px;
    font-weight: 600;
}

.probability-value {
    color: #dcb66b;
    font-size: 14px;
    font-weight: 700;
    text-align: right;
}

.stButton > button {
    background: linear-gradient(90deg, #c49a4b, #f0d18a);
    color: #111111;
    border: none;
    border-radius: 8px;
    font-weight: 800;
    height: 44px;
    width: 100%;
}

.stButton > button:hover {
    background: #f5dda7;
    color: #000000;
}

[data-testid="stFileUploader"] {
    background: #151515;
    border: 1px dashed #94733c;
    border-radius: 10px;
    padding: 10px;
}

[data-testid="stProgressBar"] > div > div {
    background-color: #d6ad60;
}

hr {
    border-color: #302719;
}
</style>
""", unsafe_allow_html=True)


# LOAD MODEL
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("best_cnn_model.keras")


# SIDEBAR
with st.sidebar:
    st.markdown(
        "## 🎯 AI IMAGE RECOGNITION SYSTEM"
    )

    st.markdown("---")
    st.markdown("### Model Information")
    st.write("**Model:** CNN")
    st.write("**Dataset:** CIFAR-10")
    st.write("**Classes:** 10")
    st.write("**Input:** 32 × 32")
    st.write("**Test Accuracy:** 80.02%")

    st.markdown("---")
    st.markdown("### Supported Categories")

    for name in class_names:
        st.write("•", name.title())

    st.markdown("---")
    st.caption("Colour Image Classification Project")


# HEADER
st.markdown(
    '<div class="main-title">AI IMAGE RECOGNITION SYSTEM</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload a colour image and recognize its category using CNN.'
    '</div>',
    unsafe_allow_html=True
)


# LOAD MODEL
try:
    model = load_model()
except Exception as error:
    st.error(f"Model loading error: {error}")
    st.stop()


# UPLOAD AND RESULT PANELS
left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown(
        '<div class="section-title">📤 Upload an Image</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        # FIXED-SIZE IMAGE PREVIEW
        # Image is contained inside a 460 x 300 area.
        preview = Image.new(
            "RGB", (460, 300), (20, 20, 20)
        )

        thumbnail = ImageOps.contain(
            image, (420, 260)
        )

        x = (460 - thumbnail.width) // 2
        y = (300 - thumbnail.height) // 2

        preview.paste(thumbnail, (x, y))

        st.image(
            preview,
            caption="Uploaded Image",
            width=460
        )

        if st.button("🔍 RECOGNIZE IMAGE"):
            with st.spinner("Analyzing image..."):

                resized = image.resize((32, 32))

                image_array = np.array(
                    resized
                ).astype("float32") / 255.0

                image_array = np.expand_dims(
                    image_array, axis=0
                )

                predictions = model.predict(
                    image_array, verbose=0
                )[0]

                index = int(np.argmax(predictions))

                st.session_state["result"] = {
                    "name": class_names[index],
                    "confidence": float(predictions[index] * 100),
                    "predictions": predictions,
                    "filename": uploaded_file.name
                }

    else:
        st.markdown("""
        <div class="panel">
            <h3 style="color:#dcb66b;">Ready for Recognition</h3>
            <p style="color:#aaaaaa;">
                Select an image from your device to begin.
            </p>
        </div>
        """, unsafe_allow_html=True)


with right:
    st.markdown(
        '<div class="section-title">🎯 Detected Object</div>',
        unsafe_allow_html=True
    )

    result = st.session_state.get("result")

    if (
        result is not None
        and uploaded_file is not None
        and result["filename"] == uploaded_file.name
    ):
        st.markdown(f"""
        <div class="panel">
            <div class="result-label">RECOGNITION RESULT</div>
            <div class="result-name">{result["name"].title()}</div>
            <div class="result-label">PREDICTION CONFIDENCE</div>
            <div class="confidence">{result["confidence"]:.2f}%</div>
            <p style="color:#999999;margin-top:20px;">
                Image successfully analyzed by the CNN model.
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="panel">
            <h3 style="color:#dcb66b;">Waiting for Image</h3>
            <p style="color:#aaaaaa;">
                The recognized object and confidence score
                will appear here after prediction.
            </p>
        </div>
        """, unsafe_allow_html=True)


# CLASS PROBABILITIES BELOW THE TWO PANELS
st.markdown("---")

st.markdown(
    '<div class="probability-heading">📊 CLASS PROBABILITIES</div>',
    unsafe_allow_html=True
)

result = st.session_state.get("result")

if (
    result is not None
    and uploaded_file is not None
    and result["filename"] == uploaded_file.name
):
    predictions = result["predictions"]

    col1, col2 = st.columns(2, gap="large")

    for i, name in enumerate(class_names):
        target = col1 if i < 5 else col2

        with target:
            percentage = float(predictions[i] * 100)

            label, value = st.columns([3, 1])

            with label:
                st.markdown(
                    f'<div class="probability-label">{name.title()}</div>',
                    unsafe_allow_html=True
                )

            with value:
                st.markdown(
                    f'<div class="probability-value">{percentage:.2f}%</div>',
                    unsafe_allow_html=True
                )

            st.progress(float(predictions[i]))

else:
    st.info(
        "Recognize an image to display the probability "
        "of all 10 categories."
    )


# FOOTER
st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#777;font-size:12px;">'
    'COLOUR IMAGE CLASSIFICATION | CNN DEEP LEARNING PROJECT'
    '</div>',
    unsafe_allow_html=True
)
