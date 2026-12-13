
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Image Recognition System",
    page_icon="🎯",
    layout="wide"
)

# --------------------------------------------------
# CLASS NAMES
# --------------------------------------------------

class_names = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: #090909;
    color: #ffffff;
}

header {
    background: transparent !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: #111111;
    border-right: 1px solid #292319;
}

section[data-testid="stSidebar"] h2 {
    color: #d6ad60;
}

/* Main headings */

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #e8c47b;
    letter-spacing: 1px;
}

.subtitle {
    color: #999999;
    font-size: 15px;
    margin-bottom: 25px;
}

/* Section headings */

.section-title {
    color: #e3bd72;
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 15px;
}

/* Panels */

.panel {
    background: linear-gradient(145deg, #171717, #101010);
    border: 1px solid #40331e;
    border-radius: 15px;
    padding: 23px;
    min-height: 250px;
}

/* Recognition result */

.result-label {
    color: #aaaaaa;
    font-size: 14px;
    margin-top: 10px;
}

.result-name {
    color: #e7c477;
    font-size: 34px;
    font-weight: 800;
    margin-top: 8px;
}

.confidence {
    color: #ffffff;
    font-size: 29px;
    font-weight: 700;
    margin-top: 12px;
}

.gold-text {
    color: #dcb66b;
}

/* Probability */

.probability-heading {
    color: #e5c27c;
    font-size: 19px;
    font-weight: 700;
    margin-bottom: 18px;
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

/* Buttons */

.stButton > button {
    background: linear-gradient(90deg, #c49a4b, #f0d18a);
    color: #111111;
    border: none;
    border-radius: 9px;
    font-weight: 800;
    height: 45px;
    width: 100%;
}

.stButton > button:hover {
    background: #f5dda7;
    color: #000000;
    border: none;
}

/* File uploader */

[data-testid="stFileUploader"] {
    background: #151515;
    border: 1px dashed #94733c;
    border-radius: 12px;
    padding: 12px;
}

/* Metrics */

[data-testid="stMetric"] {
    background: #171717;
    border: 1px solid #40331e;
    padding: 14px;
    border-radius: 10px;
}

[data-testid="stMetricLabel"] {
    color: #aaaaaa;
}

[data-testid="stMetricValue"] {
    color: #e7c477;
}

/* Divider */

hr {
    border-color: #302719;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("best_cnn_model.keras")

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        "<h2>🎯 AI IMAGE<br>RECOGNITION SYSTEM</h2>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### Model Information")

    st.write("**Model:** Convolutional Neural Network")
    st.write("**Dataset:** CIFAR-10")
    st.write("**Classes:** 10")
    st.write("**Input Size:** 32 × 32")
    st.write("**Test Accuracy:** 80.02%")

    st.markdown("---")

    st.markdown("### Supported Categories")

    for name in class_names:
        st.write("•", name.title())

    st.markdown("---")

    st.caption("Colour Image Classification Project")
    st.caption("Developed using Python and TensorFlow")

# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">AI IMAGE RECOGNITION SYSTEM</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload a colour image and let our CNN model recognize its category.'
    '</div>',
    unsafe_allow_html=True
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

try:
    model = load_model()

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()

# --------------------------------------------------
# UPLOAD AND DETECTION SECTION
# --------------------------------------------------

left, right = st.columns([1, 1], gap="large")

with left:

    st.markdown(
        '<div class="section-title">📤 Upload an Image</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose an image from your device",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            width="stretch"
        )

        if st.button("🔍 RECOGNIZE IMAGE"):

            with st.spinner("Analyzing image..."):

                resized_image = image.resize((32, 32))

                image_array = np.array(
                    resized_image
                ).astype("float32") / 255.0

                image_array = np.expand_dims(
                    image_array, axis=0
                )

                predictions = model.predict(
                    image_array,
                    verbose=0
                )[0]

                predicted_index = int(
                    np.argmax(predictions)
                )

                predicted_class = class_names[
                    predicted_index
                ]

                confidence = float(
                    predictions[predicted_index] * 100
                )

                st.session_state["predicted_class"] = predicted_class
                st.session_state["confidence"] = confidence
                st.session_state["predictions"] = predictions

                st.session_state["image_name"] = uploaded_file.name

    else:
        st.markdown(
            '<div class="panel">'
            '<h3 class="gold-text">Ready for Recognition</h3>'
            '<p style="color:#aaaaaa;">'
            'Upload an image to begin the classification process.'
            '</p></div>',
            unsafe_allow_html=True
        )

with right:

    st.markdown(
        '<div class="section-title">🎯 Detected Object</div>',
        unsafe_allow_html=True
    )

    if (
        "predicted_class" in st.session_state
        and uploaded_file is not None
        and st.session_state.get("image_name") == uploaded_file.name
    ):

        st.markdown(
            '<div class="panel">'
            '<div class="result-label">RECOGNITION RESULT</div>'
            f'<div class="result-name">'
            f'{st.session_state["predicted_class"].title()}'
            f'</div>'
            '<div class="result-label">Prediction Confidence</div>'
            f'<div class="confidence">'
            f'{st.session_state["confidence"]:.2f}%'
            f'</div>'
            '</div>',
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            '<div class="panel">'
            '<h3 class="gold-text">Waiting for Image</h3>'
            '<p style="color:#aaaaaa;">'
            'Your detected object and prediction confidence '
            'will appear here.'
            '</p></div>',
            unsafe_allow_html=True
        )

# --------------------------------------------------
# CLASS PROBABILITIES
# --------------------------------------------------

st.markdown("---")

st.markdown(
    '<div class="probability-heading">'
    '📊 CLASS PROBABILITIES'
    '</div>',
    unsafe_allow_html=True
)

if (
    "predictions" in st.session_state
    and uploaded_file is not None
    and st.session_state.get("image_name") == uploaded_file.name
):

    predictions = st.session_state["predictions"]

    col1, col2 = st.columns(2, gap="large")

    for i, name in enumerate(class_names):

        target_col = col1 if i < 5 else col2

        with target_col:

            percentage = float(predictions[i] * 100)

            label_col, value_col = st.columns([3, 1])

            with label_col:
                st.markdown(
                    f'<div class="probability-label">'
                    f'{name.title()}</div>',
                    unsafe_allow_html=True
                )

            with value_col:
                st.markdown(
                    f'<div class="probability-value">'
                    f'{percentage:.2f}%</div>',
                    unsafe_allow_html=True
                )

            st.progress(float(predictions[i]))

else:

    st.info(
        "Upload an image and click RECOGNIZE IMAGE "
        "to view the probability of all 10 classes."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    '<div style="text-align:center;color:#777777;font-size:12px;">'
    'COLOUR IMAGE CLASSIFICATION | CNN DEEP LEARNING PROJECT'
    '</div>',
    unsafe_allow_html=True
)
